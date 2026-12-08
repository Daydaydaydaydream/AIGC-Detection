"""CPU-only tests for the metric-aligned loss and SegFormer parameter grouping.

Run: CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_metric_aligned_loss.py -v

All tests explicitly run on CPU. They do not touch the GPU used by training.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from losses.metric_aligned import MetricAlignedSegLoss  # noqa: E402


def _device() -> torch.device:
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. forward/backward numerical stability on degenerate batches
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["all_zero", "all_one", "mixed"])
def test_forward_backward_finite(case):
    torch.manual_seed(0)
    B, H, W = 2, 16, 16
    targets = torch.zeros((B, 1, H, W))
    if case == "all_one":
        targets.fill_(1.0)
    elif case == "mixed":
        targets[0, :, : H // 2, :] = 1.0
        targets[1, :, :, : W // 3] = 1.0
    logits = torch.randn((B, 1, H, W), requires_grad=True)
    criterion = MetricAlignedSegLoss(lovasz_weight=0.3, lovasz_start_epoch=0)
    criterion.set_epoch(0)
    loss = criterion(logits, targets)
    assert torch.isfinite(loss), f"non-finite loss for {case}"
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all(), f"non-finite grad for {case}"


# ---------------------------------------------------------------------------
# 2. asymmetry: with beta > alpha, FN > FP for equal pixel counts
# ---------------------------------------------------------------------------
def test_asymmetric_tversky_penalises_fn_more():
    H, W = 32, 32
    half = H // 2
    targets = torch.zeros((1, 1, H, W))
    targets[:, :, :half, :] = 1.0
    n_pos = targets.sum().item()
    n_neg = targets.numel() - n_pos
    assert n_pos == n_neg

    criterion = MetricAlignedSegLoss(bce_weight=0.0, tversky_weight=1.0,
                                     bce_pos_weight=1.5, tversky_alpha=0.35,
                                     tversky_beta=0.65, lovasz_weight=0.0)
    # all false negatives: probabilities ~0 on foreground and background
    fn_logits = torch.full((1, 1, H, W), -12.0)
    # all false positives: probabilities ~1 everywhere
    fp_logits = torch.full((1, 1, H, W), 12.0)
    l_fn = float(criterion(fn_logits, targets).detach())
    l_fp = float(criterion(fp_logits, targets).detach())
    assert l_fn > l_fp + 1e-3, (l_fn, l_fp)

    # the full composite loss should keep the same ordering
    composite = MetricAlignedSegLoss()
    c_fn = float(composite(fn_logits, targets).detach())
    c_fp = float(composite(fp_logits, targets).detach())
    assert c_fn > c_fp


# ---------------------------------------------------------------------------
# 3. delayed Lovasz gate via set_epoch
# ---------------------------------------------------------------------------
def test_lovasz_delayed_activation():
    torch.manual_seed(1)
    B, H, W = 2, 16, 16
    targets = (torch.rand((B, 1, H, W)) > 0.7).float()
    logits = torch.randn((B, 1, H, W))

    base = MetricAlignedSegLoss(lovasz_weight=0.0, lovasz_start_epoch=5)
    delayed = MetricAlignedSegLoss(lovasz_weight=0.5, lovasz_start_epoch=5)
    epoch0_base = float(base(logits, targets).detach())
    delayed.set_epoch(0)
    assert not delayed.lovasz_active
    epoch0_delayed = float(delayed(logits, targets).detach())
    assert epoch0_delayed == pytest.approx(epoch0_base)
    assert delayed.last_parts["lovasz"] == pytest.approx(0.0)

    delayed.set_epoch(5)
    assert delayed.lovasz_active
    epoch5_delayed = float(delayed(logits, targets).detach())
    assert delayed.last_parts["lovasz"] > 0.0
    assert epoch5_delayed != pytest.approx(epoch0_delayed)


# ---------------------------------------------------------------------------
# 4. float16 / bfloat16 simulated AMP inputs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_precision_inputs(dtype):
    torch.manual_seed(2)
    targets = (torch.rand((2, 1, 16, 16)) > 0.7).float()
    logits = torch.randn((2, 1, 16, 16), dtype=dtype, requires_grad=True)
    criterion = MetricAlignedSegLoss(lovasz_weight=0.3, lovasz_start_epoch=0)
    criterion.set_epoch(0)
    loss = criterion(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


# ---------------------------------------------------------------------------
# 5. SegFormer differential LR parameter grouping (pure CPU)
# ---------------------------------------------------------------------------
def test_segformer_param_groups():
    import train

    model = train.build_model("segformer_b4", pretrained=False).to(_device())
    model.total_parameters = None
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_numel = sum(p.numel() for p in trainable)

    groups = train.build_param_groups(model, "segformer_b4", True,
                                      encoder_lr=6e-5, decoder_lr=3e-4,
                                      weight_decay=1e-2)
    names = [g["name"] for g in groups]
    assert names == ["encoder_decay", "encoder_no_decay", "decoder_decay", "decoder_no_decay"]

    flat = []
    for g in groups:
        assert g["params"], f"empty group {g['name']}"
        flat.extend(g["params"])
    assert len({id(p) for p in flat}) == len(flat), "parameter appears in more than one group"
    assert len(flat) == len(trainable), "parameter coverage mismatch"
    assert sum(p.numel() for p in flat) == total_numel, "numel coverage mismatch"

    for g in groups:
        if g["name"].startswith("encoder"):
            assert g["lr"] == pytest.approx(6e-5)
        else:
            assert g["lr"] == pytest.approx(3e-4)
        if g["name"].endswith("no_decay"):
            assert g["weight_decay"] == 0.0
        else:
            assert g["weight_decay"] == pytest.approx(1e-2)

    # every no_decay parameter is a bias or normalization parameter
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    for g in groups:
        if not g["name"].endswith("no_decay"):
            continue
        for p in g["params"]:
            name = id_to_name[id(p)]
            assert train._is_no_decay(name, p), name

    # legacy path is exactly the previous two-group layout
    legacy = train.build_param_groups(model, "segformer_b4", False,
                                      encoder_lr=6e-5, decoder_lr=3e-4,
                                      weight_decay=1e-2)
    assert [g["name"] for g in legacy] == ["encoder", "decoder"]
    assert sum(p.numel() for g in legacy for p in g["params"]) == total_numel

    # CLI defaults must remain legacy-compatible
    args = train.parse_args(["--arch", "segformer_b4"])
    assert args.loss_type == "legacy"
    assert args.differential_lr is False
    assert args.scheduler == "legacy"
    assert args.grad_clip is None
    assert args.warmup_epochs == 1.0

    # opt-in flags parse correctly
    args2 = train.parse_args([
        "--arch", "segformer_b4", "--loss_type", "metric_aligned",
        "--differential_lr", "--encoder_lr", "6e-5", "--decoder_lr_mult", "5.0",
        "--scheduler", "cosine", "--grad_clip", "1.0",
        "--lovasz_weight", "0.3", "--lovasz_start_epoch", "5",
    ])
    assert args2.loss_type == "metric_aligned"
    assert args2.differential_lr is True
    assert args2.scheduler == "cosine"
    assert args2.grad_clip == pytest.approx(1.0)
    assert args2.lovasz_weight == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# 6. sample reduction: small vs large target gradient contribution
# ---------------------------------------------------------------------------
def test_sample_reduction_small_target_not_suppressed():
    torch.manual_seed(3)
    H = W = 64
    targets = torch.zeros((2, 1, H, W))
    targets[0, 0, :6, :7] = 1.0      # ~1% target
    targets[1, 0, :24, :51] = 1.0    # ~30% target
    assert targets[0].mean() < 0.02 and targets[1].mean() > 0.25

    crit = MetricAlignedSegLoss(bce_weight=0.0, tversky_weight=1.0,
                                lovasz_weight=0.0, reduction="sample")
    logits = (torch.randn((2, 1, H, W)) * 2.0).requires_grad_(True)
    loss = crit(logits, targets)
    loss.backward()
    grad = logits.grad.abs()
    small = float(grad[0].sum())
    large = float(grad[1].sum())
    ratio = small / max(large, 1e-12)
    # sample-level Tversky must not suppress the 1% image by 30x
    assert ratio > 1.0 / 30.0, (small, large, ratio)


def test_sample_reduction_empty_patches_finite():
    torch.manual_seed(4)
    B, H, W = 3, 32, 32
    targets = torch.zeros((B, 1, H, W))
    targets[1, 0, :4, :4] = 1.0      # one non-empty, two empty
    logits = torch.randn((B, 1, H, W))
    # per-image Lovasz active, empty patches skipped
    crit = MetricAlignedSegLoss(bce_weight=0.4, tversky_weight=0.6,
                                lovasz_weight=0.3, lovasz_start_epoch=0,
                                reduction="sample")
    crit.set_epoch(0)
    loss = crit(logits, targets)
    assert torch.isfinite(loss)
    assert crit.last_parts["lovasz"] > 0.0
    assert all(np.isfinite(v) for v in crit.last_parts.values())

    # fully empty batch must be finite and graph-connected
    zeros = torch.zeros((2, 1, H, W))
    logits2 = torch.randn((2, 1, H, W), requires_grad=True)
    loss2 = crit(logits2, zeros)
    assert torch.isfinite(loss2)
    loss2.backward()
    assert logits2.grad is not None and torch.isfinite(logits2.grad).all()


# ---------------------------------------------------------------------------
# 7. Lovasz-Hinge non-negativity (regression for negative-loss bug)
# ---------------------------------------------------------------------------
def test_lovasz_hinge_nonnegative_easy_perfect():
    torch.manual_seed(11)
    B, H, W = 2, 32, 32
    targets = torch.zeros((B, 1, H, W))
    targets[0, 0, 4:12, 4:12] = 1.0
    targets[1, 0, 16:28, 8:24] = 1.0
    logits = torch.where(targets.bool(), 10.0, -10.0)
    crit = MetricAlignedSegLoss(bce_weight=0.4, tversky_weight=0.6,
                                lovasz_weight=1.0, lovasz_start_epoch=0,
                                reduction="batch")
    crit.set_epoch(0)
    loss = crit(logits, targets)
    assert torch.isfinite(loss)
    assert crit.last_parts["lovasz"] >= 0.0
    assert crit.last_parts["lovasz"] < 1e-3
    assert float(loss) >= 0.0


def test_lovasz_hinge_nonnegative_mixed_and_all_zero_one():
    torch.manual_seed(12)
    B, H, W = 3, 32, 32
    targets = torch.zeros((B, 1, H, W))
    targets[0, 0, :4, :4] = 1.0
    targets[1, 0, 8:24, 8:24] = 1.0
    targets[2, 0] = 1.0
    logits = torch.randn((B, 1, H, W)) * 2.0
    crit = MetricAlignedSegLoss(bce_weight=0.4, tversky_weight=0.6,
                                lovasz_weight=0.3, lovasz_start_epoch=0,
                                reduction="sample")
    crit.set_epoch(0)
    loss = crit(logits, targets)
    assert torch.isfinite(loss)
    assert crit.last_parts["lovasz"] >= 0.0
    assert float(loss) >= 0.0
    # all-zero and all-one GT must both stay finite and non-negative
    for g in (torch.zeros((2, 1, H, W)), torch.ones((2, 1, H, W))):
        logits2 = torch.randn((2, 1, H, W), requires_grad=True)
        loss2 = crit(logits2, g)
        assert torch.isfinite(loss2)
        assert crit.last_parts["lovasz"] >= 0.0
        assert float(loss2.detach()) >= 0.0
        loss2.backward()
        assert logits2.grad is not None and torch.isfinite(logits2.grad).all()
