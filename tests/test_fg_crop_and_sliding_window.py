"""CPU-only tests for foreground crop, sliding-window inference and init weights."""
from __future__ import annotations

import os
import random
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataset as D  # noqa: E402
import train  # noqa: E402
from inference.sliding_window import sliding_window_predict  # noqa: E402


def test_fg_crop_retains_tiny_target():
    ds = D.SegDataset([], {}, Path("."))
    rng = random.Random(0)
    kept = 0
    trials = 50
    for i in range(trials):
        h, w = 128, 128
        img = rng.randbytes(h * w * 3)
        img = np.frombuffer(img, dtype=np.uint8).reshape(h, w, 3).copy()
        mask = np.zeros((h, w), dtype=np.uint8)
        y = rng.randrange(0, h - 16)
        x = rng.randrange(0, w - 16)
        mask[y:y + 16, x:x + 16] = 1
        ds._rng = random.Random(i)
        c_img, c_mask = ds._fg_crop(img, mask)
        assert c_img.shape[:2] == c_mask.shape
        if c_mask.sum() > 0:
            kept += 1
    assert kept == trials, f"tiny target retained {kept}/{trials}"


def test_sliding_window_non_divisible_shape_and_constant():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (613, 829, 3), dtype=np.uint8)

    def constant_predict(tiles):
        return np.full((tiles.shape[0], tiles.shape[1], tiles.shape[2]), 0.7, dtype=np.float32)

    prob = sliding_window_predict(constant_predict, img, tile_size=256,
                                  overlap=0.25, batch_size=3)
    assert prob.shape == (613, 829)
    assert np.abs(prob - 0.7).max() < 1e-5


def test_init_weights_loads_only_model_weights():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    state = {k: torch.ones_like(v) for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=0.123)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "best.pt"
        torch.save({"model": state, "optimizer": {"lr": 9.9}, "epoch": 99}, ckpt_path)
        train.load_init_weights(model, ckpt_path)
    assert torch.allclose(model.weight, torch.ones_like(model.weight))
    assert torch.allclose(model.bias, torch.ones_like(model.bias))
    assert opt.param_groups[0]["lr"] == 0.123
    # CLI defaults must remain backward-compatible
    args = train.parse_args(["--arch", "segformer_b4"])
    assert args.init_weights is None
    assert args.fg_crop_prob == 0.0
    assert args.fg_crop_small_boost is False
    assert args.grad_accum_steps is None
    assert args.loss_reduction == "batch"
