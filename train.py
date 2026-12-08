"""Single training entry point for SegFormer-B4 and ConvNeXt-Base FPN.

Usage
-----
python train.py --arch segformer_b4 --fold 0 --epochs 15
python train.py --arch convnext_base --fold 0 --epochs 15 --resume
python train.py --arch segformer_b4 --fold 0 --dry_run     # 1-batch GPU smoke test

Pipeline
--------
* 768x768 aspect-preserving input (LongestMaxSize -> top-left zero padding).
* BF16 autocast (no GradScaler for bfloat16) + TF32 matmul/cudnn.
* batch_size=4 with grad_accum=4 -> effective batch 16.
* AdamW(weight_decay=1e-2), 1 epoch linear warmup + cosine decay to 1% base lr,
  gradient clipping max_norm=1.0.
* EMA weights (decay 0.999) updated after every optimizer step; validation uses
  the shadow weights.
* Per-epoch validation restores probabilities to the original image size and
  scores the official metric at thr=0.40; best.pt tracks the OOF score while
  last.pt keeps model+ema+optimizer+scheduler+epoch+best_score for --resume.
* After training, best.pt (EMA) runs 4-view D4 TTA on the validation fold and
  writes original-size float16 probability maps to
  outputs/oof/{arch}/fold{k}/{image_id}.npy, then appends one row to
  outputs/ledger.csv.
"""
from __future__ import annotations

import argparse
import copy
import csv as _csv
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Disable transformers>=5 remote hub-kernels lookups (they can hang a local box).
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

import dataset as D
from dataset import (
    D4_VIEWS,
    IMG_SIZE,
    SegDataset,
    fold_ids,
    load_split,
    load_train_meta,
    make_loader,
    meta_lookup,
    train_val_ids,
    tta_forward,
    tta_inverse,
    unpad_and_resize,
)
from metrics_and_loss import (
    build_loss,
    compute_image_metrics,
    rle_decode,
    summarize_metrics,
)
from losses.metric_aligned import MetricAlignedSegLoss
from models.aux_cls import AuxClsWrapper

ARCHS = ("segformer_b4", "convnext_base")

SEGFORMER_ENCODER_LR = 6e-5
SEGFORMER_DECODER_LR = 3e-4
CONVNEXT_ENCODER_LR = 5e-5
CONVNEXT_DECODER_LR = 3e-4
VAL_THRESHOLD = 0.40


class _Tee:
    """Write stdout to both the console and the per-fold train.log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def __getattr__(self, name):
        # Delegate isatty/fileno/encoding/... to the real console stream so that
        # transformers/tqdm do not fail while the fold log is being teed.
        return getattr(self.streams[0], name)


# ---------------------------------------------------------------------------
# Reproducibility / backend
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def configure_backend() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class SegformerB4(nn.Module):
    """HuggingFace SegFormer-B4 (pretrained MiT-B4) with 1-channel head."""

    def __init__(self, pretrained: bool = True, num_labels: int = 1):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation

        model = None
        errors: List[str] = []
        candidates = ["nvidia/mit-b4", "nvidia/segformer-b4-finetuned-ade-512-512"]
        if not pretrained:
            try:
                from transformers import SegformerConfig
                cfg = SegformerConfig.from_pretrained(candidates[0], local_files_only=True)
                cfg.num_labels = num_labels
                cfg.id2label = {0: "edit"}
                cfg.label2id = {"edit": 0}
                self.net = SegformerForSemanticSegmentation(cfg)
                print("[model] built SegFormer-B4 from cached config (weights from checkpoint)")
                return
            except Exception as exc:  # pragma: no cover - fallback to weights download
                errors.append(f"config-only build failed: {exc}")
        for repo in candidates:
            try:
                model = SegformerForSemanticSegmentation.from_pretrained(
                    repo, num_labels=num_labels,
                    id2label={0: "edit"}, label2id={"edit": 0},
                    ignore_mismatched_sizes=True,
                )
                print(f"[model] loaded SegFormer weights from {repo}")
                break
            except Exception as exc:  # pragma: no cover - network dependent
                errors.append(f"{repo}: {exc}")
        if model is None:
            raise RuntimeError("failed to load any SegFormer checkpoint:\n" + "\n".join(errors))
        self.net = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(pixel_values=x)
        logits = out.logits if hasattr(out, "logits") else out[0]
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def param_groups(self, enc_lr: float, dec_lr: float) -> List[dict]:
        enc, dec = [], []
        for name, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            (enc if name.startswith("segformer.") else dec).append(p)
        return [{"params": enc, "lr": enc_lr, "name": "encoder"},
                {"params": dec, "lr": dec_lr, "name": "decoder"}]


class ConvNextFPN(nn.Module):
    """ConvNeXt-Base (timm in22k ft in1k 384) encoder + FPN decoder."""

    def __init__(self, pretrained: bool = True, num_classes: int = 1):
        super().__init__()
        try:
            import segmentation_models_pytorch as smp
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("segmentation_models_pytorch is required for convnext_base") from exc

        encoder_name = "tu-convnext_base.fb_in22k_ft_in1k_384"
        # timm-universal encoders prepend (input, dummy-0ch) features, so
        # encoder_depth=5 lets FPN see the last four real stages. smp>=0.5 FPN
        # uses decoder_pyramid_channels / decoder_segmentation_channels.
        self.net = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=True if pretrained else None,
            in_channels=3,
            classes=num_classes,
            encoder_depth=5,
            decoder_pyramid_channels=256,
            decoder_segmentation_channels=128,
            upsampling=4,
            activation=None,
        )
        print(f"[model] loaded FPN with encoder {encoder_name} (pretrained={pretrained})")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits

    def param_groups(self, enc_lr: float, dec_lr: float) -> List[dict]:
        enc = list(self.net.encoder.parameters())
        dec = list(self.net.decoder.parameters()) + list(self.net.segmentation_head.parameters())
        return [{"params": enc, "lr": enc_lr, "name": "encoder"},
                {"params": dec, "lr": dec_lr, "name": "decoder"}]


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "segformer_b4":
        return SegformerB4(pretrained=pretrained)
    if arch == "convnext_base":
        return ConvNextFPN(pretrained=pretrained)
    raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")


def default_lrs(arch: str) -> Tuple[float, float]:
    if arch == "segformer_b4":
        return SEGFORMER_ENCODER_LR, SEGFORMER_DECODER_LR
    return CONVNEXT_ENCODER_LR, CONVNEXT_DECODER_LR


def _is_no_decay(name: str, param: torch.nn.Parameter) -> bool:
    """bias / LayerNorm / BatchNorm / GroupNorm parameters must not decay."""
    lname = name.lower()
    if param.ndim <= 1:
        return True
    if lname.endswith("bias"):
        return True
    return any(tok in lname for tok in ("norm", ".ln", "layernorm", "batchnorm", "groupnorm"))


def _is_encoder_param(name: str, arch: str) -> bool:
    if arch == "segformer_b4":
        return name.startswith("net.segformer.")
    if arch == "convnext_base":
        return name.startswith("net.encoder.")
    return name.startswith("encoder.")


def build_param_groups(model: nn.Module, arch: str, differential_lr: bool,
                       encoder_lr: float, decoder_lr: float,
                       weight_decay: float) -> List[dict]:
    """Build optimizer parameter groups.

    differential_lr=False returns the exact legacy two groups so existing runs are
    bit-for-bit unchanged. differential_lr=True splits encoder/decoder and
    decay/no-decay into four disjoint groups (bias + norm excluded from decay).
    """
    if not differential_lr:
        return model.param_groups(encoder_lr, decoder_lr)

    buckets = {
        ("encoder", "decay"): [], ("encoder", "no_decay"): [],
        ("decoder", "decay"): [], ("decoder", "no_decay"): [],
    }
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in seen:
            raise RuntimeError(f"duplicate parameter in named_parameters: {name}")
        seen.add(id(param))
        part = "encoder" if _is_encoder_param(name, arch) else "decoder"
        decay = "no_decay" if _is_no_decay(name, param) else "decay"
        buckets[(part, decay)].append((name, param))

    groups: List[dict] = []
    for part in ("encoder", "decoder"):
        lr = encoder_lr if part == "encoder" else decoder_lr
        for decay in ("decay", "no_decay"):
            items = buckets[(part, decay)]
            if not items:
                continue
            groups.append({
                "params": [p_ for _, p_ in items],
                "lr": float(lr),
                "weight_decay": float(weight_decay) if decay == "decay" else 0.0,
                "name": f"{part}_{decay}",
            })
    total = sum(p_.numel() for g in groups for p_ in g["params"])
    expected = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    if total != expected:
        raise RuntimeError(f"param group coverage mismatch: {total} != {expected}")
    return groups


def build_scheduler_v2(optimizer, warmup_steps: int, total_steps: int,
                       kind: str, min_lr: float, poly_power: float = 0.9) -> LambdaLR:
    """Per-group warmup + cosine/poly decay with absolute minimum LR."""
    if kind not in ("cosine", "poly"):
        raise ValueError(f"unknown scheduler {kind!r}")
    warmup_steps = max(1, int(warmup_steps))
    total_steps = max(warmup_steps + 1, int(total_steps))
    lambdas = []
    for group in optimizer.param_groups:
        base_lr = float(group.get("lr", 1e-6)) or 1e-6
        min_ratio = max(0.0, min(1.0, float(min_lr) / base_lr))

        def lr_lambda(step: int, min_ratio=min_ratio) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            if kind == "cosine":
                factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            else:
                factor = (1.0 - progress) ** float(poly_power)
            return min_ratio + (1.0 - min_ratio) * factor

        lambdas.append(lr_lambda)
    return LambdaLR(optimizer, lr_lambda=lambdas)


def load_init_weights(model: nn.Module, init_weights, project_root: Optional[Path] = None):
    """Load only model/EMA weights from a checkpoint; never optimizer/scheduler/epoch."""
    init_path = Path(init_weights)
    root = Path(project_root) if project_root is not None else D.PROJECT_ROOT
    if not init_path.is_absolute():
        init_path = root / init_path
    if not init_path.exists():
        raise FileNotFoundError(f"--init_weights not found: {init_path}")
    init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
    state = init_ckpt.get("model") if isinstance(init_ckpt, dict) else None
    if state is None and isinstance(init_ckpt, dict):
        state = init_ckpt.get("ema")
    if state is None:
        raise RuntimeError(f"{init_path} has no model/ema weights")
    result = model.load_state_dict(state, strict=False)
    print(f"[init] loaded model-only weights from {init_path}; "
          f"missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}")
    if result.missing_keys:
        print(f"[init] missing keys (kept random): {result.missing_keys[:8]}")
    if result.unexpected_keys:
        print(f"[init] unexpected keys (ignored): {result.unexpected_keys[:8]}")
    return result


def maybe_enable_grad_checkpoint(model: nn.Module, arch: str, mode: str) -> bool:
    """Activation checkpointing guardrail for long Windows runs (PLAN.md 4.3).

    Measured on the RTX 5060 Ti at 768x768 / batch 4:
      * SegFormer-B4: 13.5GB -> 7.5GB peak, no measurable step-time regression.
      * ConvNeXt-FPN: 8.6GB -> 5.1GB peak, ~+0.09s/micro-step.
    auto and on both enable it wherever a hook exists; off is only for debugging.
    """
    mode = str(mode).lower()
    if mode == "off":
        return False
    net = getattr(model, "net", None)
    if net is None:
        print(f"[model] gradient checkpointing requested but unavailable for {arch}")
        return False
    if hasattr(net, "gradient_checkpointing_enable"):
        net.gradient_checkpointing_enable()
        print(f"[model] gradient checkpointing enabled ({arch}); activation memory reduced")
        return True
    # smp FPN does not expose the hook, but its timm encoder does.
    encoder = getattr(net, "encoder", None)
    inner = getattr(encoder, "model", None)
    if inner is not None and hasattr(inner, "set_grad_checkpointing"):
        inner.set_grad_checkpointing(True)
        print(f"[model] gradient checkpointing enabled on timm encoder ({arch}); "
              f"activation memory reduced")
        return True
    print(f"[model] gradient checkpointing requested but unavailable for {arch}")
    return False


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------
class ModelEMA:
    """Exponential moving average of all floating point tensors in state_dict."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        esd = self.module.state_dict()
        for key, val in msd.items():
            if key not in esd:
                continue
            target = esd[key]
            src = val.detach()
            if target.dtype.is_floating_point:
                target.mul_(d).add_(src, alpha=1.0 - d)
            else:
                target.copy_(src)

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd)


# ---------------------------------------------------------------------------
# Scheduler: 1 epoch linear warmup + cosine decay to 1% base lr (per step)
# ---------------------------------------------------------------------------
def build_scheduler(optimizer, warmup_steps: int, total_steps: int,
                    min_lr_ratio: float = 0.01) -> LambdaLR:
    warmup_steps = max(1, int(warmup_steps))
    total_steps = max(warmup_steps + 1, int(total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


# ---------------------------------------------------------------------------
# Validation / OOF
# ---------------------------------------------------------------------------
def _meta_i(meta_batch: Dict[str, object], i: int) -> Dict[str, object]:
    return {k: (v[i] if not isinstance(v, str) else v) for k, v in meta_batch.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device,
             meta: Dict[str, Tuple[int, int, str]], threshold: float = VAL_THRESHOLD,
             amp_dtype=torch.bfloat16, oof_dir: Optional[Path] = None,
             save_dtype: str = "float16") -> Dict[str, object]:
    """Restore each prediction to original size and compute the official metric."""
    model.eval()
    ious: List[float] = []
    recalls: List[float] = []
    fracs: List[float] = []
    if oof_dir is not None:
        Path(oof_dir).mkdir(parents=True, exist_ok=True)
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        metas = batch["meta"]
        ids = list(metas["id"])
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(imgs)
        probs = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
        for i, rid in enumerate(ids):
            meta_i = _meta_i(metas, i)
            oh = int(np.asarray(meta_i["orig_h"]).item())
            ow = int(np.asarray(meta_i["orig_w"]).item())
            full = unpad_and_resize(probs[i], meta_i)
            if oof_dir is not None:
                np.save(Path(oof_dir) / f"{rid}.npy", full.astype(np.dtype(save_dtype)))
            gt = rle_decode(meta[rid][2], (oh, ow)).astype(bool)
            m = compute_image_metrics(full > float(threshold), gt)
            ious.append(m["iou"])
            recalls.append(m["recall"])
            fracs.append(m["gt_area_frac"])
    out = summarize_metrics(ious, recalls, fracs)
    out["mean_gt_area_frac"] = float(np.mean(fracs)) if fracs else 0.0
    out["threshold"] = float(threshold)
    return out


@torch.no_grad()
def predict_tta_to_dir(model: nn.Module, loader, device: torch.device,
                       out_dir: Path, amp_dtype=torch.bfloat16,
                       save_dtype: str = "float16") -> Dict[str, object]:
    """4-view D4 TTA (orig / hflip / vflip / rot90), stored at original size.

    Logits are sigmoid-ed in the 768x768 space, inverse-transformed, averaged,
    and only then restored to the original image size via unpad_and_resize.
    """
    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes: Dict[str, List[int]] = {}
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        metas = batch["meta"]
        ids = list(metas["id"])
        prob_sum = None
        for view in D4_VIEWS:
            x = tta_forward(imgs, view)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(x)
            p = tta_inverse(torch.sigmoid(logits.float()), view)
            prob_sum = p if prob_sum is None else prob_sum + p
        prob = (prob_sum / float(len(D4_VIEWS))).cpu().numpy()[:, 0]
        for i, rid in enumerate(ids):
            meta_i = _meta_i(metas, i)
            oh = int(np.asarray(meta_i["orig_h"]).item())
            ow = int(np.asarray(meta_i["orig_w"]).item())
            full = unpad_and_resize(prob[i], meta_i)
            np.save(out_dir / f"{rid}.npy", full.astype(np.dtype(save_dtype)))
            shapes[rid] = [oh, ow]
    manifest = {
        "ids": list(shapes.keys()),
        "shapes": shapes,
        "views": list(D4_VIEWS),
        "dtype": save_dtype,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return manifest


def score_oof_dir(oof_dir: Path, ids: Sequence[str],
                  meta: Dict[str, Tuple[int, int, str]],
                  threshold: float = VAL_THRESHOLD) -> Dict[str, object]:
    """Score saved original-size probability maps at a fixed threshold."""
    ious, recalls, fracs = [], [], []
    for rid in ids:
        oh, ow, ann = meta[rid]
        prob = np.load(Path(oof_dir) / f"{rid}.npy").astype(np.float32)
        gt = rle_decode(ann, (oh, ow)).astype(bool)
        m = compute_image_metrics(prob > float(threshold), gt)
        ious.append(m["iou"])
        recalls.append(m["recall"])
        fracs.append(m["gt_area_frac"])
    out = summarize_metrics(ious, recalls, fracs)
    out["mean_gt_area_frac"] = float(np.mean(fracs)) if fracs else 0.0
    return out


# ---------------------------------------------------------------------------
# Ledger (columns fixed by the project spec)
# ---------------------------------------------------------------------------
LEDGER_FIELDS = ["timestamp", "arch", "fold", "epochs", "best_epoch",
                 "mean_iou_040", "mean_recall_040", "official_score_040",
                 "tta_official_score_040"]


def append_ledger(path: Path, row: Dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train SegFormer-B4 / ConvNeXt-Base FPN for AI-edit segmentation")
    ap.add_argument("--arch", choices=ARCHS, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", "--grad-accum", dest="grad_accum", type=int, default=4)
    ap.add_argument("--num_workers", "--num-workers", dest="num_workers", type=int, default=4)
    ap.add_argument("--img_size", "--img-size", dest="img_size", type=int, default=IMG_SIZE)
    ap.add_argument("--lr_encoder", "--lr-encoder", dest="lr_encoder", type=float, default=None)
    ap.add_argument("--lr_decoder", "--lr-decoder", dest="lr_decoder", type=float, default=None)
    ap.add_argument("--weight_decay", "--weight-decay", dest="weight_decay", type=float, default=1e-2)
    ap.add_argument("--warmup_epochs", "--warmup-epochs", dest="warmup_epochs", type=float, default=1.0)
    ap.add_argument("--ema_decay", "--ema-decay", dest="ema_decay", type=float, default=0.999)
    ap.add_argument("--threshold", type=float, default=VAL_THRESHOLD)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_dir", "--data-dir", dest="data_dir", default=None)
    ap.add_argument("--split_csv", "--split-csv", dest="split_csv", default=None)
    ap.add_argument("--output_dir", "--output-dir", dest="output_dir", default="outputs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_ema", "--no-ema", dest="no_ema", action="store_true")
    ap.add_argument("--grad_checkpoint", "--grad-checkpoint", "--grad_checkpointing",
                    dest="grad_checkpoint", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--precision", choices=["bf16"], default="bf16",
                    help="kept for PLAN.md command compatibility; BF16 is mandatory")
    ap.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true",
                    help="single-batch fwd/bwd + val + OOF export smoke test")
    ap.add_argument("--limit_train", "--limit-train", dest="limit_train", type=int, default=0)
    ap.add_argument("--limit_val", "--limit-val", dest="limit_val", type=int, default=0)
    ap.add_argument("--fg_crop_prob", "--fg-crop-prob", dest="fg_crop_prob", type=float, default=0.0)
    ap.add_argument("--fg_crop_small_boost", "--fg-crop-small-boost", dest="fg_crop_small_boost",
                    action="store_true")
    ap.add_argument("--init_weights", "--init-weights", dest="init_weights", default=None,
                    help="load only model/ema weights from a checkpoint (no optimizer/scheduler/epoch)")
    ap.add_argument("--grad_accum_steps", "--grad-accum-steps", dest="grad_accum_steps",
                    type=int, default=None,
                    help="optional alias overriding --grad_accum; default None keeps legacy value")
    # --- metric-aligned loss (opt-in; legacy stays default) ---
    ap.add_argument("--loss_type", "--loss-type", dest="loss_type",
                    choices=["legacy", "metric_aligned"], default="legacy")
    ap.add_argument("--bce_weight", "--bce-weight", dest="bce_weight", type=float, default=0.4)
    ap.add_argument("--bce_pos_weight", "--bce-pos-weight", dest="bce_pos_weight",
                    type=float, default=1.5)
    ap.add_argument("--tversky_weight", "--tversky-weight", dest="tversky_weight",
                    type=float, default=0.6)
    ap.add_argument("--tversky_alpha", "--tversky-alpha", dest="tversky_alpha",
                    type=float, default=0.35)
    ap.add_argument("--tversky_beta", "--tversky-beta", dest="tversky_beta",
                    type=float, default=0.65)
    ap.add_argument("--lovasz_weight", "--lovasz-weight", dest="lovasz_weight",
                    type=float, default=0.0)
    ap.add_argument("--lovasz_start_epoch", "--lovasz-start-epoch", dest="lovasz_start_epoch",
                    type=int, default=5)
    ap.add_argument("--loss_reduction", "--loss-reduction", dest="loss_reduction",
                    choices=["batch", "sample"], default="batch",
                    help="Tversky/Lovasz reduction; sample = per-image macro alignment")
    ap.add_argument("--ood_robust", action="store_true",
                    help="opt-in Round-2 photometric/compression robustness augmentation")
    ap.add_argument("--aux_cls_head", action="store_true",
                    help="opt-in empty-image auxiliary classification head")
    ap.add_argument("--aux_cls_weight", type=float, default=0.0,
                    help="weight of the auxiliary empty-image BCE loss (0 disables)")
    # --- SegFormer anti-undertraining / differential LR (opt-in) ---
    ap.add_argument("--differential_lr", "--differential-lr", dest="differential_lr",
                    action="store_true")
    ap.add_argument("--encoder_lr", "--encoder-lr", dest="encoder_lr", type=float, default=None)
    ap.add_argument("--decoder_lr_mult", "--decoder-lr-mult", dest="decoder_lr_mult",
                    type=float, default=5.0)
    ap.add_argument("--scheduler", choices=["legacy", "cosine", "poly"], default="legacy")
    ap.add_argument("--min_lr", "--min-lr", dest="min_lr", type=float, default=1e-6)
    ap.add_argument("--poly_power", "--poly-power", dest="poly_power", type=float, default=0.9)
    ap.add_argument("--grad_clip", "--grad-clip", dest="grad_clip", type=float, default=None,
                    help="None keeps the legacy 1.0 clipping; 0 disables clipping")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_backend()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for this pipeline")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16")
    print(f"[env] torch {torch.__version__} | device {torch.cuda.get_device_name(0)} | "
          f"capability {torch.cuda.get_device_capability(0)} | bf16=True")

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = D.PROJECT_ROOT / output_dir
    # PLAN.md section 4.3: one self-contained directory per fold.
    fold_dir = output_dir / f"{args.arch}_fold{args.fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = fold_dir
    oof_dir = fold_dir / "oof"
    ledger_path = output_dir / "ledger.csv"
    log_path = fold_dir / "train.log"
    _log_file = open(log_path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, _log_file)
    history: List[Dict[str, object]] = []
    print(f"[log] writing per-epoch log to {log_path}")

    paths = D.dataset_paths(args.data_dir)
    split = load_split(args.data_dir, Path(args.split_csv) if args.split_csv else None)
    meta_df = load_train_meta(args.data_dir)
    meta = meta_lookup(meta_df)
    train_ids, val_ids = train_val_ids(split, args.fold)
    if args.limit_train:
        train_ids = train_ids[: args.limit_train]
    if args.limit_val:
        val_ids = val_ids[: args.limit_val]
    print(f"[data] fold {args.fold}: train={len(train_ids)} val={len(val_ids)}")

    if int(args.img_size) % 32 != 0:
        raise ValueError(f"--img_size must be a multiple of 32, got {args.img_size}")
    if args.grad_accum_steps is not None:
        if int(args.grad_accum_steps) < 1:
            raise ValueError("--grad_accum_steps must be >= 1")
        args.grad_accum = int(args.grad_accum_steps)
    train_ds = SegDataset(train_ids, meta, paths["train_images"], paths["train_masks"],
                          train_aug=True, size=args.img_size, seed=args.seed,
                          fg_crop_prob=args.fg_crop_prob,
                          fg_crop_small_boost=args.fg_crop_small_boost,
                          ood_robust=args.ood_robust)
    val_ds = SegDataset(val_ids, meta, paths["train_images"], paths["train_masks"],
                        train_aug=False, size=args.img_size, seed=args.seed)
    train_loader = make_loader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers)
    val_loader = make_loader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    model = build_model(args.arch)
    if args.aux_cls_head:
        model = AuxClsWrapper(model)
    model = model.to(device)
    if args.init_weights:
        load_init_weights(model, args.init_weights, project_root=D.PROJECT_ROOT)
    grad_ckpt = maybe_enable_grad_checkpoint(model, args.arch, args.grad_checkpoint)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {args.arch}: {n_params / 1e6:.2f}M params ({n_train / 1e6:.2f}M trainable)")
    enc_lr, dec_lr = default_lrs(args.arch)
    enc_lr = args.lr_encoder if args.lr_encoder is not None else enc_lr
    dec_lr = args.lr_decoder if args.lr_decoder is not None else dec_lr
    if args.differential_lr:
        enc_lr = args.encoder_lr if args.encoder_lr is not None else enc_lr
        dec_lr = float(enc_lr) * float(args.decoder_lr_mult)
    param_groups = build_param_groups(model, args.arch, args.differential_lr,
                                      enc_lr, dec_lr, args.weight_decay)
    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)
    if args.loss_type == "legacy":
        criterion = build_loss()
    else:
        criterion = MetricAlignedSegLoss(
            bce_weight=args.bce_weight, tversky_weight=args.tversky_weight,
            bce_pos_weight=args.bce_pos_weight,
            tversky_alpha=args.tversky_alpha, tversky_beta=args.tversky_beta,
            lovasz_weight=args.lovasz_weight,
            lovasz_start_epoch=args.lovasz_start_epoch,
            reduction=args.loss_reduction,
        )
    ema = ModelEMA(model, decay=args.ema_decay) if not args.no_ema else None
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    if args.scheduler == "legacy":
        scheduler = build_scheduler(optimizer,
                                    warmup_steps=int(steps_per_epoch * args.warmup_epochs),
                                    total_steps=int(steps_per_epoch * max(1, args.epochs)))
    else:
        scheduler = build_scheduler_v2(optimizer,
                                       warmup_steps=int(steps_per_epoch * args.warmup_epochs),
                                       total_steps=int(steps_per_epoch * max(1, args.epochs)),
                                       kind=args.scheduler, min_lr=args.min_lr,
                                       poly_power=args.poly_power)
    clip_value = 1.0 if args.grad_clip is None else float(args.grad_clip)
    print(f"[train] lr encoder={enc_lr:g} decoder={dec_lr:g} | steps/epoch={steps_per_epoch} | "
          f"bs={args.batch_size} x accum={args.grad_accum} = {args.batch_size * args.grad_accum} | "
          f"grad_ckpt={grad_ckpt}")
    if args.differential_lr:
        print("[train] differential-lr groups: " +
              ", ".join(f"{g['name']}: lr={g['lr']:g} wd={g.get('weight_decay', args.weight_decay):g}"
                        for g in optimizer.param_groups))
    if args.loss_type != "legacy":
        print(f"[train] loss=metric_aligned bce={args.bce_weight:g} tversky={args.tversky_weight:g} "
              f"(alpha={args.tversky_alpha:g}, beta={args.tversky_beta:g}) "
              f"lovasz={args.lovasz_weight:g}@ep{args.lovasz_start_epoch}")
    if args.scheduler != "legacy":
        print(f"[train] scheduler={args.scheduler} min_lr={args.min_lr:g} "
              f"warmup_epochs={args.warmup_epochs:g}")

    start_epoch = 0
    best_score = -1.0
    best_epoch = -1
    if args.resume:
        last_path = ckpt_dir / "last.pt"
        if last_path.exists():
            ckpt = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if ema is not None and ckpt.get("ema") is not None:
                ema.load_state_dict(ckpt["ema"])
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_score = float(ckpt.get("best_score", -1.0))
            best_epoch = int(ckpt.get("best_epoch", -1))
            best_path = ckpt_dir / "best.pt"
            if best_path.exists():
                bck = torch.load(best_path, map_location="cpu", weights_only=False)
                if float(bck.get("best_score", -1.0)) > best_score:
                    best_score = float(bck["best_score"])
                    best_epoch = int(bck.get("best_epoch", best_epoch))
                    print(f"[resume] recovered best.pt (score={best_score:.5f}, epoch={best_epoch})")
            print(f"[resume] {last_path} -> start_epoch={start_epoch} best={best_score:.5f}")
        else:
            print(f"[resume] no checkpoint at {last_path}; starting fresh")

    if args.dry_run:
        return run_dry_run(model, ema, optimizer, scheduler, criterion, train_loader, val_loader,
                           device, meta, args, ckpt_dir, oof_dir, start_epoch)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        epoch_t0 = time.time()
        if hasattr(criterion, "set_epoch"):
            criterion.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        n_steps = len(train_loader)
        for step, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs)
                loss = criterion(logits, masks)
                if args.aux_cls_head and args.aux_cls_weight > 0.0:
                    cls_logits = model.forward_cls(imgs)
                    cls_target = (masks.flatten(1).sum(dim=1) > 0).float()
                    aux_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        cls_logits.float(), cls_target)
                    loss = loss + float(args.aux_cls_weight) * aux_loss
            (loss / args.grad_accum).backward()
            do_step = ((step + 1) % args.grad_accum == 0) or (step + 1 == n_steps)
            if do_step:
                if clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
            running += float(loss.detach())
            if step % 25 == 0:
                mem = torch.cuda.max_memory_allocated() / 1e9
                parts = criterion.last_parts
                print(f"[train] ep{epoch + 1}/{args.epochs} step {step + 1}/{n_steps} "
                      f"loss={float(loss.detach()):.4f} bce={parts['bce']:.4f} tv={parts['tversky']:.4f} "
                      f"lr={optimizer.param_groups[0]['lr']:.2e} mem={mem:.2f}GB", flush=True)
        train_loss = running / max(1, n_steps)
        eval_model = ema.module if ema is not None else model
        val = evaluate(eval_model, val_loader, device, meta, threshold=args.threshold)
        print(f"[val] ep{epoch + 1} loss={train_loss:.4f} | oof@{args.threshold:.2f} "
              f"iou={val['mean_iou']:.5f} recall={val['mean_recall']:.5f} "
              f"score={val['official_score']:.5f} | {time.time() - t0:.1f}s", flush=True)

        epoch_sec = time.time() - epoch_t0
        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "mean_iou_040": float(val["mean_iou"]),
            "mean_recall_040": float(val["mean_recall"]),
            "official_score_040": float(val["official_score"]),
            "epoch_sec": round(epoch_sec, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        })
        if val["official_score"] > best_score:
            best_score = float(val["official_score"])
            best_epoch = epoch
            torch.save({
                "arch": args.arch, "fold": args.fold, "epoch": epoch,
                "model": ema.module.state_dict() if ema is not None else model.state_dict(),
                "best_score": best_score, "best_epoch": best_epoch,
                "val_metrics": val, "args": vars(args),
            }, ckpt_dir / "best.pt")
            print(f"[val] new best {best_score:.5f} (ep{epoch + 1}) -> {ckpt_dir / 'best.pt'}", flush=True)
        torch.save({
            "arch": args.arch, "fold": args.fold, "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_score": best_score, "best_epoch": best_epoch,
            "args": vars(args),
        }, ckpt_dir / "last.pt")

    duration = time.time() - t0
    best_path = ckpt_dir / "best.pt"
    if not best_path.exists():
        torch.save({"arch": args.arch, "fold": args.fold, "model": model.state_dict(),
                    "best_score": best_score, "best_epoch": best_epoch,
                    "val_metrics": {}, "args": vars(args)}, best_path)
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    best_val = dict(ckpt.get("val_metrics") or {})
    print(f"[final] loading {best_path} (best epoch {ckpt.get('best_epoch')}, "
          f"best val {ckpt.get('best_score')})")

    predict_tta_to_dir(model, val_loader, device, oof_dir)
    tta_score = score_oof_dir(oof_dir, val_ids, meta, threshold=args.threshold)
    print(f"[oof] TTA fold {args.fold} {args.arch}: iou={tta_score['mean_iou']:.5f} "
          f"recall={tta_score['mean_recall']:.5f} score={tta_score['official_score']:.5f} "
          f"n={tta_score['n']} -> {oof_dir}")

    best_epoch_report = int(best_epoch) + 1 if best_epoch >= 0 else -1
    metrics = {
        "arch": args.arch,
        "fold": args.fold,
        "epochs": args.epochs,
        "best_epoch": best_epoch_report,
        "best_val": best_val,
        "tta_oof": tta_score,
        "threshold": args.threshold,
        "tta_views": list(D4_VIEWS),
        "grad_checkpoint": bool(grad_ckpt),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "duration_sec": round(duration, 1),
        "history": history,
        "args": vars(args),
    }
    with open(fold_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"[metrics] wrote {fold_dir / 'metrics.json'}")

    append_ledger(ledger_path, {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "arch": args.arch,
        "fold": args.fold,
        "epochs": args.epochs,
        "best_epoch": best_epoch_report,
        "mean_iou_040": f"{float(best_val.get('mean_iou', 0.0)):.6f}",
        "mean_recall_040": f"{float(best_val.get('mean_recall', 0.0)):.6f}",
        "official_score_040": f"{float(best_val.get('official_score', best_score)):.6f}",
        "tta_official_score_040": f"{float(tta_score['official_score']):.6f}",
    })
    print(f"[done] fold {args.fold} {args.arch} in {duration / 60:.1f} min; ledger -> {ledger_path}")
    return 0


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------
def run_dry_run(model, ema, optimizer, scheduler, criterion, train_loader, val_loader,
                device, meta, args, ckpt_dir: Path, oof_dir: Path, start_epoch: int) -> int:
    """One forward/backward training step, one val batch, TTA export of 4 images."""
    print("[dry-run] starting single-batch smoke test", flush=True)
    model.train()
    batch = next(iter(train_loader))
    imgs = batch["image"].to(device, non_blocking=True)
    masks = batch["mask"].to(device, non_blocking=True)
    print(f"[dry-run] train batch image={tuple(imgs.shape)} mask={tuple(masks.shape)}")
    optimizer.zero_grad(set_to_none=True)
    if hasattr(criterion, "set_epoch"):
        criterion.set_epoch(start_epoch)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(imgs)
        loss = criterion(logits, masks)
    parts = criterion.last_parts
    print(f"[dry-run] logits={tuple(logits.shape)} dtype={logits.dtype} loss={float(loss.detach()):.4f} "
          f"(bce={parts['bce']:.4f}, tversky={parts['tversky']:.4f}, "
          f"lovasz={parts.get('lovasz', 0.0):.4f})")
    loss.backward()
    clip_value = 1.0 if args.grad_clip is None else float(args.grad_clip)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)) if clip_value > 0 else 0.0
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    if ema is not None:
        ema.update(model)
    torch.cuda.synchronize()
    print(f"[dry-run] backward ok | grad_norm={grad_norm:.4f} | "
          f"alloc={torch.cuda.memory_allocated() / 1e9:.2f}GB "
          f"peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB")

    val_batch = next(iter(val_loader))
    val_model = ema.module if ema is not None else model
    val = evaluate(val_model, [val_batch], device, meta, threshold=args.threshold)
    print(f"[dry-run] val batch ok: n={val['n']} score={val['official_score']:.5f}")

    small_oof = oof_dir.parent / "dryrun" / f"{args.arch}_fold{args.fold}"
    predict_tta_to_dir(val_model, [val_batch], device, small_oof)
    saved = list(Path(small_oof).glob("*.npy"))
    print(f"[dry-run] TTA export ok: {len(saved)} files -> {small_oof}")
    if saved:
        arr = np.load(saved[0])
        print(f"[dry-run] sample prob {saved[0].name}: shape={arr.shape} dtype={arr.dtype} "
              f"range=[{float(arr.min()):.3f},{float(arr.max()):.3f}]")
    torch.save({"arch": args.arch, "fold": args.fold, "model": model.state_dict(),
                "best_score": -1.0, "dry_run": True, "args": vars(args)},
               ckpt_dir / "dryrun.pt")
    print("[dry-run] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
