"""Official metrics, losses, hysteresis post-processing and column-major RLE.

Competition score (per image, then equal-weight mean):
    official_score = 0.7 * mean_iou + 0.3 * mean_recall

Boundary convention used everywhere in this project
---------------------------------------------------
* gt_sum == 0 and pred_sum == 0 -> IoU = 1.0, Recall = 1.0
* gt_sum == 0 and pred_sum  > 0 -> IoU = 0.0, Recall = 1.0
  (the 5000 training masks are all non-empty, so this edge case never fires on
   this dataset; the convention is kept explicit for unit tests)
* otherwise IoU = inter / union, Recall = inter / gt_sum
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover
    _ndimage = None


# ---------------------------------------------------------------------------
# Area buckets (GT edit-area fraction) and exact labels requested by the spec.
# ---------------------------------------------------------------------------
BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("0%", 0.0, 0.0),
    ("(0, 2%)", 0.0, 0.02),
    ("[2%, 10%)", 0.02, 0.10),
    ("[10%, 30%)", 0.10, 0.30),
    ("[30%, 100%]", 0.30, 1.0 + 1e-12),
)
BUCKET_LABELS: Tuple[str, ...] = tuple(b[0] for b in BUCKETS)
# Backwards-compatible alias used by earlier diagnostics code.
AREA_BUCKETS = BUCKETS


def area_bucket_name(area_frac: float) -> str:
    """Return the bucket label for a GT edit-area fraction."""
    f = float(area_frac)
    if f <= 0.0:
        return "0%"
    if f < 0.02:
        return "(0, 2%)"
    if f < 0.10:
        return "[2%, 10%)"
    if f < 0.30:
        return "[10%, 30%)"
    return "[30%, 100%]"


def _as_2d_bool(arr, name: str = "mask") -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2D (H, W), got shape {a.shape}")
    return a.astype(bool, copy=False)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_image_metrics(pred_bin, gt_bin) -> Dict[str, float]:
    """Official per-image IoU / Recall / weighted score.

    Parameters
    ----------
    pred_bin, gt_bin : 2D boolean or 0/1 array of identical shape (H, W).

    Returns
    -------
    dict with keys iou, recall, official_score, gt_area_frac.
    """
    pred = _as_2d_bool(pred_bin, "pred_bin")
    gt = _as_2d_bool(gt_bin, "gt_bin")
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    inter = float(np.logical_and(pred, gt).sum())
    pred_sum = float(pred.sum())
    gt_sum = float(gt.sum())
    union = pred_sum + gt_sum - inter

    if gt_sum == 0.0:
        if pred_sum == 0.0:
            iou, recall = 1.0, 1.0
        else:
            iou, recall = 0.0, 1.0
    else:
        iou = inter / union if union > 0 else 0.0
        recall = inter / gt_sum

    return {
        "iou": float(iou),
        "recall": float(recall),
        "official_score": float(0.7 * iou + 0.3 * recall),
        "gt_area_frac": float(gt_sum / float(gt.size)),
    }


def summarize_metrics(iou: Sequence[float], recall: Sequence[float],
                      gt_frac: Sequence[float]) -> Dict[str, object]:
    """Aggregate per-image metrics into means plus the area-bucket table."""
    iou_arr = np.asarray(iou, dtype=np.float64)
    rec_arr = np.asarray(recall, dtype=np.float64)
    frac_arr = np.asarray(gt_frac, dtype=np.float64)
    n = int(iou_arr.size)
    if n == 0:
        out: Dict[str, object] = {"n": 0, "mean_iou": 0.0, "mean_recall": 0.0,
                                  "official_score": 0.0, "buckets": {}}
        for label in BUCKET_LABELS:
            out["buckets"][label] = {"n": 0}
        return out

    score_arr = 0.7 * iou_arr + 0.3 * rec_arr
    buckets: Dict[str, Dict[str, float]] = {}
    names = np.asarray([area_bucket_name(f) for f in frac_arr])
    for label in BUCKET_LABELS:
        sel = names == label
        cnt = int(sel.sum())
        if cnt == 0:
            buckets[label] = {"n": 0}
            continue
        buckets[label] = {
            "n": cnt,
            "mean_iou": float(iou_arr[sel].mean()),
            "mean_recall": float(rec_arr[sel].mean()),
            "official_score": float(score_arr[sel].mean()),
            "mean_gt_area_frac": float(frac_arr[sel].mean()),
        }
    return {
        "n": n,
        "mean_iou": float(iou_arr.mean()),
        "mean_recall": float(rec_arr.mean()),
        "official_score": float(score_arr.mean()),
        "buckets": buckets,
    }


def evaluate_dataset(preds_list: Sequence[np.ndarray], gts_list: Sequence[np.ndarray]) -> Dict[str, object]:
    """Evaluate a dataset of binary masks (lists of 2D arrays).

    Returns mean_iou, mean_recall, official_score and the buckets table keyed by
    0%, (0, 2%), [2%, 10%), [10%, 30%), [30%, 100%].
    """
    if len(preds_list) != len(gts_list):
        raise ValueError(f"len(preds)={len(preds_list)} != len(gts)={len(gts_list)}")
    ious, recs, fracs = [], [], []
    for pred, gt in zip(preds_list, gts_list):
        m = compute_image_metrics(pred, gt)
        ious.append(m["iou"])
        recs.append(m["recall"])
        fracs.append(m["gt_area_frac"])
    return summarize_metrics(ious, recs, fracs)


def compute_official_metrics(preds_bin, targets_bin, return_per_image: bool = False) -> Dict[str, object]:
    """Batched convenience wrapper around compute_image_metrics.

    Kept for callers that already hold (N, H, W) arrays; train.py uses the
    streaming summarize_metrics() path instead of materialising all masks.
    """
    preds = np.asarray(preds_bin)
    targets = np.asarray(targets_bin)
    if preds.ndim == 2:
        preds, targets = preds[None], targets[None]
    if preds.shape != targets.shape:
        raise ValueError(f"shape mismatch: preds {preds.shape} vs targets {targets.shape}")
    ious, recs, fracs = [], [], []
    for p, t in zip(preds, targets):
        m = compute_image_metrics(p, t)
        ious.append(m["iou"])
        recs.append(m["recall"])
        fracs.append(m["gt_area_frac"])
    out = summarize_metrics(ious, recs, fracs)
    if return_per_image:
        out["iou"] = np.asarray(ious)
        out["recall"] = np.asarray(recs)
        out["score"] = 0.7 * out["iou"] + 0.3 * out["recall"]
        out["gt_area_frac"] = np.asarray(fracs)
    return out


def bucket_metrics(preds_bin, targets_bin) -> Dict[str, Dict[str, float]]:
    """Per-area-bucket diagnostics (returns the buckets table only)."""
    return dict(compute_official_metrics(preds_bin, targets_bin)["buckets"])


# ---------------------------------------------------------------------------
# Loss: SamplewiseTverskyBCELoss (asymmetric, float32, per-image denominators)
# ---------------------------------------------------------------------------
class SamplewiseTverskyBCELoss(nn.Module):
    """0.5 * BCEWithLogits + 0.5 * (1 - samplewise Tversky).

    alpha weights false positives and beta weights false negatives; beta > alpha
    penalises missed edit pixels (aligns with the 0.3 * Recall term). All maths
    is forced to float32 to avoid BF16 precision loss.
    """

    def __init__(self, alpha: float = 0.3, beta: float = 0.7,
                 bce_weight: float = 0.5, eps: float = 1e-6):
        super().__init__()
        if alpha < 0 or beta < 0:
            raise ValueError("alpha/beta must be non-negative")
        if not 0.0 <= float(bce_weight) <= 1.0:
            raise ValueError("bce_weight must be in [0, 1]")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.bce_weight = float(bce_weight)
        self.eps = float(eps)
        self.last_parts: Dict[str, float] = {"bce": 0.0, "tversky": 1.0}

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits32 = logits.float()
        targets32 = targets.float()
        if targets32.shape != logits32.shape:
            if targets32.ndim == logits32.ndim - 1:
                targets32 = targets32.unsqueeze(1)
            else:
                raise ValueError(f"shapes differ: logits {logits32.shape} targets {targets32.shape}")

        bce = F.binary_cross_entropy_with_logits(logits32, targets32)
        probs = torch.sigmoid(logits32).flatten(1)
        t = targets32.flatten(1)
        tp = (probs * t).sum(dim=1)
        fp = (probs * (1.0 - t)).sum(dim=1)
        fn = ((1.0 - probs) * t).sum(dim=1)
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        tversky_loss = (1.0 - tversky).mean()
        loss = self.bce_weight * bce + (1.0 - self.bce_weight) * tversky_loss
        self.last_parts = {"bce": float(bce.detach()),
                           "tversky": float(tversky.detach().mean())}
        return loss


def build_loss(alpha: float = 0.3, beta: float = 0.7,
               bce_weight: float = 0.5, eps: float = 1e-6) -> SamplewiseTverskyBCELoss:
    return SamplewiseTverskyBCELoss(alpha=alpha, beta=beta, bce_weight=bce_weight, eps=eps)


# ---------------------------------------------------------------------------
# Hysteresis post-processing
# ---------------------------------------------------------------------------
def precompute_low_components(prob, t_low: float, connectivity: int = 8) -> Dict[str, object]:
    """One connected-component labelling per t_low, reusable across the grid.

    Returns a dict with labels (int32 HxW), stats (N x 5) and n. Grid search can
    then evaluate any (t_high, min_area, fill_holes) candidate from the same
    labelling without recomputing connected components.
    """
    if cv2 is None:  # pragma: no cover
        raise ImportError("opencv-python-headless is required for hysteresis")
    p = np.asarray(prob, dtype=np.float32)
    if p.ndim != 2:
        raise ValueError("prob must be a 2D array")
    low = (p > float(t_low)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(low, connectivity=connectivity)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        if _ndimage is not None:
            max_prob = np.asarray(_ndimage.maximum(p, labels, index=np.arange(1, n)),
                                  dtype=np.float32)
        else:  # pragma: no cover - numpy fallback
            flat = labels.ravel()
            max_prob = np.empty(n - 1, dtype=np.float32)
            for lb in range(1, n):
                max_prob[lb - 1] = float(p.ravel()[flat == lb].max())
    else:
        areas = np.empty(0, dtype=np.float64)
        max_prob = np.empty(0, dtype=np.float32)
    return {"labels": labels, "stats": stats, "n": int(n), "t_low": float(t_low),
            "areas": areas, "max_prob": max_prob}


def apply_hysteresis(prob, t_high: float, t_low: float, min_area: int = 0,
                     fill_holes: bool = False, connectivity: int = 8) -> np.ndarray:
    """Vectorised double-threshold hysteresis segmentation.

    1. label the low mask (prob > t_low) once via precompute_low_components;
    2. keep labels overlapping at least one pixel of prob > t_high (label 0 excluded);
    3. drop components with area < min_area;
    4. optionally fill holes with scipy.ndimage.binary_fill_holes.

    Returns a uint8 {0,1} mask (as specified).
    """
    if cv2 is None:  # pragma: no cover
        raise ImportError("opencv-python-headless is required for hysteresis")
    p = np.asarray(prob, dtype=np.float32)
    if p.ndim != 2:
        raise ValueError("prob must be a 2D array")
    t_high = float(t_high)
    t_low = float(t_low)
    min_area = int(max(0, min_area))

    comp = precompute_low_components(p, t_low, connectivity=connectivity)
    labels = comp["labels"]
    stats = comp["stats"]
    n = int(comp["n"])
    if n <= 1:
        return np.zeros(p.shape, dtype=np.uint8)

    high = p > t_high
    if not high.any():
        return np.zeros(p.shape, dtype=np.uint8)
    valid = np.unique(labels[high])
    valid = valid[valid != 0]
    if valid.size == 0:
        return np.zeros(p.shape, dtype=np.uint8)
    if min_area > 0:
        keep = stats[valid, cv2.CC_STAT_AREA] >= min_area
        valid = valid[keep]
        if valid.size == 0:
            return np.zeros(p.shape, dtype=np.uint8)

    mask = np.isin(labels, valid).astype(np.uint8)
    if fill_holes and _ndimage is not None:
        mask = _ndimage.binary_fill_holes(mask).astype(np.uint8)
    return mask


def apply_postproc(prob, mode: str, threshold: float = 0.40, t_high: float = 0.45,
                   t_low: float = 0.20, min_area: int = 0,
                   fill_holes: bool = False) -> np.ndarray:
    """Dispatch single-threshold or hysteresis post-processing (uint8 mask)."""
    p = np.asarray(prob, dtype=np.float32)
    if mode == "single":
        return (p > float(threshold)).astype(np.uint8)
    if mode == "hysteresis":
        return apply_hysteresis(p, t_high=t_high, t_low=t_low,
                                min_area=min_area, fill_holes=fill_holes)
    raise ValueError(f"unknown postproc mode {mode!r}")


# ---------------------------------------------------------------------------
# Column-major (Fortran order, 1-indexed) RLE - Version 4 convention
# ---------------------------------------------------------------------------
def _shape_hw(shape) -> Tuple[int, int]:
    if isinstance(shape, (tuple, list, np.ndarray)) and len(shape) == 2:
        return int(shape[0]), int(shape[1])
    raise ValueError(f"shape must be (H, W), got {shape!r}")


def rle_encode(mask) -> str:
    """Encode a binary 2D mask with column-major (Fortran order) 1-indexed RLE.

    An all-zero mask encodes to the empty string, matching the Version 4
    submission format (blank Predicted field).
    """
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("mask must be 2D")
    flat = (m.ravel(order="F") > 0).astype(np.uint8)
    if not flat.any():
        return ""
    padded = np.concatenate(([0], flat, [0]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = ends - starts
    return " ".join(f"{int(s) + 1} {int(l)}" for s, l in zip(starts, lengths))


def rle_decode(rle_str, shape, width: int | None = None) -> np.ndarray:
    """Decode a column-major 1-indexed RLE string.

    Accepts either rle_decode(s, (H, W)) or rle_decode(s, H, W). A blank/None
    annotation decodes to an all-zero mask.
    """
    if width is not None:
        h, w = int(shape), int(width)
    else:
        h, w = _shape_hw(shape)
    out = np.zeros(h * w, dtype=np.uint8)
    if rle_str is None:
        return out.reshape((h, w), order="F")
    s = str(rle_str).strip()
    if not s:
        return out.reshape((h, w), order="F")
    tokens = s.split()
    if len(tokens) % 2 != 0:
        raise ValueError(f"invalid RLE: odd number of tokens ({len(tokens)})")
    starts = np.asarray(tokens[0::2], dtype=np.int64)
    lengths = np.asarray(tokens[1::2], dtype=np.int64)
    if (starts < 1).any() or (lengths < 1).any():
        raise ValueError("invalid RLE: starts/lengths must be >= 1")
    ends = starts - 1 + lengths
    if (ends > h * w).any():
        raise ValueError(f"invalid RLE: a run ends past H*W={h * w}")
    for a, b in zip((starts - 1).tolist(), ends.tolist()):
        out[a:b] = 1
    return out.reshape((h, w), order="F")


def rle_roundtrip_ok(mask) -> bool:
    m = np.asarray(mask).astype(np.uint8)
    return np.array_equal(rle_decode(rle_encode(m), m.shape).astype(bool), m.astype(bool))
