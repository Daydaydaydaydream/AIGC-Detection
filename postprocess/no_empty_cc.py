"""No-empty-prior connected-component post-processing operators.

The competition training set has no empty GT masks (empty = 0), so a prediction
that is entirely empty is always a precision loss without any compensating
recall benefit. These operators keep at least one foreground component.

All functions take a 2D float probability map and return a uint8 {0,1} mask.
Pure numpy / OpenCV / scipy.ndimage; CPU only.
"""
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

try:
    from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover
    _ndimage = None


def _fallback_component(prob: np.ndarray, t: float, fallback_ratio: float) -> np.ndarray:
    maxp = float(prob.max())
    if maxp <= 0.0:
        # Degenerate all-zero probability: return the single argmax pixel.
        out = np.zeros(prob.shape, dtype=np.uint8)
        y, x = np.unravel_index(int(np.argmax(prob)), prob.shape)
        out[y, x] = 1
        return out
    base = (prob >= maxp * float(fallback_ratio)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(base, connectivity=8)
    if n <= 1:
        out = np.zeros(prob.shape, dtype=np.uint8)
        y, x = np.unravel_index(int(np.argmax(prob)), prob.shape)
        out[y, x] = 1
        return out
    y, x = np.unravel_index(int(np.argmax(prob)), prob.shape)
    lb = int(labels[y, x])
    if lb == 0:
        # argmax sits outside the ratio mask (should not happen); pick biggest comp.
        lb = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == lb).astype(np.uint8)


def non_empty_fallback(prob: np.ndarray, t: float, fallback_ratio: float = 0.5) -> np.ndarray:
    """Operator A: threshold; if empty, keep the main component of a relative mask."""
    base = (prob > float(t)).astype(np.uint8)
    if base.any():
        return base
    return _fallback_component(prob, t, fallback_ratio)


def hysteresis_cc(prob: np.ndarray, t_high: float, t_low: float,
                  min_area: int = 0, fallback_ratio: float = 0.5) -> np.ndarray:
    """Operator B: hysteresis connection with a non-empty fallback."""
    t_high = float(t_high)
    t_low = float(t_low)
    seeds = prob > t_high
    low = (prob > t_low).astype(np.uint8)
    if not seeds.any():
        return _fallback_component(prob, t_low, fallback_ratio)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(low, connectivity=8)
    if n <= 1:
        return _fallback_component(prob, t_low, fallback_ratio)
    valid = np.unique(labels[seeds])
    valid = valid[valid != 0].astype(np.int64)
    if valid.size == 0:
        return _fallback_component(prob, t_low, fallback_ratio)
    if min_area > 0:
        valid = valid[stats[valid, cv2.CC_STAT_AREA] >= int(min_area)]
        if valid.size == 0:
            return _fallback_component(prob, t_low, fallback_ratio)
    mask = np.isin(labels, valid).astype(np.uint8)
    if not mask.any():
        return _fallback_component(prob, t_low, fallback_ratio)
    return mask


def relative_satellite_prune(prob: np.ndarray, t: float,
                             min_sat_area: int = 64,
                             sat_peak_thresh: float = 0.5,
                             rel_peak_ratio: float = 0.5,
                             fallback_ratio: float = 0.5) -> np.ndarray:
    """Operator C: always keep the main component; prune weak detached satellites."""
    base = (prob > float(t)).astype(np.uint8)
    if not base.any():
        return _fallback_component(prob, t, fallback_ratio)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(base, connectivity=8)
    if n <= 1:
        return base
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    if _ndimage is not None:
        peaks = np.asarray(_ndimage.maximum(prob, labels, index=np.arange(1, n)),
                           dtype=np.float64).reshape(-1)
    else:  # pragma: no cover
        peaks = np.array([float(prob[labels == lb].max()) for lb in range(1, n)])
    scores = (areas ** 0.25) * peaks
    main_idx = int(np.argmax(scores))
    main_peak = float(peaks[main_idx])
    keep = np.ones(n - 1, dtype=bool)
    for i in range(n - 1):
        if i == main_idx:
            continue
        too_weak = peaks[i] < main_peak * float(rel_peak_ratio)
        too_small_weak = (areas[i] < float(min_sat_area)) and (peaks[i] < float(sat_peak_thresh))
        if too_weak or too_small_weak:
            keep[i] = False
    keep_labels = np.nonzero(keep)[0] + 1
    mask = np.isin(labels, keep_labels).astype(np.uint8)
    if not mask.any():
        return _fallback_component(prob, t, fallback_ratio)
    return mask


OPERATORS = ("non_empty_fallback", "hysteresis_cc", "relative_satellite_prune")


def apply_operator(name: str, prob: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float32)
    if name == "non_empty_fallback":
        return non_empty_fallback(prob, params["t"], params.get("fallback_ratio", 0.5))
    if name == "hysteresis_cc":
        return hysteresis_cc(prob, params["t_high"], params["t_low"],
                             int(params.get("min_area", 0)),
                             params.get("fallback_ratio", 0.5))
    if name == "relative_satellite_prune":
        return relative_satellite_prune(prob, params["t"],
                                        int(params.get("min_sat_area", 64)),
                                        params.get("sat_peak_thresh", 0.5),
                                        params.get("rel_peak_ratio", 0.5),
                                        params.get("fallback_ratio", 0.5))
    raise ValueError(f"unknown operator {name!r}")
