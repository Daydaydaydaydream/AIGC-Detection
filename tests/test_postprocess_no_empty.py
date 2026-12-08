"""CPU-only tests for no-empty-prior post-processing operators."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from postprocess.no_empty_cc import (  # noqa: E402
    hysteresis_cc,
    non_empty_fallback,
    relative_satellite_prune,
)


def test_non_empty_fallback_never_empty():
    for value in (0.0, 0.01, 0.2):
        prob = np.full((32, 32), value, dtype=np.float32)
        mask = non_empty_fallback(prob, t=0.8, fallback_ratio=0.5)
        assert mask.sum() > 0
        assert mask.dtype == np.uint8


def test_hysteresis_keeps_connected_weak_boundary_drops_isolated():
    prob = np.zeros((48, 48), dtype=np.float32)
    prob[10:20, 10:20] = 0.9         # high seed
    prob[9:21, 9:21] = np.maximum(prob[9:21, 9:21], 0.30)  # weak halo
    prob[35:39, 35:39] = 0.32        # isolated weak blob (no seed)
    out = hysteresis_cc(prob, t_high=0.6, t_low=0.25, min_area=0, fallback_ratio=0.5)
    assert out[10:20, 10:20].all()
    assert out[9, 9] and out[20, 20]      # weak boundary attached to seed kept
    assert not out[35:39, 35:39].any()    # isolated low-confidence blob removed
    assert out.sum() > 0


def test_hysteresis_all_empty_falls_back_non_empty():
    prob = np.full((24, 24), 0.02, dtype=np.float32)
    out = hysteresis_cc(prob, t_high=0.9, t_low=0.5)
    assert out.sum() > 0


def test_relative_satellite_prune_keeps_main_component():
    prob = np.zeros((48, 48), dtype=np.float32)
    prob[8:18, 8:18] = 0.9      # main
    prob[30:33, 32:35] = 0.35   # weak satellite
    out = relative_satellite_prune(prob, t=0.25, min_sat_area=16,
                                   sat_peak_thresh=0.5, rel_peak_ratio=0.5)
    assert out[8:18, 8:18].all()
    assert not out[30:33, 32:35].any()
    assert out.sum() >= 100
