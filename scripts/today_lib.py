"""Shared helpers for the 2026-12-08 low-priority CPU experiments.

Hard isolation rules (GPU Stage 3 training is running in the background):
  * CUDA is never touched: CUDA_VISIBLE_DEVICES=""
  * every process runs at Windows BELOW_NORMAL_PRIORITY_CLASS
  * at most 4 worker processes, BLAS/OMP/MKL threads pinned to 1
  * strictly streaming: one probability map in RAM at a time per worker

Score convention (identical to scripts/stage2_full_oof.py, the validated anchor):
    official_score = mean_i (0.7 * IoU_i + 0.3 * Recall_i)
Probability histograms use NB = 1001 bins, index = floor(p*1000), so a
threshold t (multiple of 0.001) keeps bins >= round(t*1000).  This is exactly
equivalent to the 101-bin scheme of stage 2 at thresholds that are multiples of
0.01, which is why the 0.9632430093739187 anchor reproduces bit-for-bit.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"D:/projects/AIGC_Detection_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTD = ROOT / "outputs" / "today_cpu_exp"
OUTD.mkdir(parents=True, exist_ok=True)

NB = 1001          # exact histogram bins: floor(p*1000)
NSCREEN = 2001     # cv2 screening histogram bins (ranking only)
MAX_WORKERS = 4

BUCKETS = ["empty", "tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"]
ANCHOR = 0.9632430093739187
ANCHOR_F0 = 0.9648998188320573
ANCHOR_F1 = 0.9615861999157802
BASE_W, BASE_T = 0.40, 0.41


def set_below_normal() -> None:
    """Windows BELOW_NORMAL_PRIORITY_CLASS (0x4000); harmless if unavailable."""
    try:
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def bucket_of(f: float) -> str:
    if f <= 0.0:
        return "empty"
    if f < 0.01:
        return "tiny_lt1"
    if f < 0.05:
        return "small_1to5"
    if f < 0.20:
        return "medium_5to20"
    return "large_gt20"


def metrics(inter, pred, fg):
    """Per-image official score / dice / iou / recall from integer counts."""
    inter = np.asarray(inter, np.float64)
    pred = np.asarray(pred, np.float64)
    fg = np.asarray(fg, np.float64)
    union = pred + fg - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1.0), 1.0)
    rec = np.where(fg == 0, 1.0, inter / np.maximum(fg, 1.0))
    score = 0.7 * iou + 0.3 * rec
    tot = pred + fg
    dice = np.where(tot > 0, 2.0 * inter / np.maximum(tot, 1.0), 1.0)
    return score, dice, iou, rec


def _suffix(h):
    """s[i] = sum_{j>=i} h[j]; length len(h)+1."""
    s = np.zeros(len(h) + 1, np.int64)
    s[:-1] = np.cumsum(h[::-1])[::-1]
    return s


def hist_exact(p: np.ndarray, gt: np.ndarray):
    """Exact NB-bin histogram of p, split by GT class. Streaming-friendly."""
    pf = np.reshape(p, -1)
    b = pf * 1000.0
    np.clip(b, 0.0, 1000.0, out=b)
    bi = b.astype(np.intp)
    hall = np.bincount(bi, minlength=NB)[:NB]
    gtf = np.reshape(gt, -1)
    if gtf.any():
        hpos = np.bincount(bi[gtf], minlength=NB)[:NB]
    else:
        hpos = np.zeros(NB, np.int64)
    return hpos.astype(np.int64), (hall - hpos).astype(np.int64)


def counts_at(hpos, hneg, idx):
    """(inter, pred) pixel counts at each threshold index."""
    sp = _suffix(hpos)
    sn = _suffix(hneg)
    inter = sp[idx]
    pred = sp[idx] + sn[idx]
    return inter, pred


def hist_screen(p: np.ndarray, gt: np.ndarray):
    """Fast cv2 histogram used only to RANK candidate maps (not for reporting).

    p is clipped to [0, 1] first: a fused float32 map can exceed 1.0 by one ulp, and
    cv2 silently drops out-of-range pixels, which would drop exactly the confident
    foreground core of the map.
    """
    import cv2
    pc = np.clip(p, 0.0, 1.0)
    hall = cv2.calcHist([pc], [0], None, [NSCREEN], [0.0, 1.0]).ravel()
    if gt.any():
        hpos = cv2.calcHist([pc], [0], gt.astype(np.uint8), [NSCREEN], [0.0, 1.0]).ravel()
    else:
        hpos = np.zeros(NSCREEN, np.float64)
    return hpos.astype(np.int64), arr_sub(hall, hpos)


def arr_sub(hall, hpos):
    return np.maximum(np.asarray(hall, np.int64) - np.asarray(hpos, np.int64), 0)


def counts_at_screen(hpos, hneg, idx):
    sp = _suffix(hpos)
    sn = _suffix(hneg)
    return sp[idx], sp[idx] + sn[idx]


def make_map(kind: str, params: dict, g: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build one fused probability map from Global1024 (g) and TruFor v2 (t)."""
    if kind == "lin":
        wv = params["w"]
        return np.float32(wv) * t + np.float32(1.0 - wv) * g
    if kind == "soft":
        w = np.float32(params["w"])
        g0, g1 = float(params["g0"]), float(params["g1"])
        gate = np.clip((g - np.float32(g0)) / np.float32(g1 - g0), 0.0, 1.0)
        return (np.float32(1.0) - w) * g + w * t * gate
    if kind == "logit":
        w = np.float32(params["w"])
        gc = np.clip(g, 1e-4, 1.0 - 1e-4)
        tc = np.clip(t, 1e-4, 1.0 - 1e-4)
        lg = np.log(gc / (np.float32(1.0) - gc))
        lt = np.log(tc / (np.float32(1.0) - tc))
        return (np.float32(1.0) / (np.float32(1.0) + np.exp(-((np.float32(1.0) - w) * lg + w * lt)))).astype(np.float32)
    raise ValueError(kind)


def iter_maps(specs, g, t):
    """Yield (index, spec, map) building shared intermediates (logits/gates) once."""
    lg = lt = None
    if any(s["kind"] == "logit" for s in specs):
        gc = np.clip(g, 1e-4, np.float32(1.0) - 1e-4)
        tc = np.clip(t, 1e-4, np.float32(1.0) - 1e-4)
        lg = np.log(gc / (np.float32(1.0) - gc)).astype(np.float32)
        lt = np.log(tc / (np.float32(1.0) - tc)).astype(np.float32)
        del gc, tc
    gates = {}
    for i, s in enumerate(specs):
        k = s["kind"]
        if k == "lin":
            out = make_map("lin", s, g, t)
        elif k == "soft":
            key = (s["g0"], s["g1"])
            if key not in gates:
                gates[key] = np.clip((g - np.float32(s["g0"])) /
                                     np.float32(s["g1"] - s["g0"]), 0.0, 1.0)
            w = np.float32(s["w"])
            out = (np.float32(1.0) - w) * g + w * (t * gates[key])
        else:
            w = np.float32(s["w"])
            x = (np.float32(1.0) - w) * lg + w * lt
            out = (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)
            del x
        yield i, s, out
        del out


def map_label(spec) -> str:
    kind = spec["kind"]
    if kind == "lin":
        return f"lin_w{spec['w']:.2f}"
    if kind == "soft":
        return f"soft_g{spec['g0']:.2f}_{spec['g1']:.2f}_w{spec['w']:.2f}"
    if kind == "logit":
        return f"logit_w{spec['w']:.2f}"
    raise ValueError(kind)


def or_gate_thresholds():
    thr_g = [round(x, 3) for x in np.arange(0.36, 0.4401, 0.02)]
    thr_gate = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
    thr_t = [round(x, 3) for x in np.arange(0.75, 0.9601, 0.03)]
    return thr_g, thr_gate, thr_t


def or_configs():
    thr_g, thr_gate, thr_t = or_gate_thresholds()
    out = []
    for a in thr_g:
        for b in thr_gate:
            for c in thr_t:
                out.append((a, b, c))
    return out


def or_counts_image(g, t, gt, cfgs, nb=200):
    """Exact (inter, pred) for every OR-gate config, from a 2D (g,t) histogram."""
    gi = np.clip((g * float(nb)).astype(np.int32), 0, nb - 1)
    ti = np.clip((t * float(nb)).astype(np.int32), 0, nb - 1)
    code = np.reshape(gi * nb + ti, -1)
    gtf = np.reshape(gt, -1)
    hall = np.bincount(code, minlength=nb * nb).reshape(nb, nb)
    if gtf.any():
        hpos = np.bincount(code[gtf], minlength=nb * nb).reshape(nb, nb)
    else:
        hpos = np.zeros((nb, nb), np.int64)
    del code, gi, ti, gtf

    def prep(h):
        row = h.sum(1)
        st = np.zeros(nb + 1, np.int64)
        st[:-1] = np.cumsum(row[::-1])[::-1]
        cs = np.cumsum(h[:, ::-1], axis=1)[:, ::-1]      # cs[i,j] = sum_{jj>=j} h[i,jj]
        pre = np.zeros((nb + 1, nb + 1), np.int64)
        pre[1:, :nb] = np.cumsum(cs, axis=0)
        return st, pre

    st_a, pre_a = prep(hall)
    st_p, pre_p = prep(hpos)
    n = len(cfgs)
    inter = np.zeros(n, np.int64)
    pred = np.zeros(n, np.int64)
    for k, (tg, tgate, tt) in enumerate(cfgs):
        ig = int(round(tg * nb))
        igate = int(round(tgate * nb))
        it = int(round(tt * nb))
        pred[k] = st_a[ig] + (pre_a[ig, it] - pre_a[igate, it])
        inter[k] = st_p[ig] + (pre_p[ig, it] - pre_p[igate, it])
    return inter, pred


def bucket_table(score, dice, iou, rec, pred, fg, frac):
    names = np.asarray([bucket_of(f) for f in frac])
    out = {}
    for b in BUCKETS:
        sel = np.ones(len(frac), bool) if b == "all" else (names == b)
        n = int(sel.sum())
        if n == 0:
            out[b] = {"n": 0}
            continue
        out[b] = {
            "n": n,
            "official_score": float(score[sel].mean()),
            "dice": float(dice[sel].mean()),
            "iou": float(iou[sel].mean()),
            "recall": float(rec[sel].mean()),
            "gt_area_frac_mean": float(frac[sel].mean()),
            "empty_gt_false_positives": int(((fg == 0) & (pred > 0))[sel].sum()),
        }
    return out


def log(*a):
    print(*a, flush=True)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
