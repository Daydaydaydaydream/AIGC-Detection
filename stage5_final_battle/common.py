"""Stage 5 final battle - shared utilities.

Isolation: every new product is written under stage5_final_battle/ (plus the
explicitly requested outputs/sub_stage5_* CSV files). Historical files are never
modified.

Hard rules baked in here:
  * HF mirror endpoint set before any model import;
  * official metric = 0.7*IoU + 0.3*Recall (per image, then mean);
  * empty-GT / full-FG masks follow metrics_and_loss conventions.
"""
from __future__ import annotations

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENDPOINT", os.environ["HF_ENDPOINT"])
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import csv
import gc
import sys
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BATTLE = ROOT / "stage5_final_battle"
OUTPUTS = ROOT / "outputs"
DATA = ROOT / "AIGC Detection Dataset 2026"

SPLIT5 = ROOT / "splits" / "folds_phash5.csv"
G_OOF = {k: OUTPUTS / ("phase5_v2/global1024_seg/fold%d/oof" % k) for k in range(5)}
T_OOF = {k: OUTPUTS / ("phase5_v2/trufor_v2_1to1/fold%d/oof" % k) for k in range(4)}
G_TEST = {k: OUTPUTS / ("test_prob_cache/v2_global1024_seg_f%d" % k) for k in range(5)}
T_TEST = {k: OUTPUTS / ("test_prob_cache/v2_trufor1to1_f%d" % k) for k in range(4)}

CN_OOF = {k: BATTLE / ("convnext/oof_fold%d" % k) for k in range(5)}
CN_TEST = {k: BATTLE / ("convnext/test_fold%d" % k) for k in range(5)}
CN_CKPT = {k: BATTLE / ("convnext/fold%d/best.pt" % k) for k in range(5)}

NBINS = 1000          # 1001 edges -> 0.001 threshold resolution
JNB = 101             # joint (G,T) histogram side for fast config search
FOLDS4 = [0, 1, 2, 3]
BUCKETS = ["empty", "tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"]

BATTLE.mkdir(parents=True, exist_ok=True)
LOG_PATH = BATTLE / "battle.log"
STATE_PATH = BATTLE / "state.json"
DASH_PATH = BATTLE / "dashboard.md"


def log(msg: str) -> None:
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _py(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_py),
                    encoding="utf-8")


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def update_state(**kw) -> dict:
    st = load_json(STATE_PATH, {}) or {}
    st.update(kw)
    st["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(STATE_PATH, st)
    return st


def load_split():
    import pandas as pd
    df = pd.read_csv(SPLIT5, dtype={"ID": str})
    df["ID"] = df["ID"].str.zfill(6)
    return df


def load_meta():
    import pandas as pd
    csv.field_size_limit(1_000_000_000)
    df = pd.read_csv(DATA / "train.csv", dtype={"ID": str, "annotation": str})
    df["ID"] = df["ID"].str.zfill(6)
    return df


def load_test_ids():
    import pandas as pd
    df = pd.read_csv(DATA / "test.csv", dtype={"ID": str})
    df["ID"] = df["ID"].str.zfill(6)
    return df


def meta_lookup(df):
    return {str(r.ID): (int(r.height), int(r.width),
                        str(r.annotation) if isinstance(r.annotation, str) else "")
            for r in df.itertuples(index=False)}


def bucket_of(frac: float) -> str:
    f = float(frac)
    if f <= 0.0:
        return "empty"
    if f < 0.01:
        return "tiny_lt1"
    if f < 0.05:
        return "small_1to5"
    if f < 0.20:
        return "medium_5to20"
    return "large_gt20"


def _logit(p):
    p = np.clip(np.asarray(p, np.float32), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fuse(kind: str, g, t, params):
    g = np.asarray(g, np.float32)
    t = np.asarray(t, np.float32)
    if kind == "linear":
        w = float(params["w"])
        return w * t + (1.0 - w) * g
    if kind == "logit":
        w, b = float(params["w"]), float(params.get("b", 0.0))
        z = w * _logit(t) + (1.0 - w) * _logit(g) + b
        return 1.0 / (1.0 + np.exp(-z))
    if kind == "noisyor":
        a, b = float(params["a"]), float(params["b"])
        return 1.0 - np.power(np.clip(1.0 - g, 0, 1), a) * np.power(np.clip(1.0 - t, 0, 1), b)
    if kind == "maxboost":
        wg, wt, wm = float(params["wg"]), float(params["wt"]), float(params["wm"])
        return wg * g + wt * t + wm * np.maximum(g, t)
    raise ValueError(kind)


def recipe_key(kind, params) -> str:
    parts = [kind] + ["%s=%.4g" % (k, float(v)) for k, v in sorted(params.items())]
    return "|".join(parts)


def bucket_table(score, iou, rec, dice, fg, frac):
    names = np.asarray([bucket_of(f) for f in frac])
    out = {}
    for b in BUCKETS:
        sel = np.ones(len(frac), bool) if b == "all" else (names == b)
        if int(sel.sum()) == 0:
            out[b] = {"n": 0}
            continue
        out[b] = {"n": int(sel.sum()),
                  "official_score": float(score[sel].mean()),
                  "dice": float(dice[sel].mean()),
                  "iou": float(iou[sel].mean()),
                  "recall": float(rec[sel].mean()),
                  "gt_area_frac_mean": float(frac[sel].mean())}
    return out


def suffix_counts(hist, thr: float):
    idx = int(round(float(thr) * NBINS))
    idx = max(0, min(NBINS, idx))
    return hist[:, idx:].sum(axis=1)


def official_from_counts(inter, pred, fg):
    inter = inter.astype(np.float64)
    pred = pred.astype(np.float64)
    fg = fg.astype(np.float64)
    union = pred + fg - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1.0), 1.0)
    rec = np.where(fg == 0, 1.0, inter / np.maximum(fg, 1.0))
    score = 0.7 * iou + 0.3 * rec
    both = pred + fg
    dice = np.where(both == 0, 1.0, 2.0 * inter / np.maximum(both, 1.0))
    return score, iou, rec, dice, pred, fg


def score_at_thr(Hgt, Hall, fg, thr: float):
    inter = suffix_counts(Hgt, thr)
    pred = suffix_counts(Hall, thr)
    sc, iou, rec, dice, _, _ = official_from_counts(inter, pred, fg)
    return float(sc.mean()), sc, iou, rec, dice


def score_per_image_thr(Hgt, Hall, fg, thr_idx):
    n = Hgt.shape[0]
    cs_gt = np.concatenate([np.cumsum(Hgt[:, ::-1], axis=1)[:, ::-1],
                            np.zeros((n, 1))], axis=1)
    cs_all = np.concatenate([np.cumsum(Hall[:, ::-1], axis=1)[:, ::-1],
                             np.zeros((n, 1))], axis=1)
    ar = np.arange(n)
    inter = cs_gt[ar, thr_idx].astype(np.float64)
    pred = cs_all[ar, thr_idx].astype(np.float64)
    sc, iou, rec, dice, _, _ = official_from_counts(inter, pred, fg)
    return float(sc.mean()), sc, iou, rec, dice


def fit_platt(Hgt_sum, Hall_sum, iters: int = 400):
    from scipy.optimize import minimize
    centers = (np.arange(NBINS + 1) + 0.5) / (NBINS + 1)
    z = _logit(centers).astype(np.float64)
    pos = np.asarray(Hgt_sum, np.float64)
    neg = np.maximum(np.asarray(Hall_sum, np.float64) - pos, 0.0)

    def nll(theta):
        a, b = float(theta[0]), float(theta[1])
        p = 1.0 / (1.0 + np.exp(-(a * z + b)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -float((pos * np.log(p) + neg * np.log(1.0 - p)).sum())

    res = minimize(nll, [1.0, 0.0], method="Nelder-Mead",
                   options={"maxiter": iters, "xatol": 1e-4, "fatol": 1e-7})
    a, b = float(res.x[0]), float(res.x[1])
    if not np.isfinite(a) or a <= 0:
        a, b = 1.0, 0.0
    return {"a": a, "b": b, "nll": float(res.fun), "success": bool(res.success)}


def calibrated_centers(cal, floor: float = 0.01):
    centers = (np.arange(NBINS + 1) + 0.5) / (NBINS + 1)
    z = _logit(centers)
    p = 1.0 / (1.0 + np.exp(-(cal["a"] * z + cal["b"])))
    p = np.asarray(p, np.float64)
    p[p < floor] = 0.0
    return p


def dynamic_threshold_idx(Hall, pcal, t_lo: float = 0.20, t_hi: float = 0.60):
    w = Hall.astype(np.float64)
    eng = w * pcal[None, :]
    cs_mass = np.cumsum(eng[:, ::-1], axis=1)[:, ::-1]
    cs_cnt = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]
    total_mass = cs_mass[:, 0]
    denom_iou = cs_cnt + total_mass[:, None] - cs_mass
    iou = cs_mass / np.maximum(denom_iou, 1e-9)
    rec = cs_mass / np.maximum(total_mass[:, None], 1e-9)
    obj = 0.7 * iou + 0.3 * rec
    lo = int(round(t_lo * NBINS))
    hi = int(round(t_hi * NBINS))
    obj[:, :lo] = -1.0
    obj[:, hi + 1:] = -1.0
    idx = np.argmax(obj, axis=1).astype(np.int32)
    return idx, obj


def write_submission(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["ID", "Predicted"])
        wr.writerows(rows)
    return path


def decode_rle(rle, h, w):
    from metrics_and_loss import rle_decode
    return rle_decode(rle, (h, w)).astype(np.uint8)


def validate_submission(path, ref_csv=None, expect_empty_max: int = 25):
    import pandas as pd
    path = Path(path)
    test = load_test_ids()
    tids = test.ID.tolist()
    hw = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    df = pd.read_csv(path, dtype={"ID": str}, keep_default_na=False)
    raw = path.read_bytes()
    lines = raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1)
    out = {"file": path.name, "bytes": len(raw), "MB": round(len(raw) / 1e6, 3),
           "lines": int(lines), "rows": int(len(df)),
           "id_order_ok": bool(df.ID.tolist() == tids), "empty_images": 0,
           "mean_mask_area": None, "mean_dice_vs_ref": None,
           "mean_iou_vs_ref": None, "ref": None}
    areas = []
    refm = None
    if ref_csv is not None and Path(ref_csv).exists():
        ref = pd.read_csv(ref_csv, dtype={"ID": str}, keep_default_na=False)
        refm = {r.ID: r.Predicted for r in ref.itertuples(index=False)}
        out["ref"] = Path(ref_csv).name
    dices, ious = [], []
    for r in df.itertuples(index=False):
        h, w = hw[str(r.ID)]
        m = decode_rle(r.Predicted, h, w)
        ms = int(m.sum())
        areas.append(float(m.mean()))
        if ms == 0:
            out["empty_images"] += 1
        if refm is not None and str(r.ID) in refm:
            mr = decode_rle(refm[str(r.ID)], h, w)
            rs = int(mr.sum())
            it = int((m & mr).sum())
            dices.append(1.0 if ms + rs == 0 else 2.0 * it / (ms + rs))
            ious.append(1.0 if ms + rs - it == 0 else it / (ms + rs - it))
    if areas:
        out["mean_mask_area"] = float(np.mean(areas))
    if dices:
        out["mean_dice_vs_ref"] = float(np.mean(dices))
        out["mean_iou_vs_ref"] = float(np.mean(ious))
    out["ok"] = bool(out["lines"] == 501 and out["rows"] == 500 and out["id_order_ok"]
                     and 0 <= out["empty_images"] <= expect_empty_max)
    return out


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def render_dashboard(rows, extra_md: str = "") -> Path:
    lines = ["# Stage 5 实时看板 / Live Battle Dashboard", "",
             "_updated: %s (Asia/Shanghai)_" % time.strftime("%Y-%m-%d %H:%M:%S"), "",
             "| 阶段 | 状态 | 关键指标 | 备注 |", "|---|---|---|---|"]
    for d in rows:
        lines.append("| %s | %s | %s | %s |" % (d.get("stage", "-"), d.get("status", "-"),
                                                d.get("metric", "-"), d.get("note", "-")))
    st = load_json(STATE_PATH, {}) or {}
    if st:
        lines += ["", "## state.json", "", "~~~json", json.dumps(st, indent=2, ensure_ascii=False), "~~~"]
    if extra_md:
        lines += ["", extra_md]
    DASH_PATH.write_text("\n".join(lines), encoding="utf-8")
    return DASH_PATH