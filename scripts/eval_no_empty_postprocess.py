"""CPU-only 2-fold nested evaluation of no-empty-prior post-processing operators.

Baseline:
  * fixed single threshold 0.40
  * current outputs/best_postproc.json if present (same as Phase 1 inference)

Operators (postprocess/no_empty_cc.py):
  A non_empty_fallback
  B hysteresis_cc + non-empty fallback
  C relative_satellite_prune

Protocol (identical to scripts/oof_nested_search.py):
  fit on Fold 0 -> evaluate locked on Fold 1
  fit on Fold 1 -> evaluate locked on Fold 0
  pooled nested score = mean of the two cross-fold scores

Usage
-----
CUDA_VISIBLE_DEVICES="" python scripts/eval_no_empty_postprocess.py ^
  --outputs outputs --archs convnext_base --folds 0,1 ^
  --out_json outputs/no_empty_postprocess_eval.json
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("USE_HUB_KERNELS", "0")

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import load_train_meta, meta_lookup  # noqa: E402
from metrics_and_loss import (apply_postproc, compute_image_metrics,  # noqa: E402
                              precompute_low_components, rle_decode)
from postprocess.no_empty_cc import apply_operator  # noqa: E402

BUCKETS = [("tiny", 0.0, 0.01), ("small", 0.01, 0.05),
           ("medium", 0.05, 0.20), ("large", 0.20, 1.0 + 1e-12)]
A_T = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
A_RATIO = [0.3, 0.5, 0.7]
B_HIGH = [0.40, 0.45, 0.50, 0.55]
B_LOW = [0.20, 0.25, 0.30, 0.35]
B_AREA = [0, 32]
C_T = [0.35, 0.40, 0.45, 0.50]
C_SAT_AREA = [16, 64, 256]
C_SAT_PEAK = [0.4, 0.6, 0.8]
C_REL_PEAK = [0.3, 0.5, 0.7]


def bucket_of(frac: float) -> str:
    if frac < 0.01:
        return "tiny"
    if frac < 0.05:
        return "small"
    if frac < 0.20:
        return "medium"
    return "large"


class Provider:
    def __init__(self, outputs: Path, arch: str, folds: Sequence[int]):
        self.outputs = outputs
        self.arch = arch
        self.dirs = {}
        for k in folds:
            d = outputs / f"{arch}_fold{k}" / "oof"
            if not d.is_dir():
                d = outputs / "oof" / arch / f"fold{k}"
            if not d.is_dir():
                raise FileNotFoundError(f"missing OOF for {arch} fold {k}")
            self.dirs[k] = d

    def ids(self, fold: int) -> List[str]:
        return sorted(p.stem for p in self.dirs[fold].glob("*.npy"))

    def load(self, fold: int, rid: str) -> np.ndarray:
        return np.load(self.dirs[fold] / f"{rid}.npy").astype(np.float32)


def _score_counts(pred: int, gt: int, inter: int, n: int) -> Tuple[float, float, float]:
    if gt == 0:
        iou = 1.0 if pred == 0 else 0.0
        rec = 1.0
    else:
        union = pred + gt - inter
        iou = inter / union if union > 0 else 0.0
        rec = inter / gt
    return iou, rec, 0.7 * iou + 0.3 * rec


def _accumulate(cands: Dict[Tuple, np.ndarray], key: Tuple, iou: float, rec: float):
    arr = cands.setdefault(key, np.zeros(3, dtype=np.float64))
    arr[0] += iou
    arr[1] += rec
    arr[2] += 0.7 * iou + 0.3 * rec


def _eval_mask(provider: Provider, fold: int, ids: Sequence[str], meta,
               baseline_cfg: Optional[dict]) -> Dict[str, object]:
    rows = []
    for rid in ids:
        prob = provider.load(fold, rid)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        m = compute_image_metrics(prob > 0.40, gt)
        rec = {"rid": rid, "fold": fold, "gt_frac": float(gt.sum()) / (h * w),
               "base": m}
        if baseline_cfg is not None:
            base = apply_postproc(prob, mode=baseline_cfg.get("mode", "single"),
                                  threshold=baseline_cfg.get("threshold", 0.40),
                                  t_high=baseline_cfg.get("t_high", 0.0),
                                  t_low=baseline_cfg.get("t_low", 0.0),
                                  min_area=baseline_cfg.get("min_area", 0),
                                  fill_holes=bool(baseline_cfg.get("fill_holes", False)))
            rec["base_cfg"] = compute_image_metrics(base, gt)
        rows.append(rec)
    return rows


def _metrics_from_rows(rows: Sequence[dict], key: str) -> Dict[str, float]:
    ious = [r[key]["iou"] for r in rows]
    recs = [r[key]["recall"] for r in rows]
    scores = [r[key]["official_score"] for r in rows]
    return {"n": len(rows), "mean_iou": float(np.mean(ious)),
            "mean_recall": float(np.mean(recs)),
            "official_score": float(np.mean(scores))}


def search_fold(provider: Provider, fold: int, ids: Sequence[str], meta,
                baseline_cfg=None) -> Tuple[Dict[str, dict], List[dict]]:
    """Search each operator's hyperparameters on one fold (analytic where possible).

    Also returns per-image baseline metrics for this fold so the main script never
    has to re-read this fold's probability maps for the baseline.
    """
    sums: Dict[str, Dict[Tuple, np.ndarray]] = {
        "non_empty_fallback": {}, "hysteresis_cc": {}, "relative_satellite_prune": {}}
    base_rows: List[dict] = []
    for n_img, rid in enumerate(ids):
        prob = provider.load(fold, rid)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        gt_sum = int(gt.sum())
        base_m = compute_image_metrics(prob > 0.40, gt)
        rec = {"rid": rid, "fold": fold, "gt_frac": float(gt_sum) / (h * w), "base": base_m}
        if baseline_cfg is not None:
            base_pred = apply_postproc(prob, mode=baseline_cfg.get("mode", "single"),
                                       threshold=baseline_cfg.get("threshold", 0.40),
                                       t_high=baseline_cfg.get("t_high", 0.0),
                                       t_low=baseline_cfg.get("t_low", 0.0),
                                       min_area=baseline_cfg.get("min_area", 0),
                                       fill_holes=bool(baseline_cfg.get("fill_holes", False)))
            rec["base_cfg"] = compute_image_metrics(base_pred, gt)
        base_rows.append(rec)

        # --- A ---
        for t in A_T:
            base = prob > t
            if base.any():
                pred = int(base.sum())
                inter = int(np.logical_and(base, gt).sum())
                iou, rec, _ = _score_counts(pred, gt_sum, inter, h * w)
                for ratio in A_RATIO:
                    _accumulate(sums["non_empty_fallback"], (t, ratio), iou, rec)
            else:
                for ratio in A_RATIO:
                    pred_mask = apply_operator("non_empty_fallback", prob,
                                               {"t": t, "fallback_ratio": ratio})
                    m = compute_image_metrics(pred_mask, gt)
                    _accumulate(sums["non_empty_fallback"], (t, ratio), m["iou"], m["recall"])

        # --- B ---
        for low in B_LOW:
            comp = precompute_low_components(prob, low)
            n = int(comp["n"])
            if n <= 1:
                for high in B_HIGH:
                    if high <= low:
                        continue
                    for area in B_AREA:
                        pred_mask = apply_operator("hysteresis_cc", prob,
                                                   {"t_high": high, "t_low": low,
                                                    "min_area": area, "fallback_ratio": 0.5})
                        m = compute_image_metrics(pred_mask, gt)
                        _accumulate(sums["hysteresis_cc"], (high, low, area), m["iou"], m["recall"])
                continue
            areas = np.asarray(comp["areas"], dtype=np.float64)
            maxp = np.asarray(comp["max_prob"], dtype=np.float32)
            inter = (np.bincount(comp["labels"][gt], minlength=n)[1:].astype(np.float64)
                     if gt_sum > 0 else np.zeros(n - 1))
            for high in B_HIGH:
                if high <= low:
                    continue
                high_ok = maxp > float(high)
                for area in B_AREA:
                    keep = high_ok if area <= 0 else (high_ok & (areas >= area))
                    pa = float(areas[keep].sum())
                    it = float(inter[keep].sum())
                    iou, rec, _ = _score_counts(int(pa), gt_sum, int(it), h * w)
                    _accumulate(sums["hysteresis_cc"], (high, low, area), iou, rec)

        # --- C ---
        for t in C_T:
            base = (prob > t).astype(np.uint8)
            if not base.any():
                for sat_area in C_SAT_AREA:
                    for sat_peak in C_SAT_PEAK:
                        for rel in C_REL_PEAK:
                            pred_mask = apply_operator("relative_satellite_prune", prob,
                                                       {"t": t, "min_sat_area": sat_area,
                                                        "sat_peak_thresh": sat_peak,
                                                        "rel_peak_ratio": rel,
                                                        "fallback_ratio": 0.5})
                            m = compute_image_metrics(pred_mask, gt)
                            _accumulate(sums["relative_satellite_prune"],
                                        (t, sat_area, sat_peak, rel), m["iou"], m["recall"])
                continue
            n, labels, stats, _ = cv2.connectedComponentsWithStats(base, connectivity=8)
            if n <= 1:
                continue
            areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
            from scipy import ndimage as _ndi
            peaks = np.asarray(_ndi.maximum(prob, labels, index=np.arange(1, n)),
                               dtype=np.float64).reshape(-1)
            main_idx = int(np.argmax((areas ** 0.25) * peaks))
            main_peak = float(peaks[main_idx])
            inter = (np.bincount(labels[gt], minlength=n)[1:].astype(np.float64)
                     if gt_sum > 0 else np.zeros(n - 1))
            for sat_area in C_SAT_AREA:
                for sat_peak in C_SAT_PEAK:
                    for rel in C_REL_PEAK:
                        keep = np.ones(n - 1, dtype=bool)
                        for i in range(n - 1):
                            if i == main_idx:
                                continue
                            too_weak = peaks[i] < main_peak * float(rel)
                            too_small = (areas[i] < float(sat_area)) and (peaks[i] < float(sat_peak))
                            if too_weak or too_small:
                                keep[i] = False
                        pa = float(areas[keep].sum())
                        it = float(inter[keep].sum())
                        iou, rec, _ = _score_counts(int(pa), gt_sum, int(it), h * w)
                        _accumulate(sums["relative_satellite_prune"],
                                    (t, sat_area, sat_peak, rel), iou, rec)
        if (n_img + 1) % 200 == 0:
            print(f"  [search fold {fold}] {n_img + 1}/{len(ids)}", flush=True)

    best = {}
    for op, cand in sums.items():
        key, arr = max(cand.items(), key=lambda kv: kv[1][2])
        n = len(ids)
        best[op] = {"params": key, "fit_score": float(arr[2] / n),
                    "fit_iou": float(arr[0] / n), "fit_recall": float(arr[1] / n)}
    return best, base_rows


def eval_locked(provider: Provider, fold: int, ids: Sequence[str], meta,
                op: str, params: dict) -> List[dict]:
    rows = []
    for rid in ids:
        prob = provider.load(fold, rid)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        pred = apply_operator(op, prob, params)
        m = compute_image_metrics(pred, gt)
        rows.append({"rid": rid, "fold": fold, "gt_frac": float(gt.sum()) / (h * w), op: m})
    return rows


def eval_ops_locked(provider: Provider, fold: int, ids: Sequence[str], meta,
                    params_by_op: Dict[str, dict]) -> Dict[str, List[dict]]:
    """One pass over a fold evaluating all locked operators at once."""
    rows: Dict[str, List[dict]] = {op: [] for op in params_by_op}
    for rid in ids:
        prob = provider.load(fold, rid)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        gt_frac = float(gt.sum()) / (h * w)
        for op, params in params_by_op.items():
            pred = apply_operator(op, prob, params)
            m = compute_image_metrics(pred, gt)
            rows[op].append({"rid": rid, "fold": fold, "gt_frac": gt_frac, op: m})
    return rows


def bucket_gains(op_rows: Sequence[dict], base_rows: Sequence[dict], op: str) -> List[dict]:
    bucket = {}
    for name, lo, hi in BUCKETS:
        sel = [i for i, r in enumerate(op_rows) if lo <= r["gt_frac"] < hi]
        if not sel:
            bucket[name] = {"n": 0, "op_score": float("nan"), "base_score": float("nan"),
                            "gain": float("nan")}
            continue
        op_s = float(np.mean([op_rows[i][op]["official_score"] for i in sel]))
        base_s = float(np.mean([base_rows[i]["base"]["official_score"] for i in sel]))
        bucket[name] = {"n": len(sel), "op_score": op_s, "base_score": base_s,
                        "gain": op_s - base_s}
    return [{"bucket": k, **v} for k, v in bucket.items()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="2-fold nested no-empty post-processing evaluation")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--archs", default="convnext_base")
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--split_csv", default="splits/folds.csv")
    ap.add_argument("--baseline_cfg", default="outputs/best_postproc.json")
    ap.add_argument("--out_json", default="outputs/no_empty_postprocess_eval.json")
    ap.add_argument("--max_samples", type=int, default=0, help="debug only")
    args = ap.parse_args(argv)
    outputs = Path(args.outputs)
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    if len(folds) != 2:
        raise ValueError("nested protocol requires exactly two folds")
    split = pd.read_csv(args.split_csv, dtype={"ID": str})
    split["ID"] = split["ID"].astype(str)
    meta = meta_lookup(load_train_meta())
    baseline_cfg = None
    if Path(args.baseline_cfg).exists():
        baseline_cfg = json.loads(Path(args.baseline_cfg).read_text(encoding="utf-8"))
        print(f"[eval] baseline cfg loaded: {args.baseline_cfg}")

    results = {}
    for arch in archs:
        provider = Provider(outputs, arch, folds)
        fold_ids = {k: [rid for rid in provider.ids(k)] for k in folds}
        if args.max_samples > 0:
            fold_ids = {k: v[:args.max_samples] for k, v in fold_ids.items()}
        print(f"[eval] {arch}: folds {folds}, {sum(len(v) for v in fold_ids.values())} OOF images")

        search0, base0 = search_fold(provider, folds[0], fold_ids[folds[0]], meta,
                                     baseline_cfg=baseline_cfg)
        search1, base1 = search_fold(provider, folds[1], fold_ids[folds[1]], meta,
                                     baseline_cfg=baseline_cfg)

        def _params(op, key):
            if op == "non_empty_fallback":
                return {"t": float(key[0]), "fallback_ratio": float(key[1])}
            if op == "hysteresis_cc":
                return {"t_high": float(key[0]), "t_low": float(key[1]),
                        "min_area": int(key[2]), "fallback_ratio": 0.5}
            return {"t": float(key[0]), "min_sat_area": int(key[1]),
                    "sat_peak_thresh": float(key[2]), "rel_peak_ratio": float(key[3]),
                    "fallback_ratio": 0.5}

        ops = ("non_empty_fallback", "hysteresis_cc", "relative_satellite_prune")
        params_0 = {op: _params(op, search0[op]["params"]) for op in ops}  # fit0 -> eval1
        params_1 = {op: _params(op, search1[op]["params"]) for op in ops}  # fit1 -> eval0
        rows_eval_fold1 = eval_ops_locked(provider, folds[1], fold_ids[folds[1]], meta, params_0)
        rows_eval_fold0 = eval_ops_locked(provider, folds[0], fold_ids[folds[0]], meta, params_1)

        arch_res = {"arch": arch,
                    "search": {str(folds[0]): search0, str(folds[1]): search1},
                    "operators": {}}
        for op in ops:
            rows_1 = rows_eval_fold1[op]
            rows_0 = rows_eval_fold0[op]
            score_1 = _metrics_from_rows(rows_1, op)
            score_0 = _metrics_from_rows(rows_0, op)
            base_single_1 = _metrics_from_rows(base1, "base")
            base_single_0 = _metrics_from_rows(base0, "base")
            base_cfg_1 = _metrics_from_rows(base1, "base_cfg") if baseline_cfg else None
            base_cfg_0 = _metrics_from_rows(base0, "base_cfg") if baseline_cfg else None
            gains_1 = bucket_gains(rows_1, base1, op)
            gains_0 = bucket_gains(rows_0, base0, op)
            pooled = 0.5 * (score_1["official_score"] + score_0["official_score"])
            pooled_base = 0.5 * (base_single_1["official_score"] + base_single_0["official_score"])
            arch_res["operators"][op] = {
                "params_fit0->eval1": params_0[op],
                "params_fit1->eval0": params_1[op],
                "fit0_score": search0[op]["fit_score"],
                "fit1_score": search1[op]["fit_score"],
                "cross_0_to_1": score_1, "cross_1_to_0": score_0,
                "pooled_score": float(pooled),
                "pooled_gain_vs_single040": float(pooled - pooled_base),
                "baseline_single040": {"cross_0_to_1": base_single_1,
                                       "cross_1_to_0": base_single_0,
                                       "pooled": float(pooled_base)},
                "baseline_cfg": ({"cross_0_to_1": base_cfg_1,
                                  "cross_1_to_0": base_cfg_0,
                                  "pooled": float(0.5 * (base_cfg_1["official_score"] +
                                                         base_cfg_0["official_score"]))}
                                 if baseline_cfg else None),
                "bucket_gains_0_to_1": gains_1,
                "bucket_gains_1_to_0": gains_0,
            }
            print(f"[eval] {arch} {op}: pooled {pooled:.5f} "
                  f"(single0.40 {pooled_base:.5f}; baseline cfg "
                  f"{arch_res['operators'][op]['baseline_cfg']['pooled'] if baseline_cfg else 'n/a'})")
        results[arch] = arch_res

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
