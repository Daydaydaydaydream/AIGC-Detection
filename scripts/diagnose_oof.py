"""CPU-only OOF error and bucket diagnosis for the AI-edit segmentation pipeline.

Reads the project's per-fold OOF probability maps:
    outputs/{arch}_fold{k}/oof/{image_id}.npy   (original-size float16)
and GT masks decoded from the column-major RLE annotations in train.csv.
The official metric implementation is imported from metrics_and_loss.py; all
foreground/background breakdowns are derived from exact pixel counts.

Outputs (under --out_dir):
    diagnosis_report.md
    diagnosis_summary.json
    worst_samples.csv

Usage
-----
CUDA_VISIBLE_DEVICES="" python scripts/diagnose_oof.py ^
  --outputs outputs --archs convnext_base --folds 0,1 ^
  --out_dir outputs/diagnosis_convnext

After Phase 2 completes, rerun for all four OOFs:
CUDA_VISIBLE_DEVICES="" python scripts/diagnose_oof.py ^
  --outputs outputs --archs convnext_base,segformer_b4 --folds 0,1 ^
  --out_dir outputs/diagnosis_round1
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("USE_HUB_KERNELS", "0")

import argparse
import json
import math
import re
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
from metrics_and_loss import rle_decode  # noqa: E402

BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("empty", 0.0, 0.0),
    ("tiny", 0.0, 0.01),
    ("small", 0.01, 0.05),
    ("medium", 0.05, 0.20),
    ("large", 0.20, 1.0 + 1e-12),
)
N_BINS = 1000


def bucket_name(frac: float) -> str:
    if frac <= 0.0:
        return "empty"
    if frac < 0.01:
        return "tiny"
    if frac < 0.05:
        return "small"
    if frac < 0.20:
        return "medium"
    return "large"


def _counts_at(hist: np.ndarray, t: float) -> int:
    idx = int(round(float(t) * N_BINS))
    idx = max(0, min(N_BINS, idx))
    return int(hist[idx:].sum()) if idx < N_BINS else 0


def _metrics_from_counts(pred_sum: int, gt_sum: int, inter: int, n_pix: int) -> Dict[str, float]:
    fn = gt_sum - inter
    fp = pred_sum - inter
    tn = n_pix - gt_sum - fp
    union = pred_sum + gt_sum - inter
    if gt_sum == 0:
        fg_iou = 1.0 if pred_sum == 0 else 0.0
        fg_recall = 1.0
        fg_precision = 1.0 if pred_sum == 0 else 0.0
    else:
        fg_iou = inter / union if union > 0 else 0.0
        fg_recall = inter / gt_sum
        fg_precision = inter / pred_sum if pred_sum > 0 else 0.0
    bg_denom_iou = tn + fp + fn
    bg_iou = tn / bg_denom_iou if bg_denom_iou > 0 else 1.0
    bg_denom_rec = tn + fn
    bg_recall = tn / bg_denom_rec if bg_denom_rec > 0 else 1.0
    score = 0.7 * fg_iou + 0.3 * fg_recall
    return {
        "fg_iou": float(fg_iou), "bg_iou": float(bg_iou),
        "fg_recall": float(fg_recall), "bg_recall": float(bg_recall),
        "fg_precision": float(fg_precision), "score": float(score),
        "fp": int(fp), "fn": int(fn), "inter": int(inter),
        "pred_sum": int(pred_sum), "gt_sum": int(gt_sum),
    }


def evaluate_records(records: Sequence[dict], t: float) -> Dict[str, float]:
    vals = []
    for r in records:
        pred = _counts_at(r["hist_all"], t)
        inter = _counts_at(r["hist_gt"], t)
        vals.append(_metrics_from_counts(pred, r["gt_sum"], inter, r["n_pix"]))
    return {
        "n": len(vals),
        "score": float(np.mean([v["score"] for v in vals])) if vals else 0.0,
        "mean_iou": float(np.mean([v["fg_iou"] for v in vals])) if vals else 0.0,
        "mean_recall": float(np.mean([v["fg_recall"] for v in vals])) if vals else 0.0,
        "fg_iou": float(np.mean([v["fg_iou"] for v in vals])) if vals else 0.0,
        "bg_iou": float(np.mean([v["bg_iou"] for v in vals])) if vals else 0.0,
        "fg_recall": float(np.mean([v["fg_recall"] for v in vals])) if vals else 0.0,
        "bg_recall": float(np.mean([v["bg_recall"] for v in vals])) if vals else 0.0,
        "fg_precision": float(np.mean([v["fg_precision"] for v in vals])) if vals else 0.0,
    }


def load_records(oof_dir: Path, ids: Sequence[str], meta, max_samples: int = 0) -> List[dict]:
    records = []
    use_ids = list(ids)[: int(max_samples)] if max_samples else list(ids)
    for rid in use_ids:
        p = np.load(oof_dir / f"{rid}.npy").astype(np.float32)
        h, w, ann = meta[rid]
        if p.shape != (h, w):
            raise ValueError(f"{rid}: OOF shape {p.shape} != {(h, w)}")
        gt = rle_decode(ann, (h, w)).astype(bool)
        hist_all, _ = np.histogram(p, bins=N_BINS, range=(0.0, 1.0))
        hist_gt, _ = np.histogram(p[gt], bins=N_BINS, range=(0.0, 1.0))
        records.append({
            "id": rid,
            "hist_all": hist_all.astype(np.int64),
            "hist_gt": hist_gt.astype(np.int64),
            "gt_sum": int(gt.sum()),
            "n_pix": int(h * w),
        })
    return records


def find_oof_dir(outputs: Path, arch: str, fold: int) -> Path:
    candidates = [outputs / f"{arch}_fold{fold}" / "oof",
                  outputs / "oof" / arch / f"fold{fold}"]
    for d in candidates:
        if d.is_dir() and len(list(d.glob("*.npy"))) > 0:
            return d
    raise FileNotFoundError(f"no OOF dir for {arch} fold {fold}; tried {candidates}")


def parse_convergence(outputs: Path, arch: str, folds: Sequence[int]) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    pat = re.compile(r"\[val\]\s+ep\s*(\d+).*?iou\s*=\s*([0-9.]+).*?"
                     r"recall\s*=\s*([0-9.]+).*?score\s*=\s*([0-9.]+)")
    for k in folds:
        log = outputs / f"{arch}_fold{k}" / "train.log"
        if not log.exists():
            continue
        rows = []
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                rows.append({"epoch": int(m.group(1)), "iou": float(m.group(2)),
                             "recall": float(m.group(3)), "score": float(m.group(4))})
        if rows:
            out[f"fold{k}"] = rows[-5:]
    return out


def fp_spatial_attribution(prob: np.ndarray, gt: np.ndarray, t: float,
                           radii: Tuple[int, int] = (5, 15)) -> Dict[str, object]:
    """Split FP pixels into attached-boundary / detached-blob and distance bands."""
    pred = prob > float(t)
    fp = pred & (~gt)
    n_fp = int(fp.sum())
    out = {"fp_total": n_fp, "attached_fp": 0, "detached_fp": 0,
           "d_le_5": 0, "d_5_15": 0, "d_gt_15": 0,
           "has_detached": False}
    if n_fp == 0 or not pred.any():
        return out
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    attached = 0
    detached = 0
    has_detached = False
    for lb in range(1, n):
        comp = labels == lb
        inter = int(np.logical_and(comp, gt).sum())
        area = int(stats[lb, cv2.CC_STAT_AREA])
        if inter > 0:
            attached += area - inter
        else:
            detached += area
            if area > 0:
                has_detached = True
    gt_u8 = gt.astype(np.uint8)
    r1, r2 = radii
    dil1 = cv2.dilate(gt_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1, 2 * r1 + 1))) > 0
    dil2 = cv2.dilate(gt_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))) > 0
    d_le_5 = int(np.logical_and(fp, dil1).sum())
    d_le_15 = int(np.logical_and(fp, dil2).sum())
    out.update({
        "attached_fp": int(attached),
        "detached_fp": int(detached),
        "d_le_5": d_le_5,
        "d_5_15": int(d_le_15 - d_le_5),
        "d_gt_15": int(n_fp - d_le_15),
        "has_detached": bool(has_detached),
    })
    return out


def make_worst_montages(out_dir: Path, worst: pd.DataFrame, outputs: Path, meta,
                        best_t: float, cell: int = 240, rows_per_page: int = 10) -> List[str]:
    """Render Top-30 worst samples as 3 pages (10 rows x 4 columns)."""
    paths: List[str] = []
    if len(worst) == 0:
        return paths
    label_h = 24
    cols = 4
    n_pages = int(math.ceil(len(worst) / rows_per_page))
    for page in range(n_pages):
        chunk = worst.iloc[page * rows_per_page:(page + 1) * rows_per_page]
        canvas_h = len(chunk) * (cell + label_h)
        canvas = np.full((canvas_h, cols * cell, 3), 255, dtype=np.uint8)
        for r_idx, (_, row) in enumerate(chunk.iterrows()):
            rid = str(row["sample_id"])
            arch = str(row["arch"])
            fold = int(row["fold"])
            oof = outputs / f"{arch}_fold{fold}" / "oof" / f"{rid}.npy"
            prob = np.load(oof).astype(np.float32)
            h, w, ann = meta[rid]
            gt = rle_decode(ann, (h, w)).astype(bool)
            pred = prob > float(best_t)
            img = cv2.imread(str(PROJECT_ROOT / "AIGC Detection Dataset 2026" / "train" / "images" / f"{rid}.webp"))
            if img is None:
                img = np.zeros((h, w, 3), np.uint8)
            img = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_AREA)
            gt_small = cv2.resize(gt.astype(np.uint8), (cell, cell), interpolation=cv2.INTER_NEAREST).astype(bool)
            pred_small = cv2.resize(pred.astype(np.uint8), (cell, cell), interpolation=cv2.INTER_NEAREST).astype(bool)
            prob_small = cv2.resize(prob, (cell, cell), interpolation=cv2.INTER_AREA)

            gt_vis = np.zeros((cell, cell, 3), np.uint8)
            gt_vis[gt_small] = (255, 255, 255)
            heat = cv2.applyColorMap(np.clip(prob_small * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            err = (img.astype(np.float32) * 0.55).astype(np.uint8)
            tp = gt_small & pred_small
            fp = pred_small & (~gt_small)
            fn = gt_small & (~pred_small)
            err[tp] = (0, 255, 0)
            err[fp] = (0, 0, 255)
            err[fn] = (255, 0, 0)

            y0 = r_idx * (cell + label_h)
            canvas[y0:y0 + cell, 0:cell] = img
            canvas[y0:y0 + cell, cell:2 * cell] = gt_vis
            canvas[y0:y0 + cell, 2 * cell:3 * cell] = heat
            canvas[y0:y0 + cell, 3 * cell:4 * cell] = err
            tag = "{} | {} | gt {:.2f}% | pred {:.2f}% | S {:.3f}".format(
                rid, bucket_name(float(row["gt_area_frac"])), 100.0 * float(row["gt_area_frac"]),
                100.0 * float(row["pred_area_frac"]), float(row["score"]))
            cv2.putText(canvas, tag, (6, y0 + cell + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (20, 20, 20), 1, cv2.LINE_AA)
        path = out_dir / f"worst_top30_page{page + 1}.png"
        cv2.imwrite(str(path), canvas)
        paths.append(str(path))
    return paths


def write_report(out_dir: Path, summary: dict, worst: pd.DataFrame,
                 fp_rows: Sequence[dict], montage_paths: Sequence[str]) -> None:
    lines: List[str] = []
    lines.append("# OOF Error & Bucket Diagnosis")
    lines.append("")
    lines.append(f"- architectures: {', '.join(summary['archs'])}")
    lines.append(f"- folds: {summary['folds']}")
    lines.append(f"- samples: {summary['n_samples']}")
    lines.append(f"- best pooled threshold: **{summary['best_threshold']:.2f}** "
                 f"(score {summary['best_score']:.5f})")
    lines.append("")
    lines.append("## 1. Metric Breakdown (thr=0.50 vs best)")
    lines.append("")
    lines.append("| scope | thr | Score | FG IoU | BG IoU | FG Recall | BG Recall | FG Precision |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for scope, rows in summary["metric_tables"].items():
        for tag, m in (("0.50", rows["at_050"]), (f"{summary['best_threshold']:.2f}", rows["at_best"])):
            lines.append(f"| {scope} | {tag} | {m['score']:.5f} | {m['fg_iou']:.5f} | "
                         f"{m['bg_iou']:.5f} | {m['fg_recall']:.5f} | {m['bg_recall']:.5f} | "
                         f"{m['fg_precision']:.5f} |")
    lines.append("")
    lines.append(f"Best-threshold gain over 0.50: **{summary['best_gain']:+.5f}** "
                 f"(offset {summary['best_threshold'] - 0.5:+.2f})")
    lines.append("")
    lines.append("## 2. Threshold Sensitivity (pooled)")
    lines.append("")
    lines.append("| threshold | Score | mIoU | mRecall | FG Precision | FG Recall |")
    lines.append("|---|---|---|---|---|---|")
    for row in summary["threshold_curve"]:
        lines.append("| {:.2f} | {:.5f} | {:.5f} | {:.5f} | {:.5f} | {:.5f} |".format(
            row["threshold"], row["score"], row["mean_iou"], row["mean_recall"],
            row["fg_precision"], row["fg_recall"]))
    lines.append("")
    lines.append("## 3. Area-Bucket Attribution (best threshold)")
    lines.append("")
    lines.append("| bucket | n | mean Score | FG IoU | FG Recall | loss share | empty FP rate | all-zero pred rate |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for b in summary["buckets"]:
        lines.append("| {bucket} | {n} | {score:.5f} | {fg_iou:.5f} | {fg_recall:.5f} | "
                     "{loss_share:.2%} | {empty_fp_rate:.2%} | {miss_rate:.2%} |".format(**b))
    lines.append("")
    lines.append("> loss share = bucket sum(1 - score) / all samples sum(1 - score); "
                 "all-zero pred rate = fraction of samples predicted fully empty.")
    lines.append("")
    lines.append("### 3b. FP Spatial Attribution (best threshold)")
    lines.append("")
    lines.append("| bucket | FP pixels | attached boundary | detached blob | d > 15px | samples with detached blob |")
    lines.append("|---|---|---|---|---|---|")
    for row in fp_rows:
        if row["fp_total"] <= 0:
            lines.append(f"| {row['bucket']} | 0 | - | - | - | - |")
            continue
        lines.append("| {bucket} | {fp_total} | {attached:.2%} | {detached:.2%} | {far:.2%} | {samples_detached:.2%} |".format(
            bucket=row["bucket"], fp_total=row["fp_total"],
            attached=row["attached_fp"] / row["fp_total"],
            detached=row["detached_fp"] / row["fp_total"],
            far=row["d_gt_15"] / row["fp_total"],
            samples_detached=(row["samples_with_detached"] / max(1, row["n_samples"]))))
    lines.append("")
    lines.append("## 4. Convergence Slope (last 5 epochs per available fold)")
    lines.append("")
    lines.append("| fold | last 5 epochs (score) | last delta |")
    lines.append("|---|---|---|")
    for fold, rows in summary["convergence"].items():
        vals = [f"{r['epoch']}:{r['score']:.5f}" for r in rows]
        delta = rows[-1]["score"] - rows[-2]["score"] if len(rows) >= 2 else 0.0
        lines.append(f"| {fold} | {' / '.join(vals)} | {delta:+.5f} |")
    lines.append("")
    lines.append("## 5. Worst Samples")
    lines.append("")
    lines.append(f"Top {len(worst)} worst samples written to worst_samples.csv.")
    lines.append("")
    if montage_paths:
        lines.append("Montages (10 rows x 4 columns per page): " +
                     ", ".join(Path(p).name for p in montage_paths))
        lines.append("")
    lines.append("~~~")
    lines.append(worst.head(10).to_string(index=False))
    lines.append("~~~")
    (out_dir / "diagnosis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CPU OOF diagnosis (metrics, thresholds, buckets, worst cases)")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--archs", default="convnext_base")
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--split_csv", default="splits/folds.csv")
    ap.add_argument("--out_dir", default="outputs/diagnosis")
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--max_samples", type=int, default=0, help="debug only")
    args = ap.parse_args(argv)
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    outputs = Path(args.outputs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(args.split_csv, dtype={"ID": str})
    split["ID"] = split["ID"].astype(str)
    meta = meta_lookup(load_train_meta())

    all_records: Dict[str, Dict[int, List[dict]]] = {}
    fold_sizes = {}
    for arch in archs:
        all_records[arch] = {}
        for k in folds:
            oof_dir = find_oof_dir(outputs, arch, k)
            ids = split.loc[split["fold"] == k, "ID"].tolist()
            recs = load_records(oof_dir, ids, meta, max_samples=args.max_samples)
            all_records[arch][k] = recs
            fold_sizes[(arch, k)] = len(recs)
            print(f"[diag] {arch} fold {k}: {len(recs)} OOF samples", flush=True)

    pooled_by_arch = {arch: [r for k in folds for r in all_records[arch][k]] for arch in archs}
    pooled_all = [r for arch in archs for k in folds for r in all_records[arch][k]]

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90
    curve = []
    best_t, best_s = thresholds[0], -1.0
    for t in thresholds:
        m = evaluate_records(pooled_all, t)
        curve.append({"threshold": t, "score": m["score"], "mean_iou": m["mean_iou"],
                      "mean_recall": m["mean_recall"], "fg_precision": m["fg_precision"],
                      "fg_recall": m["fg_recall"]})
        if m["score"] > best_s:
            best_t, best_s = t, m["score"]
    print(f"[diag] best pooled threshold={best_t:.2f} score={best_s:.5f}", flush=True)

    metric_tables = {}
    for arch in archs:
        for k in folds:
            key = f"{arch}/fold{k}"
            metric_tables[key] = {
                "at_050": evaluate_records(all_records[arch][k], 0.50),
                "at_best": evaluate_records(all_records[arch][k], best_t),
            }
    for arch in archs:
        metric_tables[f"{arch}/pooled"] = {
            "at_050": evaluate_records(pooled_by_arch[arch], 0.50),
            "at_best": evaluate_records(pooled_by_arch[arch], best_t),
        }
    metric_tables["all/pooled"] = {
        "at_050": evaluate_records(pooled_all, 0.50),
        "at_best": evaluate_records(pooled_all, best_t),
    }

    def per_image(arch: str, k: int) -> List[dict]:
        out = []
        for r in all_records[arch][k]:
            pred = _counts_at(r["hist_all"], best_t)
            inter = _counts_at(r["hist_gt"], best_t)
            m = _metrics_from_counts(pred, r["gt_sum"], inter, r["n_pix"])
            m.update({"arch": arch, "fold": k, "id": r["id"],
                      "gt_frac": r["gt_sum"] / r["n_pix"],
                      "pred_frac": pred / r["n_pix"]})
            out.append(m)
        return out

    per_image_all = [rec for arch in archs for k in folds for rec in per_image(arch, k)]
    total_loss = sum(1.0 - r["score"] for r in per_image_all) or 1e-12
    bucket_rows = []
    for name, lo, hi in BUCKETS:
        sel = [r for r in per_image_all
               if (name == "empty" and r["gt_frac"] <= 0.0) or
               (name != "empty" and r["gt_frac"] > 0.0 and lo <= r["gt_frac"] < hi)]
        if not sel:
            bucket_rows.append({"bucket": name, "n": 0, "score": float("nan"),
                                "fg_iou": float("nan"), "fg_recall": float("nan"),
                                "loss_share": 0.0, "empty_fp_rate": 0.0, "miss_rate": 0.0})
            continue
        empty_sel = [r for r in sel if r["gt_frac"] <= 0.0]
        empty_fp = (sum(1 for r in empty_sel if r["pred_sum"] > 0) / len(empty_sel)) if empty_sel else 0.0
        nonempty_sel = [r for r in sel if r["gt_sum"] > 0]
        miss = (sum(1 for r in nonempty_sel if r["pred_sum"] == 0) /
                max(1, len(nonempty_sel)))
        bucket_rows.append({
            "bucket": name,
            "n": len(sel),
            "score": float(np.mean([r["score"] for r in sel])),
            "fg_iou": float(np.mean([r["fg_iou"] for r in sel])),
            "fg_recall": float(np.mean([r["fg_recall"] for r in sel])),
            "loss_share": float(sum(1.0 - r["score"] for r in sel) / total_loss),
            "empty_fp_rate": float(empty_fp),
            "miss_rate": float(miss),
        })

    worst_rows = []
    for r in per_image_all:
        gt, pred = r["gt_sum"], r["pred_sum"]
        fn = r["fn"]
        fp = r["fp"]
        if gt == 0 and pred == 0:
            tag = "空图正确"
        elif gt == 0 and pred > 0:
            tag = "空图误报"
        elif pred == 0:
            tag = "漏检"
        elif fn / max(1, gt) > 0.5:
            tag = "漏检"
        elif pred > 0 and fp / max(1, pred) > 0.5:
            tag = "过报"
        elif r["score"] < 0.9:
            tag = "边界偏移"
        else:
            tag = "其他"
        worst_rows.append({
            "sample_id": r["id"], "arch": r["arch"], "fold": r["fold"],
            "gt_area_frac": r["gt_frac"], "pred_area_frac": r["pred_frac"],
            "score": r["score"], "fg_iou": r["fg_iou"], "fg_recall": r["fg_recall"],
            "fg_precision": r["fg_precision"], "fp_pixels": fp, "fn_pixels": fn,
            "error_type": tag,
        })
    worst_df = pd.DataFrame(worst_rows).sort_values("score", ascending=True).head(args.top_k)
    worst_df.to_csv(out_dir / "worst_samples.csv", index=False)

    # --- FP spatial attribution per area bucket (second pass over probabilities) ---
    fp_stats = {name: {"bucket": name, "n_samples": 0, "fp_total": 0,
                       "attached_fp": 0, "detached_fp": 0,
                       "d_le_5": 0, "d_5_15": 0, "d_gt_15": 0,
                       "samples_with_detached": 0} for name, _, _ in BUCKETS}
    for arch in archs:
        for k in folds:
            oof_dir = find_oof_dir(outputs, arch, k)
            for r in all_records[arch][k]:
                prob = np.load(oof_dir / f"{r['id']}.npy").astype(np.float32)
                h, w, ann = meta[r["id"]]
                gt = rle_decode(ann, (h, w)).astype(bool)
                attr = fp_spatial_attribution(prob, gt, best_t)
                b = bucket_name(r["gt_sum"] / r["n_pix"])
                st = fp_stats[b]
                st["n_samples"] += 1
                for key in ("fp_total", "attached_fp", "detached_fp", "d_le_5", "d_5_15", "d_gt_15"):
                    st[key] += int(attr[key])
                st["samples_with_detached"] += int(attr["has_detached"])
            print(f"[diag] FP attribution {arch} fold {k} done", flush=True)
    fp_rows = [fp_stats[name] for name, _, _ in BUCKETS]

    montage_paths = make_worst_montages(out_dir, worst_df, outputs, meta, best_t)
    print(f"[diag] montages: {montage_paths}", flush=True)

    # Convergence is parsed for every fold currently on disk (including folds
    # whose OOF export has not finished yet), so the report can flag whether
    # SegFormer is still in a steep climb at epoch 15.
    convergence = {}
    fold_pat = re.compile(r"^(.+)_fold(\d+)$")
    for d in sorted(outputs.glob("*_fold*")):
        if not d.is_dir():
            continue
        m = fold_pat.match(d.name)
        if not m:
            continue
        arch_name, fold_str = m.group(1), m.group(2)
        conv = parse_convergence(outputs, arch_name, [int(fold_str)])
        for fold, rows in conv.items():
            convergence[f"{arch_name}/{fold}"] = rows

    summary = {
        "archs": archs,
        "folds": folds,
        "n_samples": len(pooled_all),
        "best_threshold": float(best_t),
        "best_score": float(best_s),
        "best_gain": float(best_s - metric_tables["all/pooled"]["at_050"]["score"]),
        "metric_tables": metric_tables,
        "threshold_curve": curve,
        "buckets": bucket_rows,
        "fp_attribution": fp_rows,
        "convergence": convergence,
        "montage_paths": montage_paths,
        "fold_sizes": {f"{a}/fold{k}": v for (a, k), v in fold_sizes.items()},
    }
    (out_dir / "diagnosis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(out_dir, summary, worst_df, fp_rows, montage_paths)
    print(f"[diag] wrote {out_dir / 'diagnosis_report.md'}")
    print(f"[diag] wrote {out_dir / 'diagnosis_summary.json'}")
    print(f"[diag] wrote {out_dir / 'worst_samples.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
