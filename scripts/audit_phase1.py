"""Phase 1 diagnostics: convergence curve + train/test area distribution audit.

Reads only files (no GPU, no torch): safe to run while a training process is
using the GPU.

Usage
-----
python scripts/audit_phase1.py ^
  --run_dir outputs/convnext_base_fold0 ^
  --fold 0 ^
  --sub_csv outputs/sub_convnext_f0.csv

The script understands the repository's per-fold layout:
    outputs/{arch}_fold{k}/metrics.json   (history list, written at the end)
    outputs/{arch}_fold{k}/train.log     (streamed every epoch, usable mid-run)
    splits/folds.csv                     (ID, fold, area_frac, height, width, group_id)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def normalize_id(value) -> str:
    s = str(value).strip()
    return s.zfill(6) if s.isdigit() else s


def rle_pixel_count(rle_val) -> int:
    if rle_val is None or (isinstance(rle_val, float) and np.isnan(rle_val)):
        return 0
    s = str(rle_val).strip()
    if not s:
        return 0
    parts = s.split()
    if len(parts) % 2 != 0:
        raise ValueError(f"invalid RLE: odd token count ({len(parts)})")
    return int(sum(int(x) for x in parts[1::2]))


def _pick(row: dict, *keys, default=float("nan")):
    for key in keys:
        if key in row and row[key] is not None:
            try:
                return float(row[key])
            except (TypeError, ValueError):
                continue
    return default


def load_epoch_history(run_dir: Path):
    """Return a list of {epoch, iou, recall, score}; metrics.json first, log fallback."""
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - corrupt file
            print(f"[WARN] cannot parse {metrics_path}: {exc}")
            data = None
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = None
            for key in ("history", "epochs", "val_history"):
                if isinstance(data.get(key), list):
                    rows = data[key]
                    break
            rows = rows or []
        else:
            rows = []
        out = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            out.append({
                "epoch": int(row.get("epoch", i + 1)),
                "iou": _pick(row, "iou", "val_iou", "mean_iou_040"),
                "recall": _pick(row, "recall", "val_recall", "mean_recall_040"),
                "score": _pick(row, "score", "val_score", "official_score_040"),
            })
        if out:
            # train.py history is 0-indexed; present it 1-indexed like train.log.
            if min(r["epoch"] for r in out) == 0:
                for r in out:
                    r["epoch"] += 1
            return out

    log_path = run_dir / "train.log"
    rows = []
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        # Repository format:
        #   [val] ep3 loss=... | oof@0.40 iou=0.33387 recall=0.52872 score=0.39232 | 1373.1s
        pat_repo = re.compile(
            r"\[val\]\s+ep\s*(\d+).*?iou\s*=\s*([0-9.]+).*?"
            r"recall\s*=\s*([0-9.]+).*?score\s*=\s*([0-9.]+)",
            re.IGNORECASE,
        )
        # Generic fallback:
        #   Epoch 3 | IoU=0.33 ... Recall=0.52 ... Score=0.39
        pat_generic = re.compile(
            r"[Ee]poch\s*(\d+).*?IoU\s*[:=]?\s*([0-9.]+).*?"
            r"Recall\s*[:=]?\s*([0-9.]+).*?score\s*[:=]?\s*([0-9.]+)",
            re.IGNORECASE,
        )
        for line in text.splitlines():
            m = pat_repo.search(line) or pat_generic.search(line)
            if m:
                rows.append({
                    "epoch": int(m.group(1)),
                    "iou": float(m.group(2)),
                    "recall": float(m.group(3)),
                    "score": float(m.group(4)),
                })
    return rows


def get_test_hw(test_csv: Path, test_img_dir: Path, ids: pd.Series):
    hw_map = {}
    if test_csv.exists():
        tdf = pd.read_csv(test_csv, dtype={"ID": str})
        if {"ID", "height", "width"}.issubset(tdf.columns):
            for _, r in tdf.iterrows():
                hw_map[normalize_id(r["ID"])] = (int(r["height"]), int(r["width"]))
    missing = [i for i in ids.astype(str) if normalize_id(i) not in hw_map]
    if missing:
        for img_id in missing:
            for ext in (".webp", ".png", ".jpg", ".jpeg"):
                p = test_img_dir / f"{img_id}{ext}"
                if p.exists():
                    with Image.open(p) as im:
                        w, h = im.size
                    hw_map[img_id] = (h, w)
                    break
    return hw_map


def summarize_dist(arr: np.ndarray, name: str):
    arr = np.asarray(arr, dtype=np.float64)
    non_empty = float((arr > 0).mean()) if arr.size else 0.0
    pos = arr[arr > 0]
    if len(pos):
        p10, p50, p90, p99 = np.percentile(pos, [10, 50, 90, 99])
    else:
        p10 = p50 = p90 = p99 = 0.0
    print(
        f"{name:<18} | n={len(arr):4d} | non_empty={non_empty:7.2%} | "
        f"mean={arr.mean():.4f} | pos_p10={p10:.4f} | pos_p50={p50:.4f} | "
        f"pos_p90={p90:.4f} | pos_p99={p99:.4f}"
    )
    return {"n": int(len(arr)), "non_empty": non_empty, "mean": float(arr.mean()),
            "p10": float(p10), "p50": float(p50), "p90": float(p90), "p99": float(p99)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Phase 1 convergence + area-shift audit (CPU only)")
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--split_csv", type=Path, default=Path("splits/folds.csv"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--sub_csv", type=Path, required=True)
    ap.add_argument("--test_csv", type=Path,
                    default=Path("AIGC Detection Dataset 2026/test.csv"))
    ap.add_argument("--test_img_dir", type=Path,
                    default=Path("AIGC Detection Dataset 2026/test/images"))
    ap.add_argument("--out_json", type=Path, default=None,
                    help="optional path to dump the audit summary as JSON")
    args = ap.parse_args()

    report = {"run_dir": str(args.run_dir), "fold": args.fold, "sub_csv": str(args.sub_csv)}

    print("=== 1. Convergence Summary ===")
    hist = load_epoch_history(args.run_dir)
    if not hist:
        print("[WARN] No epoch metrics parsed from metrics.json or train.log")
    else:
        for r in hist:
            print(f"Epoch {int(r['epoch']):>2} | IoU={r['iou']:.5f} | "
                  f"Recall={r['recall']:.5f} | Score={r['score']:.5f}")
        scores = [float(r["score"]) for r in hist]
        best_idx = int(np.argmax(scores))
        print(f"Best Epoch: {hist[best_idx]['epoch']} | Best Score: {scores[best_idx]:.5f}")
        if len(hist) >= 3:
            tail_gain = scores[-1] - scores[-3]
            print(f"Last-3-Epoch Delta: {tail_gain:+.5f}")
            if tail_gain > 0.005:
                print("[SIGNAL] Still climbing in last 3 epochs; consider 18-20 epochs in Phase 3.")
        last = hist[-1]
        if int(last["epoch"]) >= 5 and last["recall"] > 0.85 and last["iou"] < 0.25:
            print("[ALERT] Persistent over-segmentation detected (Recall > 0.85, IoU < 0.25).")
        report["history"] = hist
        report["best_epoch"] = int(hist[best_idx]["epoch"])
        report["best_score"] = float(scores[best_idx])

    print()
    print("=== 2. Area Distribution Alignment (Train vs Test Submission) ===")
    if not args.sub_csv.exists():
        print(f"[WARN] submission not found: {args.sub_csv}; skipping distribution section")
        report["area_distribution"] = None
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    splits = pd.read_csv(args.split_csv, dtype={"ID": str})
    splits["ID"] = splits["ID"].map(normalize_id)
    sub = pd.read_csv(args.sub_csv, dtype={"ID": str}, keep_default_na=False)
    if "ID" not in sub.columns:
        raise ValueError(f"submission has no ID column: {list(sub.columns)}")
    rle_cols = [c for c in sub.columns if c.lower() != "id"]
    if not rle_cols:
        raise ValueError(f"submission has no prediction column: {list(sub.columns)}")
    rle_col = rle_cols[0]
    hw_map = get_test_hw(args.test_csv, args.test_img_dir, sub["ID"])

    test_fracs = []
    missing_hw = 0
    for _, row in sub.iterrows():
        img_id = normalize_id(row["ID"])
        if img_id not in hw_map:
            missing_hw += 1
            test_fracs.append(0.0)
            continue
        h, w = hw_map[img_id]
        test_fracs.append(rle_pixel_count(row[rle_col]) / float(h * w))
    test_arr = np.asarray(test_fracs, dtype=np.float64)

    train_all = splits["area_frac"].to_numpy(dtype=np.float64)
    train_fold = splits.loc[splits["fold"] == args.fold, "area_frac"].to_numpy(dtype=np.float64)

    report["area_distribution"] = {
        "train_all": summarize_dist(train_all, "Train (All)"),
        "train_fold": summarize_dist(train_fold, f"Train (Fold {args.fold})"),
        "test_pred": summarize_dist(test_arr, "Test (Pred)"),
    }
    if missing_hw:
        print(f"[WARN] Missing H/W for {missing_hw} test images.")
    ratio = float(test_arr.mean() / max(train_all.mean(), 1e-8))
    print(f"Mean Area Ratio (Test / Train): {ratio:.3f}")
    report["area_distribution"]["mean_area_ratio"] = ratio
    if ratio > 1.35 or ratio < 0.65:
        print("[ALERT] Significant area distribution shift; verify OOF threshold and mask polarity.")
        report["area_distribution"]["alert"] = True
    else:
        report["area_distribution"]["alert"] = False

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[audit] wrote {args.out_json}")


if __name__ == "__main__":
    main()
