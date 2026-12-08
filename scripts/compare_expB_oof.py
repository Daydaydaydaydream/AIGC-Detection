"""CPU bucket comparison: fixed ExpB segformer Fold0 vs Phase-2 segformer Fold0."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics_and_loss import rle_decode, compute_image_metrics  # noqa: E402
from dataset import meta_lookup, load_train_meta  # noqa: E402

BUCKETS = [("tiny", 0.0, 0.01), ("small", 0.01, 0.05), ("medium", 0.05, 0.15), ("large", 0.15, 1.01)]


def bucket_of(frac):
    for name, lo, hi in BUCKETS:
        if lo <= frac < hi:
            return name
    return "large"


def main():
    baseline = ROOT / "outputs/segformer_b4_fold0/oof"
    expb = ROOT / "outputs/phase3_expB_fixed_lovasz/segformer_b4_fold0/oof"
    conv = ROOT / "outputs/convnext_base_fold0/oof"
    split = pd.read_csv(ROOT / "splits/folds.csv", dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6)
    ids = split.loc[split.fold == 0, "ID"].tolist()
    meta = meta_lookup(load_train_meta())
    rows = []
    for rid in ids:
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        pc = np.load(conv / f"{rid}.npy").astype(np.float32)
        pb = np.load(baseline / f"{rid}.npy").astype(np.float32)
        pe = np.load(expb / f"{rid}.npy").astype(np.float32)
        rec = {"ID": rid, "gt_frac": float(gt.mean()), "bucket": bucket_of(float(gt.mean()))}
        rec["base_single"] = compute_image_metrics(pb > 0.40, gt)
        rec["expB_single"] = compute_image_metrics(pe > 0.40, gt)
        rec["base_fused"] = compute_image_metrics((0.4 * pc + 0.6 * pb) > 0.45, gt)
        rec["expB_fused"] = compute_image_metrics((0.4 * pc + 0.6 * pe) > 0.45, gt)
        rows.append(rec)
    df = pd.DataFrame(rows)
    out = {"n": len(df), "fold": 0, "threshold_single": 0.40, "threshold_fused": 0.45, "buckets": {}}
    for name, lo, hi in BUCKETS + [("all", 0.0, 1.01)]:
        sel = df if name == "all" else df[df.bucket == name]
        if len(sel) == 0:
            continue
        def agg(prefix):
            return {"n": int(len(sel)),
                    "score": float(0.7 * sel[f"{prefix}_single"].apply(lambda x: x["iou"]).mean() +
                                   0.3 * sel[f"{prefix}_single"].apply(lambda x: x["recall"]).mean()),
                    "iou": float(sel[f"{prefix}_single"].apply(lambda x: x["iou"]).mean()),
                    "recall": float(sel[f"{prefix}_single"].apply(lambda x: x["recall"]).mean())}
        def agg_fused(prefix):
            return {"score": float(0.7 * sel[f"{prefix}_fused"].apply(lambda x: x["iou"]).mean() +
                                   0.3 * sel[f"{prefix}_fused"].apply(lambda x: x["recall"]).mean()),
                    "iou": float(sel[f"{prefix}_fused"].apply(lambda x: x["iou"]).mean()),
                    "recall": float(sel[f"{prefix}_fused"].apply(lambda x: x["recall"]).mean())}
        out["buckets"][name] = {"base": agg("base"), "expB": agg("expB"),
                                "base_fused": agg_fused("base"), "expB_fused": agg_fused("expB")}
        out["buckets"][name]["delta_single"] = out["buckets"][name]["expB"]["score"] - out["buckets"][name]["base"]["score"]
        out["buckets"][name]["delta_fused"] = out["buckets"][name]["expB_fused"]["score"] - out["buckets"][name]["base_fused"]["score"]
    out["overall_single_base"] = out["buckets"].get("all", {}).get("base", {}).get("score")
    out["overall_single_expB"] = out["buckets"].get("all", {}).get("expB", {}).get("score")
    out["overall_fused_base"] = out["buckets"].get("all", {}).get("base_fused", {}).get("score")
    out["overall_fused_expB"] = out["buckets"].get("all", {}).get("expB_fused", {}).get("score")
    path = ROOT / "outputs/phase3_expB_fixed_lovasz/oof_bucket_compare.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
