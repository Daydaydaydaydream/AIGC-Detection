"""Compare native IML Fold0 OOF with Phase-2 and ExpB baselines (CPU)."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics_and_loss import rle_decode, compute_image_metrics
import dataset as D

FOLD = 0
OUT = ROOT / "outputs/phase4_iml_native1to1/fold0"
BUCKETS = [("tiny", 0.0, 0.02), ("small", 0.02, 0.10), ("medium", 0.10, 0.30), ("large", 0.30, 1.01)]


def bucket_of(a):
    for n, lo, hi in BUCKETS:
        if lo <= a < hi: return n
    return "large"


def load(prob_dir, ids):
    return {rid: np.load(prob_dir / f"{rid}.npy").astype(np.float32) for rid in ids}


def main():
    split = pd.read_csv(ROOT / "splits/folds.csv", dtype={"ID": str}); split["ID"] = split["ID"].str.zfill(6)
    ids = split.loc[split.fold == 0, "ID"].tolist()
    meta = D.meta_lookup(D.load_train_meta())
    gts = {rid: rle_decode(meta[rid][2], (meta[rid][0], meta[rid][1])).astype(bool) for rid in ids}
    worst = pd.read_csv(ROOT / "outputs/diagnosis_round1/worst_samples.csv", dtype={"sample_id": str})
    worst_ids = set(worst.sample_id.str.zfill(6).tolist()[:20])
    iml = load(OUT / "oof", ids)
    # IML best threshold from oof_metrics
    iml_meta = json.load(open(OUT / "oof_metrics.json"))
    t_iml = float(iml_meta["best_threshold"])
    phase2 = load(ROOT / "outputs/segformer_b4_fold0/oof", ids)
    expb = load(ROOT / "outputs/phase3_expB_fixed_lovasz/segformer_b4_fold0/oof", ids)
    conv = load(ROOT / "outputs/convnext_base_fold0/oof", ids)
    # fused baselines at .45, single at .40
    probs = {
        "iml_1to1": (iml, t_iml),
        "phase2_768": (phase2, 0.40),
        "expB_768": (expb, 0.40),
        "phase2_fused": ({r: 0.4 * conv[r] + 0.6 * phase2[r] for r in ids}, 0.45),
        "expB_fused": ({r: 0.4 * conv[r] + 0.6 * expb[r] for r in ids}, 0.45),
    }
    out = {}
    for name, (pmap, thr) in probs.items():
        rows = []
        for rid in ids:
            m = compute_image_metrics(pmap[rid] > thr, gts[rid])
            rows.append({"ID": rid, "frac": float(gts[rid].mean()), "bucket": bucket_of(float(gts[rid].mean())),
                         "score": m["official_score"], "iou": m["iou"], "recall": m["recall"]})
        df = pd.DataFrame(rows)
        tab = {}
        for b in ["tiny", "small", "medium", "large", "all"]:
            s = df if b == "all" else df[df.bucket == b]
            s = s if b != "worst20" else df[df.ID.isin(worst_ids)]
            if len(s) == 0: continue
            tab[b] = {"n": int(len(s)), "score": float(s.score.mean()),
                      "iou": float(s.iou.mean()), "recall": float(s.recall.mean())}
        s = df[df.ID.isin(worst_ids)]
        tab["worst20"] = {"n": int(len(s)), "score": float(s.score.mean()),
                          "iou": float(s.iou.mean()), "recall": float(s.recall.mean())}
        out[name] = {"threshold": float(thr), "buckets": tab}
    (OUT / "oof_bucket_compare.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
