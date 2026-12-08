"""Build a leak-free 5-fold split from pHash/dHash near-duplicate clusters.

Default output: splits/folds_phash5.csv (original splits/folds.csv untouched).
CPU only. Images are clustered at Hamming<=10 or 16x16 cosine>=0.98; whole
clusters are assigned to folds greedily, so no near-duplicate crosses a fold.
"""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_cv_lb_gap import hamming  # noqa: E402


class UF:
    def __init__(self, n):
        self.p = list(range(n)); self.sz = [1] * n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.sz[ra] < self.sz[rb]: ra, rb = rb, ra
        self.p[rb] = ra; self.sz[ra] += self.sz[rb]


def main():
    stats = pd.read_csv(ROOT / "outputs/audit_cv_lb_gap/image_stats.csv", dtype={"ID": str})
    stats["ID"] = stats["ID"].str.zfill(6)
    split = pd.read_csv(ROOT / "splits/folds.csv", dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6)
    stats = stats[stats.ID.isin(set(split.ID))].reset_index(drop=True)
    n = len(stats); ids = stats.ID.tolist()
    ph = stats.phash.to_numpy(dtype=np.uint64); dh = stats.dhash.to_numpy(dtype=np.uint64)
    emb = np.array([np.fromstring(str(x).strip("[]"), sep=",") for x in stats.embed], dtype=np.float32)
    dist = np.minimum(hamming(ph, ph), hamming(dh, dh))
    cos = emb @ emb.T
    uf = UF(n)
    ii, jj = np.nonzero((dist <= 10) | (cos >= 0.98))
    for a, b in zip(ii.tolist(), jj.tolist()):
        if a < b: uf.union(a, b)
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    # greedy balance by cluster size
    clusters = sorted(groups.values(), key=lambda g: (-len(g), ids[g[0]]))
    fold_sizes = [0] * 5; assignment = {}
    for g in clusters:
        f = int(np.argmin(fold_sizes))
        for i in g: assignment[ids[i]] = f
        fold_sizes[f] += len(g)
    out = split[["ID", "area_frac"]].copy()
    out["fold"] = out.ID.map(assignment).astype(int)
    out.to_csv(ROOT / "splits/folds_phash5.csv", index=False)
    # leakage check
    fold_ids = {k: out.loc[out.fold == k, "ID"].tolist() for k in range(5)}
    idx = {rid: i for i, rid in enumerate(ids)}
    cross = 0
    for a in range(5):
        for b in range(a + 1, 5):
            ia = [idx[r] for r in fold_ids[a]]; ib = [idx[r] for r in fold_ids[b]]
            cross += int((dist[np.ix_(ia, ib)] <= 10).sum()) + int((cos[np.ix_(ia, ib)] >= 0.98).sum())
    report = {"n": n, "n_clusters": len(clusters), "fold_sizes": fold_sizes,
              "cross_fold_near_duplicate_pairs": cross,
              "output": "splits/folds_phash5.csv",
              "criterion": "Hamming<=10 or cosine>=0.98 on pHash/dHash/16x16 embedding"}
    (ROOT / "outputs/audit_cv_lb_gap/phash5_folds_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
