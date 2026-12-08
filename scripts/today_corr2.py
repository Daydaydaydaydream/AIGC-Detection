"""Recompute the aligned-subset OOF pixel correlations (sample-count fix)."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from today_lib import MAX_WORKERS, OUTD, ROOT, log, set_below_normal
from today_expB import (CANDS, GX, NSAMP, PH, OLD, TX, _fixed_idx, _subset_items,
                        pearson)

PAIRS = [("cn", "g"), ("cn", "t"), ("sf", "g"), ("sf", "t"), ("cn", "sf"), ("g", "t")]
CN = {0: "outputs/convnext_base_fold0/oof", 1: "outputs/convnext_base_fold1/oof"}
SF = {0: "outputs/segformer_b4_fold0/oof", 1: "outputs/segformer_b4_fold1/oof"}


def work(items):
    acc = {f"{a}_{b}": np.zeros(6, np.float64) for a, b in PAIRS}
    for rid, kf, ko, cnpath, sfpath in items:
        g = np.load(GX[kf] / f"{rid}.npy").astype(np.float32)
        t = np.load(TX[kf] / f"{rid}.npy").astype(np.float32)
        cn = np.load(ROOT / cnpath / f"{rid}.npy").astype(np.float32)
        sf = np.load(ROOT / sfpath / f"{rid}.npy").astype(np.float32)
        idx = _fixed_idx(rid, g.size)
        vec = {k: v.reshape(-1)[idx].astype(np.float64)
               for k, v in (("g", g), ("t", t), ("cn", cn), ("sf", sf))}
        for a, b in PAIRS:
            x, y = vec[a], vec[b]
            acc[f"{a}_{b}"] += np.array([x.sum(), y.sum(), (x * x).sum(),
                                         (y * y).sum(), (x * y).sum(),
                                         float(x.size)], np.float64)
    return acc


def main():
    set_below_normal()
    ph, old, oldmap = _subset_items()
    need = {}
    for k in (0, 1):
        for rid in ph.ID[ph.fold == k]:
            ko = oldmap.get(rid)
            if ko in (0, 1):
                need[rid] = (k, ko)
    items = [(rid, kf, ko, CN[ko], SF[ko]) for rid, (kf, ko) in need.items()]
    items.sort()
    chunks = [c for c in (items[i::16] for i in range(16)) if c]
    acc = None
    with ProcessPoolExecutor(4, initializer=set_below_normal) as ex:
        for a in ex.map(work, chunks):
            acc = a if acc is None else {k: acc[k] + a[k] for k in acc}
    corr = {k: pearson(v) for k, v in acc.items()}
    (OUTD / "expB_oof_corr.json").write_text(json.dumps(corr, indent=2), encoding="utf-8")
    log("corr", json.dumps({k: round(v, 4) for k, v in corr.items()}))
    log("n samples", {k: int(v[5]) for k, v in acc.items()})


if __name__ == "__main__":
    main()
