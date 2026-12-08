"""Authoritative multi-family simplex grid for Experiment B (untruncated thresholds).

The first screening pass ranked fused maps with a cv2 histogram whose upper range end
was 1.0000001; a float32 fused map can exceed that by one ulp, and cv2 silently drops
out-of-range pixels.  That biased every heavily-heterogeneous map downward.  This pass
therefore evaluates a fixed, explicit simplex grid (weight step 0.05, 2-4 families)
exactly, on a threshold grid that starts at 0.05 so no optimum can be truncated.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from today_lib import (MAX_WORKERS, NB, OUTD, ROOT, counts_at, hist_exact, log,
                       metrics, now, set_below_normal)
from today_expB import GX, TX, _subset_items, analyze_B, build_maps

THR = np.round(np.arange(0.05, 0.7501, 0.005), 3)
IDX = np.rint(THR * NB).astype(int)
CN = {0: "outputs/convnext_base_fold0/oof", 1: "outputs/convnext_base_fold1/oof"}
SF = {0: "outputs/segformer_b4_fold0/oof", 1: "outputs/segformer_b4_fold1/oof"}

SPECS = [
    dict(kind="lin", w=0.00, tag="g_only"),
    dict(kind="lin", w=1.00, tag="t_only"),
    dict(kind="ext", who="cn", tag="cn_only"),
    dict(kind="ext", who="sf", tag="sf_only"),
    dict(kind="lin", w=0.35, tag="base_wt0.35"),
    dict(kind="lin", w=0.40, tag="base_wt0.40"),
    dict(kind="lin", w=0.45, tag="base_wt0.45"),
    dict(kind="mix", wt=0.40, w1=0.05, w2=0.00, tag="base+cn0.05"),
    dict(kind="mix", wt=0.40, w1=0.15, w2=0.00, tag="base+cn0.15"),
    dict(kind="mix", wt=0.40, w1=0.00, w2=0.05, tag="base+sf0.05"),
    dict(kind="mix", wt=0.40, w1=0.00, w2=0.15, tag="base+sf0.15"),
    dict(kind="mix", wt=0.40, w1=0.05, w2=0.05, tag="base+cn0.05+sf0.05"),
    dict(kind="mix", wt=0.40, w1=0.10, w2=0.10, tag="base+cn0.10+sf0.10"),
    dict(kind="mix", wt=0.40, w1=0.15, w2=0.05, tag="base+cn0.15+sf0.05"),
    dict(kind="mix", wt=0.40, w1=0.05, w2=0.15, tag="base+cn0.05+sf0.15"),
]
_META = None


def _init(meta):
    global _META
    _META = meta
    set_below_normal()


def work(items):
    from metrics_and_loss import rle_decode
    n, nm, nt = len(items), len(SPECS), len(THR)
    inter = np.zeros((n, nm, nt), np.int32)
    pred = np.zeros((n, nm, nt), np.int32)
    rows = []
    for i, (rid, kf, ko, cnpath, sfpath) in enumerate(items):
        g = np.load(GX[kf] / f"{rid}.npy").astype(np.float32)
        t = np.load(TX[kf] / f"{rid}.npy").astype(np.float32)
        cn = np.load(ROOT / cnpath / f"{rid}.npy").astype(np.float32)
        sf = np.load(ROOT / sfpath / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        for j, spec, p in build_maps(SPECS, g, t, cn, sf):
            hp, hn = hist_exact(p, gt)
            it, pr = counts_at(hp, hn, IDX)
            inter[i, j, :] = it.astype(np.int32)
            pred[i, j, :] = pr.astype(np.int32)
        rows.append((rid, kf, int(gt.sum()), float(gt.mean())))
    return inter, pred, rows


def main():
    t0 = time.time()
    set_below_normal()
    import dataset as D
    ph, old, oldmap = _subset_items()
    meta = D.meta_lookup(D.load_train_meta())
    need = {}
    for k in (0, 1):
        for rid in ph.ID[ph.fold == k]:
            ko = oldmap.get(rid)
            if ko in (0, 1):
                need[rid] = (k, ko)
    items = [(rid, kf, ko, CN[ko], SF[ko]) for rid, (kf, ko) in need.items()]
    items.sort()
    log(f"[B/grid] {len(items)} images x {len(SPECS)} maps x {len(THR)} thresholds")
    chunks = [c for c in (items[i::16] for i in range(16)) if c]
    ii, pp, rows = [], [], []
    with ProcessPoolExecutor(4, initializer=_init, initargs=(meta,)) as ex:
        for j, (a, b, r) in enumerate(ex.map(work, chunks)):
            ii.append(a)
            pp.append(b)
            rows += r
            log(f"  chunk {j+1}/{len(chunks)} {time.time()-t0:.0f}s")
    inter = np.concatenate(ii, 0)
    pred = np.concatenate(pp, 0)
    rid = np.asarray([r[0] for r in rows])
    fold = np.asarray([r[1] for r in rows], np.int32)
    fg = np.asarray([r[2] for r in rows], np.int64)
    frac = np.asarray([r[3] for r in rows], np.float64)
    np.savez_compressed(OUTD / "expB_grid.npz", inter=inter, pred=pred, rid=rid,
                        fold=fold, fg=fg, frac=frac, thr=THR)
    prev = OUTD / "expB_report.json"
    if prev.exists() and not (OUTD / "expB_report_screenstage.json").exists():
        shutil.copyfile(prev, OUTD / "expB_report_screenstage.json")
    analyze_B(inter, pred, fold, fg, frac, SPECS, t0)
    log("grid done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
