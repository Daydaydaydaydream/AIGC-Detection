"""Fair-threshold check for the heavy heterogeneous weights.

The screening grid for Experiment B starts at thr=0.30.  Fused maps that put 30-35 %
weight on the much lower-scaled heterogeneous models have their optimum below that,
so their screening score is truncated.  This pass re-evaluates the heavy simplex
corners on a grid that starts at 0.05, so the "no heterogeneous weight wins" result
is not an artefact of the search range.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from today_lib import (ANCHOR, MAX_WORKERS, NB, OUTD, ROOT, bucket_table,
                       counts_at, hist_exact, log, metrics, now, set_below_normal)
from today_expB import GX, TX, _subset_items, build_maps, nested

THR = np.round(np.arange(0.05, 0.7501, 0.005), 3)
IDX = np.rint(THR * NB).astype(int)
CN = {0: "outputs/convnext_base_fold0/oof", 1: "outputs/convnext_base_fold1/oof"}
SF = {0: "outputs/segformer_b4_fold0/oof", 1: "outputs/segformer_b4_fold1/oof"}

SPECS = [
    dict(kind="mix", wt=0.40, w1=0.15, w2=0.20, tag="base+cn0.15+sf0.20"),
    dict(kind="mix", wt=0.40, w1=0.25, w2=0.10, tag="base+cn0.25+sf0.10"),
    dict(kind="mix", wt=0.40, w1=0.20, w2=0.20, tag="base+cn0.20+sf0.20"),
    dict(kind="mix", wt=0.40, w1=0.30, w2=0.00, tag="base+cn0.30"),
    dict(kind="mix", wt=0.40, w1=0.00, w2=0.30, tag="base+sf0.30"),
    dict(kind="lin", w=0.40, tag="base_wt0.40"),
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
    chunks = [c for c in (items[i::16] for i in range(16)) if c]
    ii, pp, rows = [], [], []
    with ProcessPoolExecutor(4, initializer=_init, initargs=(meta,)) as ex:
        for a, b, r in ex.map(work, chunks):
            ii.append(a)
            pp.append(b)
            rows += r
    inter = np.concatenate(ii, 0)
    pred = np.concatenate(pp, 0)
    fold = np.asarray([r[1] for r in rows], np.int32)
    fg = np.asarray([r[2] for r in rows], np.int64)
    frac = np.asarray([r[3] for r in rows], np.float64)
    sc, dc, io, rc = metrics(inter, pred, fg[:, None, None])
    res = {}
    for j, spec in enumerate(SPECS):
        m = sc[:, j, :].mean(0)
        k = int(np.argmax(m))
        res[spec["tag"]] = {
            "best_thr": float(THR[k]), "official_score": float(m[k]),
            "per_fold": {int(f): float(sc[fold == f, j, k].mean()) for f in (0, 1)},
            "nested": nested(sc[:, j, :], fold),
            "buckets": bucket_table(sc[:, j, k], dc[:, j, k], io[:, j, k],
                                    rc[:, j, k], pred[:, j, k], fg, frac),
        }
        log(f"  {spec['tag']}: thr={THR[k]:.3f} score={m[k]:.5f} "
            f"nested={res[spec['tag']]['nested']['nested_oof_mean']:.5f}")
    out = {"n_images": int(len(fg)), "threshold_range": [float(THR[0]), float(THR[-1])],
           "results": res, "generated": now(),
           "note": "re-evaluated on a threshold grid starting at 0.05 to remove the "
                   "0.30 lower-bound truncation of the screening pass"}
    (OUTD / "expB_heavy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
