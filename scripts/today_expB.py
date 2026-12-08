"""Experiment B - heterogeneous cache inventory, alignment audit and joint weight search.

Read-only over every existing cache.  Nothing is trained or inferred.

Critical finding encoded here: every heterogeneous OOF cache in this workspace was
produced with splits/folds.csv (dataset.py default), NOT with splits/folds_phash5.csv
used by Global1024 / TruFor v2.  The audit therefore measures the exact overlap and
builds an "aligned subset" of phash Fold 0/1 images for which a genuine held-out
prediction exists in the old-fold caches.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from today_lib import (
    ANCHOR, ANCHOR_F0, ANCHOR_F1, BASE_T, BASE_W, BUCKETS, MAX_WORKERS, NB, NSCREEN,
    OUTD, ROOT, bucket_table, counts_at, counts_at_screen, hist_exact, hist_screen,
    log, make_map, metrics, now, set_below_normal,
)

PH = ROOT / "splits/folds_phash5.csv"
OLD = ROOT / "splits/folds.csv"
GX = {k: ROOT / f"outputs/phase5_v2/global1024_seg/fold{k}/oof" for k in range(5)}
TX = {k: ROOT / f"outputs/phase5_v2/trufor_v2_1to1/fold{k}/oof" for k in range(2)}
GC = {k: ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}" for k in range(5)}
TC = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(2)}

THR = np.round(np.arange(0.30, 0.7501, 0.005), 3)
IDX = np.rint(THR * NB).astype(int)
IDX_S = np.minimum(np.rint(THR * NSCREEN).astype(int), NSCREEN)
NSAMP = 4096

CANDS = [
    dict(key="convnext_base", family="ConvNeXt-Base",
         oof={0: ROOT / "outputs/convnext_base_fold0/oof",
              1: ROOT / "outputs/convnext_base_fold1/oof"},
         test=ROOT / "outputs/test_prob_cache/convnext_mean", folds=[0, 1],
         note="outputs/convnext_base_fold{0,1}"),
    dict(key="segformer_b4", family="SegFormer-B4",
         oof={0: ROOT / "outputs/segformer_b4_fold0/oof",
              1: ROOT / "outputs/segformer_b4_fold1/oof"},
         test=ROOT / "outputs/test_prob_cache/segformer_mean", folds=[0, 1],
         note="outputs/segformer_b4_fold{0,1}"),
    dict(key="segformer_b4_lovasz", family="SegFormer-B4 (lovasz, phase3 expB fixed)",
         oof={0: ROOT / "outputs/phase3_expB_fixed_lovasz/segformer_b4_fold0/oof"},
         test=None, folds=[0],
         note="outputs/phase3_expB_fixed_lovasz/segformer_b4_fold0"),
    dict(key="iml_native1to1", family="IML-Native 1:1 (phase4)",
         oof={0: ROOT / "outputs/phase4_iml_native1to1/fold0/oof"},
         test=ROOT / "outputs/test_prob_cache/iml_native1to1_f0", folds=[0],
         note="outputs/phase4_iml_native1to1/fold0"),
]

_META = None
_MAPS = None


def _init(meta, maps):
    global _META, _MAPS
    _META, _MAPS = meta, maps
    set_below_normal()


def linear_map_specs():
    """Constrained simplex grid, weight step 0.05, 2-4 model families."""
    specs = []
    specs.append(dict(kind="lin", w=0.00, tag="g_only"))
    specs.append(dict(kind="lin", w=1.00, tag="t_only"))
    for wt in (0.35, 0.40, 0.45):
        specs.append(dict(kind="lin", w=wt, tag=f"base_wt{wt:.2f}"))
    specs.append(dict(kind="ext", who="cn", tag="cn_only"))
    specs.append(dict(kind="ext", who="sf", tag="sf_only"))
    for w1 in np.round(np.arange(0.05, 0.4501, 0.05), 2):
        specs.append(dict(kind="mix", wt=BASE_W, w1=float(w1), w2=0.0,
                          tag=f"base+cn{w1:.2f}"))
    for w2 in np.round(np.arange(0.05, 0.4501, 0.05), 2):
        specs.append(dict(kind="mix", wt=BASE_W, w1=0.0, w2=float(w2),
                          tag=f"base+sf{w2:.2f}"))
    for w1 in np.round(np.arange(0.05, 0.4001, 0.05), 2):
        for w2 in np.round(np.arange(0.05, 0.4001 - w1 + 1e-9, 0.05), 2):
            specs.append(dict(kind="mix", wt=BASE_W, w1=float(w1), w2=float(w2),
                              tag=f"base+cn{w1:.2f}+sf{w2:.2f}"))
    return specs


def nonlinear_map_specs(best_family, best_params):
    """Plug the strongest heterogeneous model into the winning non-linear form."""
    specs = []
    if best_family == "logit":
        w = float(best_params.get("w", 0.35))
        for c in (0.15, 0.25, 0.35):
            specs.append(dict(kind="nlogit", wt=w, w1=c, w2=0.0,
                              tag=f"logit_w{w:.2f}+cn{c:.2f}"))
        for c in (0.15, 0.25):
            specs.append(dict(kind="nlogit", wt=w, w1=0.0, w2=c,
                              tag=f"logit_w{w:.2f}+sf{c:.2f}"))
    elif best_family == "soft_gate":
        w = float(best_params.get("w", 0.40))
        g0 = float(best_params.get("g0", 0.0))
        g1 = float(best_params.get("g1", 0.05))
        for c in (0.15, 0.25, 0.35):
            specs.append(dict(kind="nsoft", wt=w, g0=g0, g1=g1, w1=c, w2=0.0,
                              tag=f"soft_w{w:.2f}_cn{c:.2f}"))
        for c in (0.15, 0.25):
            specs.append(dict(kind="nsoft", wt=w, g0=g0, g1=g1, w1=0.0, w2=c,
                              tag=f"soft_w{w:.2f}_sf{c:.2f}"))
    return specs


def build_maps(specs, g, t, cn, sf):
    """Yield (i, spec, map) for lin/ext/mix/nlogit/nsoft."""
    lg = lt = lcn = lsf = None
    if any(s["kind"] in ("nlogit",) for s in specs):
        def lg9(x):
            xc = np.clip(x, 1e-4, np.float32(1.0) - 1e-4)
            return np.log(xc / (np.float32(1.0) - xc)).astype(np.float32)
        lg, lt, lcn, lsf = lg9(g), lg9(t), lg9(cn), lg9(sf)
    gate = None
    for i, s in enumerate(specs):
        k = s["kind"]
        if k == "lin":
            out = make_map("lin", dict(w=s["w"]), g, t)
        elif k == "ext":
            out = cn if s["who"] == "cn" else sf
        elif k == "mix":
            wt, w1, w2 = np.float32(s["wt"]), np.float32(s["w1"]), np.float32(s["w2"])
            wb = np.float32(1.0) - w1 - w2
            base = wt * t + (np.float32(1.0) - wt) * g
            out = wb * base
            if s["w1"] > 0:
                out = out + w1 * cn
            if s["w2"] > 0:
                out = out + w2 * sf
            out = out.astype(np.float32)
        elif k == "nlogit":
            wt, w1, w2 = np.float32(s["wt"]), np.float32(s["w1"]), np.float32(s["w2"])
            wb = np.float32(1.0) - w1 - w2
            x = wb * (wt * lt + (np.float32(1.0) - wt) * lg)
            if s["w1"] > 0:
                x = x + w1 * lcn
            if s["w2"] > 0:
                x = x + w2 * lsf
            out = (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)
            del x
        elif k == "nsoft":
            wt, w1, w2 = np.float32(s["wt"]), np.float32(s["w1"]), np.float32(s["w2"])
            if gate is None:
                gate = np.clip((g - np.float32(s["g0"])) /
                               np.float32(s["g1"] - s["g0"]), 0.0, 1.0)
            het = None
            if s["w1"] > 0:
                het = cn
            if s["w2"] > 0:
                het = sf if het is None else (het + sf) * np.float32(0.5)
            wb = np.float32(1.0) - w1 - w2
            out = wb * ((np.float32(1.0) - wt) * g) + \
                (wb * wt) * t * gate + (w1 + w2) * het * gate
            out = out.astype(np.float32)
        else:
            raise ValueError(k)
        yield i, s, out
        del out


def inv_work(args):
    """Per-candidate shape/ID audit (mmap only, no pixel reads)."""
    key, fold, dirpath, meta = args
    d = Path(dirpath)
    files = sorted(d.glob("*.npy"))
    ids = [f.stem for f in files]
    bad = []
    for f, rid in zip(files, ids):
        try:
            a = np.load(f, mmap_mode="r")
        except Exception as e:                     # noqa: BLE001
            bad.append((rid, f"unreadable:{e}"))
            continue
        hw = meta.get(rid)
        if hw is None:
            bad.append((rid, "id_not_in_train_meta"))
            continue
        if tuple(a.shape) != (hw[0], hw[1]):
            bad.append((rid, f"shape {a.shape} != {(hw[0], hw[1])}"))
        if a.dtype not in (np.float16, np.float32):
            bad.append((rid, f"dtype {a.dtype}"))
    return {"key": key, "old_fold": fold, "dir": str(d), "n_files": len(files),
            "n_unique_ids": len(set(ids)), "ids": ids, "bad": bad}


def _subset_items():
    import pandas as pd
    ph = pd.read_csv(PH, dtype={"ID": str})
    ph["ID"] = ph["ID"].str.zfill(6)
    old = pd.read_csv(OLD, dtype={"ID": str})
    old["ID"] = old["ID"].str.zfill(6)
    oldmap = dict(zip(old.ID, old.fold))
    return ph, old, oldmap


def _fixed_idx(rid, n):
    """Fixed random pixel indices per image - identical for every model compared."""
    rng = np.random.default_rng(int(rid))
    return np.sort(rng.choice(n, size=min(NSAMP, n), replace=False))


def oof_work(items):
    from metrics_and_loss import rle_decode
    n, nm, nt = len(items), len(_MAPS), len(THR)
    inter = np.zeros((n, nm, nt), np.int32)
    pred = np.zeros((n, nm, nt), np.int32)
    rows = []
    pairs = [("cn", "g"), ("cn", "t"), ("sf", "g"), ("sf", "t"), ("cn", "sf"), ("g", "t")]
    acc = {f"{a}_{b}": np.zeros(6, np.float64) for a, b in pairs}
    for i, (rid, kf, ko, cnpath, sfpath) in enumerate(items):
        g = np.load(GX[kf] / f"{rid}.npy").astype(np.float32)
        t = np.load(TX[kf] / f"{rid}.npy").astype(np.float32)
        cn = np.load(ROOT / cnpath / f"{rid}.npy").astype(np.float32)
        sf = np.load(ROOT / sfpath / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        fg = int(gt.sum())
        frac = float(gt.mean())
        for j, spec, p in build_maps(_MAPS, g, t, cn, sf):
            hp, hn = hist_exact(p, gt)
            it, pr = counts_at(hp, hn, IDX)
            inter[i, j, :] = it.astype(np.int32)
            pred[i, j, :] = pr.astype(np.int32)
        idx = _fixed_idx(rid, g.size)
        gf = g.reshape(-1)[idx].astype(np.float64)
        tf = t.reshape(-1)[idx].astype(np.float64)
        cf = cn.reshape(-1)[idx].astype(np.float64)
        sfr = sf.reshape(-1)[idx].astype(np.float64)
        vec = {"g": gf, "t": tf, "cn": cf, "sf": sfr}
        for a, b in pairs:
            x, y = vec[a], vec[b]
            acc[f"{a}_{b}"] += np.array([x.sum(), y.sum(), (x * x).sum(),
                                         (y * y).sum(), (x * y).sum(),
                                         float(x.size)], np.float64)
        rows.append((rid, kf, ko, fg, frac))
    return inter, pred, rows, acc


def pearson(acc):
    sx, sy, sxx, syy, sxy, n = acc
    cov = sxy / n - (sx / n) * (sy / n)
    vx = sxx / n - (sx / n) ** 2
    vy = syy / n - (sy / n) ** 2
    return float(cov / np.sqrt(max(vx * vy, 1e-30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["inventory", "test", "screen", "oof", "search", "all"])
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()
    set_below_normal()
    workers = max(1, min(4, args.workers))
    t0 = time.time()

    import pandas as pd
    import dataset as D
    ph, old, oldmap = _subset_items()
    meta = D.meta_lookup(D.load_train_meta())
    log(f"[B] phash folds 0-1={int(ph.fold.isin([0,1]).sum())} old folds={old.fold.nunique()}")

    inv_path = OUTD / "expB_inventory.json"
    # ---------------- inventory ----------------
    if args.stage in ("inventory", "all"):
        tasks = []
        for c in CANDS:
            for k, d in c["oof"].items():
                tasks.append((c["key"], k, d, meta))
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(inv_work, tasks))
        old_ids = {k: set(old.ID[old.fold == k]) for k in range(5)}
        ph_ids = {k: set(ph.ID[ph.fold == k]) for k in range(5)}
        per = {}
        for r in res:
            key, k = r["key"], r["old_fold"]
            s = set(r["ids"])
            per.setdefault(key, {})[k] = {
                "dir": r["dir"], "n_files": r["n_files"], "n_unique": r["n_unique_ids"],
                "n_bad_shape_or_dtype": len(r["bad"]),
                "bad_examples": r["bad"][:5],
                "matches_old_fold": bool(s == old_ids[k]),
                "matches_phash_fold": bool(s == ph_ids[k]),
                "n_in_phash_fold_same": int(len(s & ph_ids[k])),
                "n_in_phash_f01": int(len(s & (ph_ids[0] | ph_ids[1]))),
            }
        # test cache audit
        test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
        test["ID"] = test["ID"].str.zfill(6)
        tids = set(test.ID)
        hwT = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
        for c in CANDS:
            if c["test"] is None:
                continue
            files = sorted((ROOT / c["test"]).glob("*.npy"))
            ts = set(f.stem for f in files)
            bad = []
            for f in files[:]:
                a = np.load(f, mmap_mode="r")
                if tuple(a.shape) != hwT.get(f.stem, (-1, -1)):
                    bad.append(f.stem)
            per.setdefault(c["key"], {})["test"] = {
                "dir": str(c["test"]), "n_files": len(files),
                "ids_match_test_csv": bool(ts == tids), "n_missing": len(tids - ts),
                "n_extra": len(ts - tids), "bad_shapes": len(bad)}
        # coverage
        p0 = set(ph.ID[ph.fold == 0])
        p1 = set(ph.ID[ph.fold == 1])
        cover = {}
        for c in CANDS:
            s = set()
            for d in c["oof"].values():
                s |= {f.stem for f in Path(d).glob("*.npy")}
            cover[c["key"]] = {"n_oof_total": len(s), "phash_f0": len(s & p0),
                               "phash_f1": len(s & p1), "phash_f01": len(s & (p0 | p1))}
        payload = {"candidates": per, "coverage": cover,
                   "old_split_file": str(OLD), "phash_split_file": str(PH),
                   "note": "ALL heterogeneous OOF caches match splits/folds.csv, none matches "
                           "splits/folds_phash5.csv; only images whose own old fold cache exists "
                           "give a genuine held-out prediction for the phash folds."}
        inv_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log("[B/inventory]", json.dumps(cover))
        for k, v in per.items():
            for kk, vv in v.items():
                if kk == "test":
                    log(f"  {k} test: {vv}")
                else:
                    log(f"  {k} old_fold{kk}: n={vv['n_files']} old={vv['matches_old_fold']} "
                        f"phash={vv['matches_phash_fold']} bad={vv['n_bad_shape_or_dtype']}")

    # ---------------- test-set statistics ----------------
    if args.stage in ("test", "all"):
        test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
        test["ID"] = test["ID"].str.zfill(6)
        tids = test.ID.tolist()
        series = {
            "global1024_mean5": [GC[k] for k in range(5)],
            "trufor_v2_mean2": [TC[k] for k in range(2)],
            "convnext_base": [ROOT / "outputs/test_prob_cache/convnext_mean"],
            "segformer_b4": [ROOT / "outputs/test_prob_cache/segformer_mean"],
            "iml_native1to1": [ROOT / "outputs/test_prob_cache/iml_native1to1_f0"],
        }
        pairs = [("convnext_base", "global1024_mean5"), ("convnext_base", "trufor_v2_mean2"),
                 ("segformer_b4", "global1024_mean5"), ("segformer_b4", "trufor_v2_mean2"),
                 ("iml_native1to1", "global1024_mean5"), ("segformer_b4", "convnext_base")]
        acc = {f"{a}_{b}": np.zeros(6, np.float64) for a, b in pairs}
        stats_acc = {k: np.zeros(4, np.float64) for k in series}   # sum, sumsq, npx, count>0.5
        for j, rid in enumerate(tids, 1):
            arrs = {}
            for name, dirs in series.items():
                acc_arr = None
                for d in dirs:
                    a = np.load(d / f"{rid}.npy").astype(np.float32)
                    acc_arr = a if acc_arr is None else acc_arr + a
                arrs[name] = acc_arr / np.float32(len(dirs))
            for name, a in arrs.items():
                af = a.astype(np.float64).reshape(-1)
                stats_acc[name] += np.array([af.sum(), (af * af).sum(), float(af.size),
                                             float((a > 0.5).sum())], np.float64)
            idx = _fixed_idx(rid, arrs["global1024_mean5"].size)
            vec = {k: v.reshape(-1)[idx].astype(np.float64) for k, v in arrs.items()}
            for a_, b_ in pairs:
                x, y = vec[a_], vec[b_]
                acc[f"{a_}_{b_}"] += np.array([x.sum(), y.sum(), (x * x).sum(),
                                               (y * y).sum(), (x * y).sum(),
                                               float(x.size)], np.float64)
            del arrs, vec
            if j % 100 == 0:
                log(f"  test stream {j}/500 {time.time()-t0:.0f}s")
        stats = {}
        for name, v in stats_acc.items():
            mean = v[0] / v[2]
            var = max(v[1] / v[2] - mean * mean, 0.0)
            stats[name] = {"mean": float(mean), "std": float(np.sqrt(var)),
                           "frac_gt_0.5": float(v[3] / v[2]), "n_pixels": int(v[2])}
            log(f"  test stat {name}: {json.dumps(stats[name])}")
        corr = {k: pearson(v) for k, v in acc.items()}
        (OUTD / "expB_test_stats.json").write_text(
            json.dumps({"stats": stats, "pearson": corr}, indent=2), encoding="utf-8")
        log("[B/test] corr", json.dumps({k: round(v, 4) for k, v in corr.items()}))

    # ---------------- aligned-subset OOF pass ----------------
    cn_of = {0: "outputs/convnext_base_fold0/oof", 1: "outputs/convnext_base_fold1/oof"}
    sf_of = {0: "outputs/segformer_b4_fold0/oof", 1: "outputs/segformer_b4_fold1/oof"}
    need = {}
    for k in (0, 1):
        for rid in ph.ID[ph.fold == k]:
            ko = oldmap.get(rid)
            if ko in (0, 1):
                need[rid] = (k, ko)
    items = [(rid, kf, ko, cn_of[ko], sf_of[ko]) for rid, (kf, ko) in need.items()]
    items.sort()
    log(f"[B/oof] aligned subset n={len(items)} "
        f"(f0={sum(1 for x in items if x[1]==0)}, f1={sum(1 for x in items if x[1]==1)})")

    base_specs = linear_map_specs()
    nl_specs = []
    a_rep = OUTD / "expA_report.json"
    if a_rep.exists():
        ra = json.loads(a_rep.read_text(encoding="utf-8"))
        fams = ra["families"]
        bf = max(fams, key=lambda f: fams[f]["nested"]["nested_oof_mean"])
        if bf in ("logit", "soft_gate"):
            bp = fams[bf]["best"].get("map_params", {})
            nl_specs = nonlinear_map_specs(bf, bp)
            log(f"[B] A winner={bf} -> add {len(nl_specs)} non-linear hetero maps {bp}")
    all_specs = base_specs + nl_specs
    maps_path = OUTD / "expB_maps.json"
    counts_path = OUTD / "expB_counts.npz"

    # ---------------- screening (rank the full simplex, keep 12) ----------------
    if args.stage in ("screen", "all") or not maps_path.exists():
        rng = np.random.default_rng(20261208)
        pick = []
        for k in (0, 1):
            sub = [it for it in items if it[1] == k]
            take = rng.permutation(len(sub))[: min(120, len(sub))]
            pick += [sub[i] for i in sorted(take.tolist())]
        log(f"[B/screen] {len(pick)} images x {len(all_specs)} maps")
        chunks = [c for c in (pick[i::8] for i in range(8)) if c]
        outs = []
        with ProcessPoolExecutor(workers, initializer=_init,
                                 initargs=(meta, all_specs)) as ex:
            for j, o in enumerate(ex.map(screen_work, chunks)):
                outs.append(o)
                log(f"  screen chunk {j+1}/{len(chunks)} {time.time()-t0:.0f}s")
        sc = np.concatenate(outs, 0)
        mean_sc = sc.mean(0).astype(np.float64)
        ranked = sorted(range(len(all_specs)), key=lambda j: -float(mean_sc[j].max()))
        keep = []
        for tag in ("g_only", "t_only", "cn_only", "sf_only", f"base_wt{BASE_W:.2f}"):
            for j, s in enumerate(all_specs):
                if s["tag"] == tag and j not in keep:
                    keep.append(j)
        for j in ranked:
            if len(keep) >= 12:
                break
            if j not in keep:
                keep.append(j)
        specs = [all_specs[j] for j in keep]
        maps_path.write_text(json.dumps(
            {"specs": specs,
             "screen_best": [{"tag": all_specs[j]["tag"],
                              "best_score": float(mean_sc[j].max()),
                              "best_thr": float(THR[int(np.argmax(mean_sc[j]))])}
                             for j in ranked]}, indent=2), encoding="utf-8")
        log(f"[B/screen] kept {len(specs)}: {[s['tag'] for s in specs]}")
    else:
        specs = json.loads(maps_path.read_text(encoding="utf-8"))["specs"]
        log(f"[B] reuse {len(specs)} screened maps")

    if args.stage in ("oof", "all"):
        chunks = [c for c in (items[i::24] for i in range(24)) if c]
        ii, pp, rows = [], [], []
        acc = None
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(meta, specs)) as ex:
            for j, (a, b, r, ac) in enumerate(ex.map(oof_work, chunks)):
                ii.append(a)
                pp.append(b)
                rows += r
                acc = ac if acc is None else {k: acc[k] + ac[k] for k in acc}
                log(f"  oof chunk {j+1}/{len(chunks)} {time.time()-t0:.0f}s")
        inter = np.concatenate(ii, 0)
        pred = np.concatenate(pp, 0)
        rid = np.asarray([r[0] for r in rows])
        kf = np.asarray([r[1] for r in rows], np.int32)
        ko = np.asarray([r[2] for r in rows], np.int32)
        fg = np.asarray([r[3] for r in rows], np.int64)
        frac = np.asarray([r[4] for r in rows], np.float64)
        np.savez_compressed(counts_path, inter=inter, pred=pred, rid=rid,
                            fold=kf, oldfold=ko, fg=fg, frac=frac)
        corr = {k: pearson(v) for k, v in acc.items()}
        (OUTD / "expB_oof_corr.json").write_text(json.dumps(corr, indent=2), encoding="utf-8")
        log("[B/oof] corr", json.dumps({k: round(v, 4) for k, v in corr.items()}))

    if args.stage in ("search", "all"):
        z = np.load(counts_path, allow_pickle=False)
        analyze_B(z["inter"], z["pred"], z["fold"], z["fg"], z["frac"], specs, t0)


def screen_work(items):
    from metrics_and_loss import rle_decode
    n, ns, nt = len(items), len(_MAPS), len(THR)
    out = np.zeros((n, ns, nt), np.float32)
    for i, (rid, kf, ko, cnpath, sfpath) in enumerate(items):
        g = np.load(GX[kf] / f"{rid}.npy").astype(np.float32)
        t = np.load(TX[kf] / f"{rid}.npy").astype(np.float32)
        cn = np.load(ROOT / cnpath / f"{rid}.npy").astype(np.float32)
        sf = np.load(ROOT / sfpath / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        fg = float(gt.sum())
        for j, spec, pm in build_maps(_MAPS, g, t, cn, sf):
            hp, hn = hist_screen(pm, gt)
            it, pr = counts_at_screen(hp, hn, IDX_S)
            sco, _, _, _ = metrics(it, pr, fg)
            out[i, j, :] = sco
    return out


def _cfg_scores(score_cube, mats, thrs):
    n = score_cube.shape[0]
    stack = np.stack([score_cube[:, m, thrs] for m in mats], axis=1)
    return stack.reshape(n, -1)


def nested(smat, fold):
    s0 = smat[fold == 0].mean(0)
    s1 = smat[fold == 1].mean(0)
    j0, j1 = int(np.argmax(s0)), int(np.argmax(s1))
    return {"select_on_fold0": {"cfg": j0, "fold0": float(s0[j0]), "fold1": float(s1[j0])},
            "select_on_fold1": {"cfg": j1, "fold0": float(s0[j1]), "fold1": float(s1[j1])},
            "nested_oof_mean": float((s1[j0] + s0[j1]) / 2.0),
            "fold0_heldout": float(s0[j1]), "fold1_heldout": float(s1[j0])}


def analyze_B(inter, pred, fold, fg, frac, specs, t0, thr=None):
    thr0 = np.asarray(THR if thr is None else thr, dtype=np.float64)
    sc, dc, io, rc = metrics(inter, pred, fg[:, None, None])
    labels = [s["tag"] for s in specs]
    tags = [s["tag"] for s in specs]
    all_thr = list(range(len(THR)))
    bm = tags.index(f"base_wt{BASE_W:.2f}")
    bt = int(round((BASE_T - float(thr0[0])) / 0.005))
    subset_anchor = float(sc[:, bm, bt].mean())
    per_fold_anchor = {int(k): float(sc[fold == k, bm, bt].mean()) for k in (0, 1)}
    log(f"[B] subset anchor {subset_anchor:.9f} f0={per_fold_anchor[0]:.9f} f1={per_fold_anchor[1]:.9f}")

    singles = {}
    for tag in ("g_only", "t_only", "cn_only", "sf_only"):
        mi = tags.index(tag)
        m = sc[:, mi, :].mean(0)
        j = int(np.argmax(m))
        singles[tag] = {"best_thr": float(thr0[j]), "official_score": float(m[j]),
                        "per_fold": {int(k): float(sc[fold == k, mi, j].mean()) for k in (0, 1)},
                        "buckets": bucket_table(sc[:, mi, j], dc[:, mi, j], io[:, mi, j],
                                                rc[:, mi, j], pred[:, mi, j], fg, frac)}

    smat = _cfg_scores(sc, list(range(len(specs))), all_thr)
    cfgs = [(m, t) for m in range(len(specs)) for t in all_thr]
    mean_all = smat.mean(0)
    jb = int(np.argmax(mean_all))
    m, ti = cfgs[jb]
    best_sc = sc[:, m, ti]
    per_fold_best = {int(k): float(best_sc[fold == k].mean()) for k in (0, 1)}
    nst = nested(smat, fold)
    btab = bucket_table(best_sc, dc[:, m, ti], io[:, m, ti], rc[:, m, ti], pred[:, m, ti], fg, frac)
    total_buckets = bucket_table(sc[:, bm, bt], dc[:, bm, bt], io[:, bm, bt],
                                 rc[:, bm, bt], pred[:, bm, bt], fg, frac)
    top = int(np.argsort(-mean_all)[0])
    top5 = [{"tag": tags[cfgs[j][0]], "thr": float(thr0[cfgs[j][1]]),
             "official_score": float(mean_all[j])} for j in np.argsort(-mean_all)[:8]]

    gate = {
        "subset_anchor": subset_anchor,
        "subset_anchor_per_fold": per_fold_anchor,
        "note": "the +0.0003 / +0.0002 margins are evaluated against the full-2000 anchor "
                "0.9632430093739187, but this subset score is measured on only the images that "
                "have a genuine held-out heterogeneous prediction",
        "nested_oof_mean": nst["nested_oof_mean"],
        "nested_gain_vs_full_anchor": nst["nested_oof_mean"] - ANCHOR,
        "nested_gain_vs_subset_anchor": nst["nested_oof_mean"] - subset_anchor,
        "fold0_gain_vs_subset_anchor": per_fold_best[0] - per_fold_anchor[0],
        "fold1_gain_vs_subset_anchor": per_fold_best[1] - per_fold_anchor[1],
    }
    gate["passes_margin_0.0003"] = bool(gate["nested_gain_vs_full_anchor"] >= 0.0003)
    gate["passes_both_folds"] = bool(gate["fold0_gain_vs_subset_anchor"] > 0 and
                                     gate["fold1_gain_vs_subset_anchor"] > 0)
    gate["passes"] = bool(gate["passes_margin_0.0003"] and gate["passes_both_folds"])

    report = {
        "n_images": int(len(fg)),
        "n_fold0": int((fold == 0).sum()), "n_fold1": int((fold == 1).sum()),
        "thresholds": [float(t) for t in thr0],
        "map_specs": specs,
        "single_model": singles,
        "best": {"tag": tags[m], "spec": specs[m], "thr": float(thr0[ti]),
                 "official_score": float(best_sc.mean()),
                 "subset_anchor": subset_anchor,
                 "gain_vs_subset_anchor": float(best_sc.mean()) - subset_anchor,
                 "dice": float(dc[:, m, ti].mean()), "iou": float(io[:, m, ti].mean()),
                 "recall": float(rc[:, m, ti].mean())},
        "per_fold_best": per_fold_best,
        "nested": nst,
        "top8": top5,
        "buckets_best": btab,
        "buckets_subset_anchor": total_buckets,
        "bucket_delta_vs_subset_anchor": {
            b: (None if btab[b].get("n", 0) == 0 else
                btab[b]["official_score"] - total_buckets[b]["official_score"])
            for b in ("tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all")},
        "gate": gate,
        "runtime_s": round(time.time() - t0, 1),
        "generated": now(),
    }
    (OUTD / "expB_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("[B] best", json.dumps(report["best"]))
    log("[B] nested", json.dumps(nst))
    log("[B] gate", json.dumps(gate))


if __name__ == "__main__":
    main()