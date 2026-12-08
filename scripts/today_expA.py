"""Experiment A - explicit soft gating, non-linear fusion and 0.005 threshold grid.

Runs on the full folds-phash5 Fold 0-1 OOF (2000 images) built from the existing
Global1024 + TruFor v2 caches.  Three passes:

  screen -> rank every candidate map quickly with cv2 histograms (400 images)
  exact  -> per-image exact pixel counts for the selected maps (2000 images)
  analyze-> every score, bucket table and nested 2-fold CV, plus the anchor check

Nothing is written outside outputs/today_cpu_exp; no historical artifact is touched.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from today_lib import (
    ANCHOR, ANCHOR_F0, ANCHOR_F1, BASE_T, BASE_W, BUCKETS, MAX_WORKERS, NB,
    NSCREEN, OUTD, ROOT, bucket_table, counts_at, counts_at_screen, hist_exact,
    hist_screen, iter_maps, log, make_map, map_label, metrics, now, or_configs,
    or_counts_image, set_below_normal,
)

GX = {k: ROOT / f"outputs/phase5_v2/global1024_seg/fold{k}/oof" for k in range(5)}
TX = {k: ROOT / f"outputs/phase5_v2/trufor_v2_1to1/fold{k}/oof" for k in range(2)}

THR = np.round(np.arange(0.30, 0.7001, 0.005), 3)
IDX = np.rint(THR * NB).astype(int)
IDX_S = np.minimum(np.rint(THR * NSCREEN).astype(int), NSCREEN)
DT = {round(float(t), 3): i for i, t in enumerate(THR)}


def thr_idx(t):
    return int(round((float(t) - 0.30) / 0.005))

_META = None
_SPECS = None


def _init(meta, specs):
    global _META, _SPECS
    _META, _SPECS = meta, specs
    set_below_normal()


def all_specs():
    s = []
    for w in (0.36, 0.38, 0.40, 0.42):
        s.append(dict(kind="lin", w=w))
    for (g0, g1) in ((0.0, 0.05), (0.0, 0.10), (0.01, 0.10), (0.20, 0.40)):
        for w in (0.30, 0.40, 0.50):
            s.append(dict(kind="soft", g0=g0, g1=g1, w=w))
    for w in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        s.append(dict(kind="logit", w=w))
    return s


def screen_work(items):
    from metrics_and_loss import rle_decode
    n, ns, nt = len(items), len(_SPECS), len(THR)
    out = np.zeros((n, ns, nt), np.float32)
    for i, (rid, k) in enumerate(items):
        g = np.load(GX[k] / f"{rid}.npy").astype(np.float32)
        t = np.load(TX[k] / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        fg = float(gt.sum())
        for j, spec, p in iter_maps(_SPECS, g, t):
            hp, hn = hist_screen(p, gt)
            it, pr = counts_at_screen(hp, hn, IDX_S)
            sc, _, _, _ = metrics(it, pr, fg)
            out[i, j, :] = sc
    return out


def exact_work(items):
    from metrics_and_loss import rle_decode
    cfgs = or_configs()
    n, nm, nt = len(items), len(_SPECS), len(THR)
    inter = np.zeros((n, nm, nt), np.int32)
    pred = np.zeros((n, nm, nt), np.int32)
    ointer = np.zeros((n, len(cfgs)), np.int32)
    opred = np.zeros((n, len(cfgs)), np.int32)
    rows = []
    for i, (rid, k) in enumerate(items):
        g = np.load(GX[k] / f"{rid}.npy").astype(np.float32)
        t = np.load(TX[k] / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        fg = int(gt.sum())
        frac = float(gt.mean())
        for j, spec, p in iter_maps(_SPECS, g, t):
            hp, hn = hist_exact(p, gt)
            it, pr = counts_at(hp, hn, IDX)
            inter[i, j, :] = it.astype(np.int32)
            pred[i, j, :] = pr.astype(np.int32)
        oi, op = or_counts_image(g, t, gt, cfgs)
        ointer[i] = oi.astype(np.int32)
        opred[i] = op.astype(np.int32)
        rows.append((rid, k, fg, frac))
    return inter, pred, ointer, opred, rows


def _chunk(items, target):
    n = max(1, min(target, len(items)))
    return [c for c in (items[i::n] for i in range(n)) if c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["screen", "exact", "analyze", "all"])
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N images")
    ap.add_argument("--n-screen", type=int, default=400)
    args = ap.parse_args()
    set_below_normal()
    workers = max(1, min(4, args.workers))
    t0 = time.time()

    import dataset as D
    import pandas as pd
    split = pd.read_csv(ROOT / "splits/folds_phash5.csv", dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6)
    meta = D.meta_lookup(D.load_train_meta())
    fold_of = dict(zip(split.ID, split.fold))
    ids01 = split.loc[split.fold.isin([0, 1]), "ID"].tolist()
    assert len(ids01) == 2000
    items = [(rid, int(fold_of[rid])) for rid in ids01]
    if args.limit:
        items = items[: args.limit]
    log(f"[A] items={len(items)} workers={workers}")

    specs_path = OUTD / "expA_maps.json"
    screen_path = OUTD / "expA_screen.npz"
    counts_path = OUTD / "expA_counts.npz"

    # ---------------- screen ----------------
    if args.stage in ("screen", "all") and not (args.stage == "all" and counts_path.exists()):
        specs = all_specs()
        rng = np.random.default_rng(20261208)
        pick = []
        for k in (0, 1):
            ids_k = [r for r, kk in items if kk == k]
            take = rng.permutation(len(ids_k))[: args.n_screen // 2]
            pick += [(ids_k[i], k) for i in sorted(take.tolist())]
        log(f"[A/screen] {len(pick)} images x {len(specs)} maps")
        chunks = _chunk(pick, min(8, workers * 2))
        outs = []
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(meta, specs)) as ex:
            for j, o in enumerate(ex.map(screen_work, chunks)):
                outs.append(o)
                log(f"  screen chunk {j+1}/{len(chunks)} {time.time()-t0:.0f}s")
        sc = np.concatenate(outs, 0)                    # [n, nspec, nthr]
        mean_sc = sc.mean(0).astype(np.float64)
        spec_best = []
        for j, sp in enumerate(specs):
            bi = int(np.argmax(mean_sc[j]))
            spec_best.append({"label": map_label(sp), "spec": sp,
                              "screen_best_thr": float(THR[bi]),
                              "screen_best_score": float(mean_sc[j][bi])})
        np.savez(screen_path, scores=sc, thr=THR)
        (OUTD / "expA_screen.json").write_text(json.dumps(spec_best, indent=2), encoding="utf-8")

        # exact map selection: all linear + top 6 soft + top 4 logit
        sel = [b for b in spec_best if b["spec"]["kind"] == "lin"]
        for kind, keep in (("soft", 6), ("logit", 4)):
            cand = [b for b in spec_best if b["spec"]["kind"] == kind]
            cand.sort(key=lambda b: -b["screen_best_score"])
            sel += cand[:keep]
        sel.sort(key=lambda b: (b["spec"]["kind"], -b["screen_best_score"]))
        exact_specs = [b["spec"] for b in sel]
        payload = {"exact_specs": exact_specs,
                   "exact_labels": [map_label(s) for s in exact_specs],
                   "thresholds": [float(t) for t in THR],
                   "screen": spec_best}
        specs_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log(f"[A/screen] selected {len(exact_specs)} exact maps: " +
            ", ".join(payload["exact_labels"]))
    else:
        payload = json.loads(specs_path.read_text(encoding="utf-8"))
        exact_specs = payload["exact_specs"]
        log(f"[A] reuse {len(exact_specs)} selected maps")

    # ---------------- exact ----------------
    if args.stage in ("exact", "all"):
        log(f"[A/exact] {len(items)} images x {len(exact_specs)} maps")
        chunks = _chunk(items, 40)
        ii, pp, oi, op, rows = [], [], [], [], []
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(meta, exact_specs)) as ex:
            for j, (a, b, c, d, r) in enumerate(ex.map(exact_work, chunks)):
                ii.append(a)
                pp.append(b)
                oi.append(c)
                op.append(d)
                rows += r
                log(f"  exact chunk {j+1}/{len(chunks)} {time.time()-t0:.0f}s")
        inter = np.concatenate(ii, 0)
        pred = np.concatenate(pp, 0)
        ointer = np.concatenate(oi, 0)
        opred = np.concatenate(op, 0)
        rid = np.asarray([r[0] for r in rows])
        kk = np.asarray([r[1] for r in rows], np.int32)
        fg = np.asarray([r[2] for r in rows], np.int64)
        frac = np.asarray([r[3] for r in rows], np.float64)
        np.savez_compressed(counts_path, inter=inter, pred=pred, ointer=ointer,
                            opred=opred, rid=rid, fold=kk, fg=fg, frac=frac)
        log(f"[A/exact] saved {counts_path.name} {inter.shape} {time.time()-t0:.0f}s")

    # ---------------- analyze ----------------
    z = np.load(counts_path, allow_pickle=False)
    inter, pred = z["inter"], z["pred"]
    ointer, opred = z["ointer"], z["opred"]
    kk, fg, frac = z["fold"], z["fg"], z["frac"]
    labels = [map_label(s) for s in exact_specs]
    cfgs_or = or_configs()
    report = analyze(inter, pred, ointer, opred, kk, fg, frac, labels, cfgs_or, exact_specs)
    report["runtime_s"] = round(time.time() - t0, 1)
    report["generated"] = now()
    (OUTD / "expA_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("[A] baseline", json.dumps(report["baseline"]["all"]))
    log("[A] done", report["runtime_s"], "s")


def _score_cube(inter, pred, fg):
    """[n, nmap, nthr] official score from count cubes."""
    sc, dc, io, rc = metrics(inter, pred, fg[:, None, None])
    return sc, dc, io, rc


def _cfg_scores(score_cube, mats, thrs):
    """Flatten (map, threshold) configs into [n, ncfg], map-major then threshold."""
    n = score_cube.shape[0]
    stack = np.stack([score_cube[:, m, thrs] for m in mats], axis=1)   # [n, nm, nt]
    return stack.reshape(n, -1)


def _cfg_list(mats, thrs):
    return [(m, t) for m in mats for t in thrs]


def nested(smat, fold):
    s0 = smat[fold == 0].mean(0)
    s1 = smat[fold == 1].mean(0)
    j0, j1 = int(np.argmax(s0)), int(np.argmax(s1))
    return {
        "select_on_fold0": {"cfg": j0, "fold0": float(s0[j0]), "fold1": float(s1[j0])},
        "select_on_fold1": {"cfg": j1, "fold0": float(s0[j1]), "fold1": float(s1[j1])},
        "nested_oof_mean": float((s1[j0] + s0[j1]) / 2.0),
        "fold0_heldout": float(s0[j1]),
        "fold1_heldout": float(s1[j0]),
    }


def analyze(inter, pred, ointer, opred, kk, fg, frac, labels, cfgs_or, specs):
    sc_cube, dc_cube, io_cube, rc_cube = _score_cube(inter, pred, fg)
    fold = kk
    lin_mats = [i for i, s in enumerate(specs) if s["kind"] == "lin"]
    soft_mats = [i for i, s in enumerate(specs) if s["kind"] == "soft"]
    logit_mats = [i for i, s in enumerate(specs) if s["kind"] == "logit"]
    all_thr = list(range(len(THR)))

    # ---------- baseline anchor ----------
    bm = labels.index("lin_w0.40")
    bt = thr_idx(0.41)
    b_sc = sc_cube[:, bm, bt]
    b_dc, b_io, b_rc = dc_cube[:, bm, bt], io_cube[:, bm, bt], rc_cube[:, bm, bt]
    b_pred = pred[:, bm, bt]
    base = {"w": BASE_W, "thr": BASE_T,
            "all": {"official_score": float(b_sc.mean()),
                    "dice": float(b_dc.mean()), "iou": float(b_io.mean()),
                    "recall": float(b_rc.mean()),
                    "abs_diff_vs_anchor": abs(float(b_sc.mean()) - ANCHOR)},
            "per_fold": {int(k): float(b_sc[fold == k].mean()) for k in (0, 1)},
            "anchor_expected": ANCHOR, "anchor_fold0_expected": ANCHOR_F0,
            "anchor_fold1_expected": ANCHOR_F1,
            "buckets": bucket_table(b_sc, b_dc, b_io, b_rc, b_pred, fg, frac)}

    result = {"families": {}}

    def summarize(name, mats, thrs, desc):
        smat = _cfg_scores(sc_cube, mats, thrs)          # [n, ncfg]
        cfgs = _cfg_list(mats, thrs)
        mean_all = smat.mean(0)
        jb = int(np.argmax(mean_all))
        m, ti = cfgs[jb]
        thr = float(THR[ti])
        sc = sc_cube[:, m, ti]
        dc, io, rc, pr = dc_cube[:, m, ti], io_cube[:, m, ti], rc_cube[:, m, ti], pred[:, m, ti]
        btab = bucket_table(sc, dc, io, rc, pr, fg, frac)
        top = np.argsort(-mean_all)[:10]
        top_list = []
        for j in top:
            mm, tt = cfgs[j]
            top_list.append({"label": labels[mm], "map_params": specs[mm],
                             "thr": float(THR[tt]), "official_score": float(mean_all[j])})
        per_fold = {int(k): float(sc[fold == k].mean()) for k in (0, 1)}
        nst = nested(smat, fold)
        entry = {"description": desc, "n_configs": len(cfgs),
                 "best": {"label": labels[m], "map_params": specs[m], "thr": thr,
                          "official_score": float(mean_all[jb]),
                          "dice": float(dc.mean()), "iou": float(io.mean()),
                          "recall": float(rc.mean())},
                 "per_fold": per_fold,
                 "gain_vs_anchor": float(mean_all[jb]) - ANCHOR,
                 "gain_vs_anchor_fold0": per_fold[0] - ANCHOR_F0,
                 "gain_vs_anchor_fold1": per_fold[1] - ANCHOR_F1,
                 "nested": nst,
                 "nested_vs_anchor": nst["nested_oof_mean"] - ANCHOR,
                 "top10": top_list,
                 "buckets": btab,
                 "bucket_delta_vs_baseline": {
                     b: (None if btab[b].get("n", 0) == 0 else
                         btab[b]["official_score"] - base["buckets"][b]["official_score"])
                     for b in ("tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all")}}
        result["families"][name] = entry
        return smat, cfgs, entry

    # family 1: fine linear scan
    sm_lin, cf_lin, e_lin = summarize("linear_fine", lin_mats, all_thr,
                                      "p=(1-w)g+w t, w in {0.36,0.38,0.40,0.42}, thr grid 0.005")

    # family 2: OR rescue gate
    o_sc, o_dc, o_io, o_rc = metrics(ointer, opred, fg[:, None])
    o_mean = o_sc.mean(0)
    jo = int(np.argmax(o_mean))
    a, b_, c_ = cfgs_or[jo]
    o_pred = opred[:, jo]
    o_btab = bucket_table(o_sc[:, jo], o_dc[:, jo], o_io[:, jo], o_rc[:, jo], o_pred, fg, frac)
    o_pf = {int(k): float(o_sc[fold == k, jo].mean()) for k in (0, 1)}
    o_top = []
    for j in np.argsort(-o_mean)[:10]:
        o_top.append({"thr_g": cfgs_or[j][0], "thr_gate": cfgs_or[j][1],
                      "thr_t": cfgs_or[j][2], "official_score": float(o_mean[j])})
    o_nst = nested(o_sc, fold)
    result["families"]["or_gate"] = {
        "description": "pred = (g>=thr_g) | ((g>=thr_gate) & (t>=thr_t))",
        "n_configs": len(cfgs_or),
        "best": {"thr_g": a, "thr_gate": b_, "thr_t": c_,
                 "official_score": float(o_mean[jo]),
                 "dice": float(o_dc[:, jo].mean()), "iou": float(o_io[:, jo].mean()),
                 "recall": float(o_rc[:, jo].mean())},
        "per_fold": o_pf,
        "gain_vs_anchor": float(o_mean[jo]) - ANCHOR,
        "gain_vs_anchor_fold0": o_pf[0] - ANCHOR_F0,
        "gain_vs_anchor_fold1": o_pf[1] - ANCHOR_F1,
        "nested": o_nst,
        "nested_vs_anchor": o_nst["nested_oof_mean"] - ANCHOR,
        "top10": o_top,
        "buckets": o_btab,
        "bucket_delta_vs_baseline": {
            b: (None if o_btab[b].get("n", 0) == 0 else
                o_btab[b]["official_score"] - base["buckets"][b]["official_score"])
            for b in ("tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all")}}

    # family 3: soft gate
    sm_soft, cf_soft, e_soft = summarize(
        "soft_gate", soft_mats, all_thr,
        "gate=clip((g-g0)/(g1-g0),0,1); P=(1-w)g+w t*gate")
    # family 4: logit fusion
    sm_logit, cf_logit, e_logit = summarize(
        "logit", logit_mats, all_thr,
        "sigmoid((1-w)*logit(g)+w*logit(t))")

    # ---------- required fine table: w x (thr-w) ----------
    fine_tab = {}
    for w in (0.36, 0.38, 0.40, 0.42):
        mi = labels.index(f"lin_w{w:.2f}")
        row = {}
        for d in (0.005, 0.010, 0.015, 0.020, 0.025):
            thr = round(w + d, 3)
            ti = thr_idx(thr)
            sc = sc_cube[:, mi, ti]
            row[f"thr_minus_w={d:.3f}"] = {
                "thr": thr, "official_score": float(sc.mean()),
                "fold0": float(sc[fold == 0].mean()), "fold1": float(sc[fold == 1].mean()),
                "gain_vs_anchor": float(sc.mean()) - ANCHOR,
                "tiny_lt1": float(sc[(np.asarray([bucket_of_local(f) for f in frac]) == "tiny_lt1")].mean()),
                "small_1to5": float(sc[(np.asarray([bucket_of_local(f) for f in frac]) == "small_1to5")].mean())}
        # full 0.005 sweep around the cliff for this w
        sweep = {float(THR[t]): float(sc_cube[:, mi, t].mean()) for t in all_thr
                 if w - 0.060 <= THR[t] <= w + 0.060}
        fine_tab[f"w={w:.2f}"] = {"thr_minus_w": row, "sweep_pm_0.06": sweep}
    result["fine_linear_table"] = fine_tab

    # ---------- OR gate structure table ----------
    or_tab = {}
    for j, (a, b_, c_) in enumerate(cfgs_or):
        or_tab[f"g{a:.2f}_gate{b_:.3f}_t{c_:.2f}"] = float(o_mean[j])
    result["or_gate_scores"] = or_tab

    result["baseline"] = base
    result["thresholds"] = [float(t) for t in THR]
    result["map_labels"] = labels
    result["map_specs"] = specs
    result["or_configs"] = cfgs_or

    # ---------- candidate-2 gate ----------
    best_family = max(result["families"],
                      key=lambda f: result["families"][f]["nested"]["nested_oof_mean"])
    bf = result["families"][best_family]
    cand = {
        "family": best_family,
        "nested_oof_mean": bf["nested"]["nested_oof_mean"],
        "nested_gain_vs_anchor": bf["nested"]["nested_oof_mean"] - ANCHOR,
        "fold0_gain_at_best_cfg": bf["gain_vs_anchor_fold0"],
        "fold1_gain_at_best_cfg": bf["gain_vs_anchor_fold1"],
    }
    cand["passes_margin_0.0002"] = bool(cand["nested_gain_vs_anchor"] >= 0.0002)
    cand["passes_both_folds"] = bool(cand["fold0_gain_at_best_cfg"] > 0 and
                                     cand["fold1_gain_at_best_cfg"] > 0)
    cand["passes"] = bool(cand["passes_margin_0.0002"] and cand["passes_both_folds"])
    result["candidate2_gate"] = cand
    return result


def bucket_of_local(f):
    if f <= 0.0:
        return "empty"
    if f < 0.01:
        return "tiny_lt1"
    if f < 0.05:
        return "small_1to5"
    if f < 0.20:
        return "medium_5to20"
    return "large_gt20"


if __name__ == "__main__":
    main()