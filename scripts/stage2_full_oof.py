"""Stage 2: full-5000 streaming OOF statistics + exact grid + bucket tables.

Memory-safe: every image is reduced to a 101-bin histogram of (GT-positive,
GT-negative) pixels, so no full probability-image set is ever held in RAM.

Score convention (matches the validated 0.96324 calibration):
    official_score = mean_i  (0.7 * IoU + 0.3 * Recall)
Dice (2I/(P+G)) is reported alongside.

Pass A (Global1024, 5000 imgs) and Pass B (folds 0-1 2D grid, 2000 imgs) are
cached to .npz so report-only iterations are cheap.
"""
from __future__ import annotations
import os, sys, json, csv, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, r"D:/projects/AIGC_Detection_Project")
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(r"D:/projects/AIGC_Detection_Project")
OUTD = ROOT / "outputs" / "phase5_v2"
CACHE_A = OUTD / "_stage2_passA.npz"
CACHE_B = OUTD / "_stage2_passB.npz"
GX = {k: ROOT / f"outputs/phase5_v2/global1024_seg/fold{k}/oof" for k in range(5)}
TX = {k: ROOT / f"outputs/phase5_v2/trufor_v2_1to1/fold{k}/oof" for k in range(2)}
TC = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(2)}
GC = {k: ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}" for k in range(5)}
CAL = ROOT / "outputs/sub_v2_folds0to1_fusion_calibrated.csv"

G_THRS = np.round(np.arange(0.34, 0.4601, 0.01), 2)
W_LIST = np.round(np.arange(0.30, 0.5501, 0.02), 2)
F_THRS = np.round(np.arange(0.36, 0.4601, 0.01), 2)
BASE_W, BASE_T = 0.40, 0.41
WORKERS = 10
NCHUNK = 40

_META = None
_SPLIT = None
_SPLIT_REV = {}


def _init(meta, split):
    global _META, _SPLIT
    _META, _SPLIT = meta, split


def _init_fuse(meta, rev):
    global _META, _SPLIT_REV
    _META = meta
    _SPLIT_REV = rev


def bucket_of(frac):
    if frac <= 0.0:
        return "empty"
    if frac < 0.01:
        return "tiny_lt1"
    if frac < 0.05:
        return "small_1to5"
    if frac < 0.20:
        return "medium_5to20"
    return "large_gt20"


BUCKETS = ["empty", "tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"]


def _hist(p, gt):
    bins = np.clip((p * 100).astype(np.int32), 0, 100)
    f = np.bincount(bins[gt], minlength=101)[:101]
    b = np.bincount(bins[~gt], minlength=101)[:101]
    return f, b


def work_global(k):
    from metrics_and_loss import rle_decode
    ids = _SPLIT[k]
    F, B, fg, frac = [], [], [], []
    for rid in ids:
        g = np.load(GX[k] / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        f, b = _hist(g, gt)
        F.append(f)
        B.append(b)
        fg.append(int(gt.sum()))
        frac.append(float(gt.mean()))
    return k, np.asarray(F, np.int32), np.asarray(B, np.int32), np.asarray(fg, np.int64), np.asarray(frac, np.float64)


def work_fuse(chunk):
    from metrics_and_loss import rle_decode
    out_f, out_b, out_meta = [], [], []
    for rid in chunk:
        k = int(_SPLIT_REV[rid])
        t = np.load(TX[k] / f"{rid}.npy").astype(np.float32)
        g = np.load(GX[k] / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        fl, bl = [], []
        for wv in W_LIST:
            p = np.float32(wv) * t + np.float32(1.0 - wv) * g
            f, b = _hist(p, gt)
            fl.append(f)
            bl.append(b)
        out_f.append(fl)
        out_b.append(bl)
        out_meta.append((rid, k, int(gt.sum()), float(gt.mean())))
    return np.asarray(out_f, np.int32), np.asarray(out_b, np.int32), out_meta


def per_image(F, B, fg, thr):
    idx = int(round(thr * 100))
    inter = F[:, idx:].sum(1).astype(np.float64)
    pred = inter + B[:, idx:].sum(1).astype(np.float64)
    fg = fg.astype(np.float64)
    union = pred + fg - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1.0), 1.0)
    rec = np.where(fg == 0, 1.0, inter / np.maximum(fg, 1.0))
    score = 0.7 * iou + 0.3 * rec
    both = pred + fg
    dice = np.where(both == 0, 1.0, 2.0 * inter / np.maximum(both, 1.0))
    return score, dice, iou, rec, inter, pred, fg


def pw(F, B, fg, wv, thr):
    wi = int(np.argmin(np.abs(W_LIST - wv)))
    return per_image(F[:, wi, :], B[:, wi, :], fg, thr)


def sweep(F, B, fg, thrs):
    return [float(per_image(F, B, fg, t)[0].mean()) for t in thrs]


def log(*a):
    print(*a, flush=True)


def bucket_table(score, dice, iou, rec, pred, fg, frac):
    tab = {}
    names = np.asarray([bucket_of(f) for f in frac])
    for b in BUCKETS:
        sel = np.ones(len(frac), bool) if b == "all" else (names == b)
        n = int(sel.sum())
        if n == 0:
            tab[b] = {"n": 0}
            continue
        tab[b] = {"n": n,
                  "official_score": float(score[sel].mean()),
                  "dice": float(dice[sel].mean()),
                  "iou": float(iou[sel].mean()),
                  "recall": float(rec[sel].mean()),
                  "mean_gt_area_frac": float(frac[sel].mean()),
                  "empty_gt_false_positives": int(((fg == 0) & (pred > 0))[sel].sum())}
    return tab


def main():
    t0 = time.time()
    split_df = pd.read_csv(ROOT / "splits/folds_phash5.csv", dtype={"ID": str})
    split_df["ID"] = split_df["ID"].str.zfill(6)
    import dataset as D
    meta = D.meta_lookup(D.load_train_meta())
    split = {k: split_df.loc[split_df.fold == k, "ID"].tolist() for k in range(5)}
    rev = {rid: k for k in range(5) for rid in split[k]}
    for k in range(5):
        assert len(split[k]) == 1000 and len(list(GX[k].glob("*.npy"))) == 1000

    # ---------------- pass A ----------------
    if CACHE_A.exists():
        z = np.load(CACHE_A)
        resA = {k: (z[f"F{k}"], z[f"B{k}"], z[f"fg{k}"], z[f"frac{k}"]) for k in range(5)}
        log("passA cache hit")
    else:
        resA = {}
        with ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(meta, split)) as ex:
            for k, F, B, fg, frac in ex.map(work_global, list(range(5))):
                resA[k] = (F, B, fg, frac)
                log(f"  passA fold{k} n={len(fg)} {time.time()-t0:.0f}s")
        blob = {}
        for k in range(5):
            blob[f"F{k}"] = resA[k][0]
            blob[f"B{k}"] = resA[k][1]
            blob[f"fg{k}"] = resA[k][2]
            blob[f"frac{k}"] = resA[k][3]
        np.savez(CACHE_A, **blob)
    g_per_fold = {}
    for k in range(5):
        F, B, fg, frac = resA[k]
        sc = sweep(F, B, fg, G_THRS)
        bi = int(np.argmax(sc))
        g_per_fold[k] = {"n": len(fg),
                         "scores_by_thr": {float(t): s for t, s in zip(G_THRS, sc)},
                         "best_thr": float(G_THRS[bi]), "best_score": float(sc[bi])}
    F_all = np.concatenate([resA[k][0] for k in range(5)])
    B_all = np.concatenate([resA[k][1] for k in range(5)])
    fg_all = np.concatenate([resA[k][2] for k in range(5)])
    frac_all = np.concatenate([resA[k][3] for k in range(5)])
    sc_all = sweep(F_all, B_all, fg_all, G_THRS)
    gb = int(np.argmax(sc_all))
    g_best_thr, g_best = float(G_THRS[gb]), float(sc_all[gb])
    log("global merged best", g_best_thr, g_best)

    # ---------------- pass B ----------------
    if CACHE_B.exists():
        z = np.load(CACHE_B)
        F2, B2 = z["F2"], z["B2"]
        rid2, k2, fg2, frac2 = z["rid2"], z["k2"], z["fg2"], z["frac2"]
        log("passB cache hit", F2.shape)
    else:
        ids01 = split[0] + split[1]
        chunks = [ids01[i::NCHUNK] for i in range(NCHUNK)]
        chunks = [c for c in chunks if c]
        Fa, Ba, Mt = [None] * len(chunks), [None] * len(chunks), [None] * len(chunks)
        with ProcessPoolExecutor(WORKERS, initializer=_init_fuse, initargs=(meta, rev)) as ex:
            for j, (f, b, m) in enumerate(ex.map(work_fuse, chunks)):
                Fa[j], Ba[j], Mt[j] = f, b, m
                log(f"  passB chunk{j+1}/{len(chunks)} {time.time()-t0:.0f}s")
        F2 = np.concatenate(Fa, 0)
        B2 = np.concatenate(Ba, 0)
        meta2 = [x for j in range(len(chunks)) for x in Mt[j]]
        rid2 = np.asarray([m[0] for m in meta2])
        k2 = np.asarray([m[1] for m in meta2])
        fg2 = np.asarray([m[2] for m in meta2], np.int64)
        frac2 = np.asarray([m[3] for m in meta2], np.float64)
        np.savez(CACHE_B, F2=F2, B2=B2, rid2=rid2, k2=k2, fg2=fg2, frac2=frac2)
    assert F2.shape[0] == 2000 and F2.shape[1] == len(W_LIST), F2.shape

    grid = {}
    for wi, wv in enumerate(W_LIST):
        Fl, Bl = F2[:, wi, :], B2[:, wi, :]
        grid[float(wv)] = {float(t): float(per_image(Fl, Bl, fg2, t)[0].mean()) for t in F_THRS}
    bw, bt = max(((wv, t) for wv in grid for t in grid[wv]), key=lambda p: grid[p[0]][p[1]])
    bw, bt = float(bw), float(bt)
    bscore = float(grid[bw][bt])
    base_score = float(grid[BASE_W][BASE_T])
    log("fusion best", bw, bt, bscore, "baseline", base_score)

    per_fold_fusion = {}
    for k in range(2):
        sel = k2 == k
        per_fold_fusion[k] = {
            "n": int(sel.sum()),
            "best_score": float(pw(F2[sel], B2[sel], fg2[sel], bw, bt)[0].mean()),
            "baseline_score": float(pw(F2[sel], B2[sel], fg2[sel], BASE_W, BASE_T)[0].mean()),
        }

    sc_b, dc_b, io_b, rc_b, _i_b, pr_b, fg_b = pw(F2, B2, fg2, bw, bt)
    fus_buckets_best = bucket_table(sc_b, dc_b, io_b, rc_b, pr_b, fg_b, frac2)
    sc_0, dc_0, io_0, rc_0, _i_0, pr_0, fg_0 = pw(F2, B2, fg2, BASE_W, BASE_T)
    fus_buckets_base = bucket_table(sc_0, dc_0, io_0, rc_0, pr_0, fg_0, frac2)
    sc_g, dc_g, io_g, rc_g, _i_g, pr_g, fg_g = per_image(F_all, B_all, fg_all, g_best_thr)
    g_buckets = bucket_table(sc_g, dc_g, io_g, rc_g, pr_g, fg_g, frac_all)
    g_merged = {"n": int(len(fg_all)), "thr": g_best_thr,
                "official_score": float(sc_g.mean()), "dice": float(dc_g.mean()),
                "iou": float(io_g.mean()), "recall": float(rc_g.mean()),
                "scores_by_thr": {float(t): s for t, s in zip(G_THRS, sc_all)},
                "buckets": g_buckets}

    runtime = round(time.time() - t0, 1)
    report = {"stage": 2, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "metric": "official_score = mean(0.7*IoU + 0.3*Recall); dice reported separately",
              "hist_bins": 101, "runtime_s": runtime,
              "reproduces_calibration": {"expected": 0.9632430093739187, "obtained": bscore,
                                         "abs_diff": abs(bscore - 0.9632430093739187)},
              "global1024": {"per_fold": g_per_fold, "merged_5fold": g_merged,
                             "thresholds": [float(t) for t in G_THRS]},
              "fusion_f01": {"weights": [float(w) for w in W_LIST],
                             "thresholds": [float(t) for t in F_THRS],
                             "grid": {str(k): {str(t): v for t, v in d.items()} for k, d in grid.items()},
                             "best": {"w_trufor": bw, "threshold": bt, "official_score": bscore},
                             "baseline_w040_thr041": {"official_score": base_score},
                             "gain_vs_baseline": bscore - base_score,
                             "per_fold": per_fold_fusion,
                             "buckets_best": fus_buckets_best,
                             "buckets_baseline": fus_buckets_base},
              "empty_gt_note": "folds_phash5 train GT has 0 empty masks; empty bucket n=0, FP count 0"}
    (OUTD / "oof_full5000_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Stage 2 - full-5000 streaming OOF report", "",
          f"Generated {report['generated']} | runtime {runtime}s | 101-bin exact histograms", "",
          "Metric: **official_score = mean(0.7*IoU + 0.3*Recall)** - the competition metric behind the",
          "validated 0.96324 calibration. Dice (2I/(P+G)) is reported in the bucket tables too.", "",
          "## 0. Reproduction check", "",
          f"Full-2000 OOF grid optimum on folds 0-1: **{bscore:.16f}** vs validated calibration "
          f"**0.9632430093739187** (abs diff {abs(bscore-0.9632430093739187):.2e}).", "",
          "## 1. Global1024 full per-fold OOF (1000 imgs/fold)", "",
          "| fold | n | best thr | best official_score |", "|---|---:|---:|---:|"]
    for k in range(5):
        d = g_per_fold[k]
        md.append(f"| {k} | {d['n']} | {d['best_thr']:.2f} | {d['best_score']:.5f} |")
    md += ["", "## 2. Global1024 merged 5-fold full OOF (5000 imgs)", "",
           f"Best thr = **{g_best_thr:.2f}**, official_score = **{g_best:.5f}**, "
           f"Dice = {g_merged['dice']:.5f}, IoU = {g_merged['iou']:.5f}", "",
           "| thr | official_score |", "|---:|---:|"]
    for t, s in zip(G_THRS, sc_all):
        md.append(f"| {t:.2f} | {s:.5f} |")
    md += ["", "## 3. TruFor v2 + Global1024 exact 2D grid, folds 0-1 (2000 imgs, full OOF)", "",
           f"Best: **w_trufor={bw:.2f}, thr={bt:.2f} -> {bscore:.5f}**  ",
           f"baseline (0.40 / 0.41) -> {base_score:.5f}, delta **{bscore-base_score:+.6f}**", "",
           "| w_trufor \\ thr | " + " | ".join(f"{t:.2f}" for t in F_THRS) + " |",
           "|---|" + "---:|" * len(F_THRS)]
    for wv in W_LIST:
        md.append(f"| {wv:.2f} | " + " | ".join(f"{grid[float(wv)][float(t)]:.5f}" for t in F_THRS) + " |")
    md += ["", "| fold | n | best-param | baseline 0.40/0.41 |", "|---|---:|---:|---:|"]
    for k in range(2):
        d = per_fold_fusion[k]
        md.append(f"| {k} | {d['n']} | {d['best_score']:.5f} | {d['baseline_score']:.5f} |")

    def btab(tab):
        out = ["| bucket | n | official_score | dice | iou | recall | empty-GT FP |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for b in BUCKETS:
            d = tab[b]
            if d["n"] == 0:
                out.append(f"| {b} | 0 | - | - | - | - | 0 |")
            else:
                out.append(f"| {b} | {d['n']} | {d['official_score']:.5f} | {d['dice']:.5f} | "
                           f"{d['iou']:.5f} | {d['recall']:.5f} | {d['empty_gt_false_positives']} |")
        return out

    md += ["", f"## 4. Bucket table - fusion folds 0-1, BEST params (w={bw:.2f}, thr={bt:.2f})", ""] + btab(fus_buckets_best)
    md += ["", "## 5. Bucket table - fusion folds 0-1, BASELINE (w=0.40, thr=0.41)", ""] + btab(fus_buckets_base)
    md += ["", f"## 6. Bucket table - Global1024 merged 5-fold full OOF (thr={g_best_thr:.2f})", ""] + btab(g_buckets)
    md += ["", "Bucket edges on GT area fraction: empty=0, tiny<1%, small 1-5%, medium 5-20%, large >20%.",
           "The train GT (folds_phash5) contains no empty masks, so the empty bucket is structurally n=0.", ""]
    (OUTD / "oof_full5000_report.md").write_text("\n".join(md), encoding="utf-8")
    log("report written", runtime, "s")

    need = (abs(bw - BASE_W) > 1e-9 or abs(bt - BASE_T) > 1e-9) and (bscore - base_score >= 0.0005)
    summary = {"need_extra_csv": bool(need), "best": [bw, bt, bscore],
               "baseline": [BASE_W, BASE_T, base_score],
               "gain": bscore - base_score}
    if need:
        out_csv = ROOT / f"outputs/sub_v2_decoupled_g5_t2_w{int(round(bw*100)):03d}_thr{int(round(bt*100)):03d}.csv"
        test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
        test["ID"] = test["ID"].str.zfill(6)
        test_ids = test.ID.tolist()
        hwT = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
        from metrics_and_loss import rle_encode
        rows = []
        for i, rid in enumerate(test_ids, 1):
            t = np.mean([np.load(TC[k] / f"{rid}.npy").astype(np.float32) for k in range(2)], 0)
            g = np.mean([np.load(GC[k] / f"{rid}.npy").astype(np.float32) for k in range(5)], 0)
            p = np.float32(bw) * t + np.float32(1.0 - bw) * g
            rows.append((rid, rle_encode((p > np.float32(bt)).astype(np.uint8))))
            if i % 100 == 0:
                log(f"  csv {i}/500 {time.time()-t0:.0f}s")
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["ID", "Predicted"])
            wr.writerows(rows)

        def dec(rle, h, w):
            out = np.zeros(h * w, np.uint8)
            s = str(rle).strip()
            if s:
                tk = s.split()
                st = np.asarray(tk[0::2], np.int64) - 1
                ln = np.asarray(tk[1::2], np.int64)
                for a, b in zip(st.tolist(), (st + ln).tolist()):
                    out[a:b] = 1
            return out.reshape((h, w), order="F")

        df = pd.read_csv(out_csv, dtype={"ID": str}, keep_default_na=False)
        ref = pd.read_csv(CAL, dtype={"ID": str}, keep_default_na=False)
        refm = {r.ID: r.Predicted for r in ref.itertuples(index=False)}
        empty = 0
        areas, dices = [], []
        for r in df.itertuples(index=False):
            h, w = hwT[str(r.ID)]
            m = dec(r.Predicted, h, w)
            mr = dec(refm[str(r.ID)], h, w)
            ms, rs = int(m.sum()), int(mr.sum())
            it = int((m & mr).sum())
            empty += int(ms == 0)
            areas.append(float(m.mean()))
            dices.append(1.0 if ms + rs == 0 else 2.0 * it / (ms + rs))
        raw = out_csv.read_bytes()
        val = {"file": out_csv.name, "bytes": len(raw), "MB": round(len(raw) / 1e6, 3),
               "lines": raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1), "rows": len(df),
               "empty_images": int(empty), "mean_mask_area": float(np.mean(areas)),
               "mean_dice_vs_calibrated": float(np.mean(dices)),
               "id_order_ok": df.ID.tolist() == test_ids}
        summary["extra_csv"] = val
        log("extra csv", json.dumps(val))
    (OUTD / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("ALL DONE")


if __name__ == "__main__":
    main()
