"""Stage 3 final: 5-fold full OOF joint grid + fine threshold scan + safety margin + CSV export.

Streaming histogram reduction (1000 bins => 0.001 threshold resolution), so the
fine 0.005 threshold scan is free once the per-image histograms exist.
Score convention: official_score = mean(0.7*IoU + 0.3*Recall); Dice reported too.
"""
from __future__ import annotations
import os, sys, json, csv, time, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, r"D:/projects/AIGC_Detection_Project")
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(r"D:/projects/AIGC_Detection_Project")
OUTD = ROOT / "outputs" / "phase5_v2"
GC = {k: ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}" for k in range(5)}
CAL = ROOT / "outputs/sub_v2_folds0to1_fusion_calibrated.csv"
NBINS = 1000
BUCKETS = ["empty", "tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"]
W_GRID = np.round(np.arange(0.32, 0.4801, 0.02), 2)
T_GRID = np.round(np.arange(0.36, 0.4801, 0.01), 2)
WORKERS = 8
NCHUNK = 40

_META = None
_IDS = None
_WLIST = None


def _init(meta, ids, wlist):
    global _META, _IDS, _WLIST
    _META, _IDS, _WLIST = meta, ids, wlist


def bucket_of(f):
    if f <= 0.0:
        return "empty"
    if f < 0.01:
        return "tiny_lt1"
    if f < 0.05:
        return "small_1to5"
    if f < 0.20:
        return "medium_5to20"
    return "large_gt20"


def _hist(p, gt):
    b = np.clip((p * NBINS).astype(np.int32), 0, NBINS)
    return (np.bincount(b[gt], minlength=NBINS + 1)[:NBINS + 1],
            np.bincount(b[~gt], minlength=NBINS + 1)[:NBINS + 1])


def work(chunk):
    from metrics_and_loss import rle_decode
    from pathlib import Path as P
    GXT = {k: P(r"D:/projects/AIGC_Detection_Project") / f"outputs/phase5_v2/global1024_seg/fold{k}/oof" for k in range(5)}
    TXT = {k: P(r"D:/projects/AIGC_Detection_Project") / f"outputs/phase5_v2/trufor_v2_1to1/fold{k}/oof" for k in range(5)}
    Ft, Bt, Fg, Bg = [], [], [], []
    Fw = np.zeros((len(chunk), len(_WLIST), NBINS + 1), np.int32)
    Bw = np.zeros_like(Fw)
    meta = []
    for i, (rid, k) in enumerate(chunk):
        t = np.load(TXT[k] / f"{rid}.npy").astype(np.float32)
        g = np.load(GXT[k] / f"{rid}.npy").astype(np.float32)
        h, w, ann = _META[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        ft, bt_ = _hist(t, gt); Ft.append(ft); Bt.append(bt_)
        fg_, bg_ = _hist(g, gt); Fg.append(fg_); Bg.append(bg_)
        for wi, wv in enumerate(_WLIST):
            p = np.float32(wv) * t + np.float32(1.0 - wv) * g
            f, b = _hist(p, gt)
            Fw[i, wi] = f; Bw[i, wi] = b
        meta.append((rid, k, int(gt.sum()), float(gt.mean())))
    return (np.asarray(Ft, np.int32), np.asarray(Bt, np.int32),
            np.asarray(Fg, np.int32), np.asarray(Bg, np.int32), Fw, Bw, meta)


def im(F, B, fg, thr):
    idx = int(round(thr * NBINS))
    inter = F[:, idx:].sum(1).astype(np.float64)
    pred = inter + B[:, idx:].sum(1).astype(np.float64)
    fg = fg.astype(np.float64)
    union = pred + fg - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1.0), 1.0)
    rec = np.where(fg == 0, 1.0, inter / np.maximum(fg, 1.0))
    score = 0.7 * iou + 0.3 * rec
    both = pred + fg
    dice = np.where(both == 0, 1.0, 2.0 * inter / np.maximum(both, 1.0))
    return score, dice, iou, rec, pred, fg


def btab(score, dice, iou, rec, pred, fg, frac):
    names = np.asarray([bucket_of(f) for f in frac])
    out = {}
    for b in BUCKETS:
        sel = np.ones(len(frac), bool) if b == "all" else (names == b)
        if sel.sum() == 0:
            out[b] = {"n": 0}
            continue
        out[b] = {"n": int(sel.sum()), "official_score": float(score[sel].mean()),
                  "dice": float(dice[sel].mean()), "iou": float(iou[sel].mean()),
                  "recall": float(rec[sel].mean()),
                  "gt_area_frac_mean": float(frac[sel].mean()),
                  "empty_gt_false_positives": int(((fg == 0) & (pred > 0))[sel].sum())}
    return out


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--skip_csv", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    t0 = time.time()
    split = pd.read_csv(ROOT / "splits/folds_phash5.csv", dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6)
    import dataset as D
    meta = D.meta_lookup(D.load_train_meta())
    work_items = []
    for k in folds:
        for rid in split.loc[split.fold == k, "ID"].tolist():
            work_items.append((rid, k))
    log("n images", len(work_items), "folds", folds)
    for k in folds:
        assert len(list((OUTD / f"trufor_v2_1to1/fold{k}/oof").glob("*.npy"))) == 1000, k

    chunks = [work_items[i::NCHUNK] for i in range(NCHUNK)]
    chunks = [c for c in chunks if c]
    Fa, Ba, Fga, Bga, Fwa, Bwa, Ma = [], [], [], [], [], [], []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(meta, None, W_GRID)) as ex:
        for j, (ft, bt_, fg_, bg_, fw, bw, m) in enumerate(ex.map(work, chunks)):
            Fa.append(ft); Ba.append(bt_); Fga.append(fg_); Bga.append(bg_)
            Fwa.append(fw); Bwa.append(bw); Ma.extend(m)
            log(f"  chunk {j+1}/{len(chunks)} {time.time()-t0:.0f}s")
    Ft = np.concatenate(Fa); Bt = np.concatenate(Ba)
    Fg = np.concatenate(Fga); Bg = np.concatenate(Bga)
    Fw = np.concatenate(Fwa); Bw = np.concatenate(Bwa)
    rid = np.asarray([m[0] for m in Ma]); kk = np.asarray([m[1] for m in Ma])
    fg = np.asarray([m[2] for m in Ma], np.int64); frac = np.asarray([m[3] for m in Ma], np.float64)
    del Fa, Ba, Fga, Bga, Fwa, Bwa, Ma
    log("histograms built", Fw.shape, f"{time.time()-t0:.0f}s")
    np.savez_compressed(OUTD / f"_stage3_oof_hist{a.tag}.npz", Ft=Ft, Bt=Bt, Fg=Fg, Bg=Bg,
                        Fw=Fw, Bw=Bw, rid=rid, kk=kk, fg=fg, frac=frac, wgrid=W_GRID)

    # coarse joint grid
    grid = {}
    for wi, wv in enumerate(W_GRID):
        grid[float(wv)] = {float(t): float(im(Fw[:, wi, :], Bw[:, wi, :], fg, t)[0].mean()) for t in T_GRID}
    bw, bt = max(((wv, t) for wv in grid for t in grid[wv]), key=lambda p: grid[p[0]][p[1]])
    bw, bt = float(bw), float(bt)
    bscore = float(grid[bw][bt])
    log("coarse best", bw, bt, bscore)
    ts_t = [float(im(Ft, Bt, fg, t)[0].mean()) for t in T_GRID]
    gs_g = [float(im(Fg, Bg, fg, t)[0].mean()) for t in T_GRID]
    trufor_only = {"best_thr": float(T_GRID[int(np.argmax(ts_t))]), "best_score": float(max(ts_t))}
    global_only = {"best_thr": float(T_GRID[int(np.argmax(gs_g))]), "best_score": float(max(gs_g))}
    log("trufor-only", trufor_only, "global-only", global_only)

    # fine threshold scan around best w (0.001 resolution available)
    wi_b = int(np.argmin(np.abs(W_GRID - bw)))
    fine_thrs = np.round(np.arange(bw - 0.025, bw + 0.0501, 0.005), 3)
    fine = {float(t): float(im(Fw[:, wi_b, :], Bw[:, wi_b, :], fg, t)[0].mean()) for t in fine_thrs}
    fine_best_t = max(fine, key=lambda t: fine[t])
    fine_best = fine[fine_best_t]
    # 提交阈值策略(2026-12-08 修正):
    #   主提交阈值只在 w+0.005(峰点) 与 w+0.010(已验证稳健点) 两档之间评估并输出对比,
    #   不再自动右移到 +0.015/+0.020/+0.025/+0.030, 避免过度保守白丢分数。
    #   主提交固定用 w+0.010(两折验证过的稳健点)。
    margin = {}
    for dt in (0.005, 0.010):
        t = round(bw + dt, 3)
        margin[f"w+{dt:.3f}"] = {"thr": t, "delta_thr_minus_w": dt,
                                 "official_score": fine.get(t, float(im(Fw[:, wi_b, :], Bw[:, wi_b, :], fg, t)[0].mean()))}
    candidate_thrs = [round(bw + 0.005, 3), round(bw + 0.010, 3)]
    final_thr = round(bw + 0.010, 3)
    assert final_thr in candidate_thrs, (final_thr, candidate_thrs)
    log("fine best", fine_best_t, fine_best, "submit candidates", candidate_thrs,
        "margin", json.dumps(margin))

    # per-fold at chosen final config
    sc_f, dc_f, io_f, rc_f, pr_f, fg_f = im(Fw[:, wi_b, :], Bw[:, wi_b, :], fg, final_thr)
    per_fold = {}
    for k in folds:
        sel = kk == k
        per_fold[k] = {"n": int(sel.sum()), "official_score": float(sc_f[sel].mean()),
                       "dice": float(dc_f[sel].mean())}
    buckets = btab(sc_f, dc_f, io_f, rc_f, pr_f, fg_f, frac)

    # CSV
    out_csv = ROOT / f"outputs/sub_v2_5fold_full_fusion{a.tag}.csv"
    val = {"skipped": True}
    if not a.skip_csv:
        test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
        test["ID"] = test["ID"].str.zfill(6)
        tids = test.ID.tolist()
        hwT = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
        from metrics_and_loss import rle_encode
        TCS = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(5)}
        rows = []
        for i, tid in enumerate(tids, 1):
            t = np.mean([np.load(TCS[k] / f"{tid}.npy").astype(np.float32) for k in folds], 0)
            g = np.mean([np.load(GC[k] / f"{tid}.npy").astype(np.float32) for k in folds], 0)
            p = np.float32(bw) * t + np.float32(1.0 - bw) * g
            rows.append((tid, rle_encode((p > np.float32(final_thr)).astype(np.uint8))))
            if i % 100 == 0:
                log(f"  csv {i}/500 {time.time()-t0:.0f}s")
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["ID", "Predicted"]); wr.writerows(rows)

        def dec(rle, h, w):
            out = np.zeros(h * w, np.uint8)
            s = str(rle).strip()
            if s:
                tk = s.split()
                st = np.asarray(tk[0::2], np.int64) - 1
                ln = np.asarray(tk[1::2], np.int64)
                assert (st >= 0).all() and (ln > 0).all() and (st + ln <= h * w).all()
                for aa, bb in zip(st.tolist(), (st + ln).tolist()):
                    out[aa:bb] = 1
            return out.reshape((h, w), order="F")

        df = pd.read_csv(out_csv, dtype={"ID": str}, keep_default_na=False)
        ref = pd.read_csv(CAL, dtype={"ID": str}, keep_default_na=False)
        refm = {r.ID: r.Predicted for r in ref.itertuples(index=False)}
        empty = 0
        areas, dices, ious = [], [], []
        for r in df.itertuples(index=False):
            h, w = hwT[str(r.ID)]
            m = dec(r.Predicted, h, w)
            mr = dec(refm[str(r.ID)], h, w)
            ms, rs = int(m.sum()), int(mr.sum())
            it = int((m & mr).sum())
            empty += int(ms == 0)
            areas.append(float(m.mean()))
            dices.append(1.0 if ms + rs == 0 else 2.0 * it / (ms + rs))
            ious.append(1.0 if ms + rs - it == 0 else it / (ms + rs - it))
        raw = out_csv.read_bytes()
        val = {"file": out_csv.name, "bytes": len(raw), "MB": round(len(raw) / 1e6, 3),
               "lines": raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1),
               "rows": len(df), "empty_images": int(empty),
               "mean_mask_area": float(np.mean(areas)),
               "mean_dice_vs_calibrated": float(np.mean(dices)),
               "mean_iou_vs_calibrated": float(np.mean(ious)),
               "id_order_ok": df.ID.tolist() == tids}
        assert val["lines"] == 501 and val["rows"] == 500 and val["id_order_ok"]
    log("CSV", json.dumps(val))

    report = {"stage": 3, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "folds": folds,
              "n_oof_images": int(len(fg)), "hist_bins": NBINS,
              "metric": "official_score = mean(0.7*IoU + 0.3*Recall)",
              "coarse_grid": {"weights": [float(w) for w in W_GRID],
                              "thresholds": [float(t) for t in T_GRID],
                              "grid": {str(k): {str(t): v for t, v in d.items()} for k, d in grid.items()},
                              "best": {"w_trufor": bw, "threshold": bt, "official_score": bscore}},
              "fine_scan": {"w": bw, "scores": {str(t): v for t, v in fine.items()},
                            "best_thr": fine_best_t, "best_score": fine_best},
              "threshold_policy": {
                  "rule": "主提交阈值只在 w+0.005(峰点) 与 w+0.010(稳健点) 两档评估, 固定选 w+0.010; 不再右移 +0.015/+0.020",
                  "candidates": candidate_thrs, "selected": final_thr},
              "safety_margin": margin,
              "trufor_only": trufor_only, "global_only": global_only,
              "final": {"w_trufor": bw, "threshold": final_thr,
                        "official_score": float(sc_f.mean()), "dice": float(dc_f.mean()),
                        "iou": float(io_f.mean()), "recall": float(rc_f.mean()),
                        "per_fold": per_fold, "buckets": buckets},
              "csv": val, "runtime_s": round(time.time() - t0, 1)}
    (OUTD / f"5fold_full_fusion_summary{a.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Stage 3 - TruFor v2 5-fold full fusion", "",
          f"folds={folds} n_oof={len(fg)} bins={NBINS} runtime={report['runtime_s']}s", "",
          "## Coarse joint grid (w x thr) on full OOF", "",
          f"Best: **w={bw:.2f}, thr={bt:.2f} -> {bscore:.5f}**", "",
          "| w \\ thr | " + " | ".join(f"{t:.2f}" for t in T_GRID) + " |",
          "|---|" + "---:|" * len(T_GRID)]
    for wv in W_GRID:
        md.append(f"| {wv:.2f} | " + " | ".join(f"{grid[float(wv)][float(t)]:.5f}" for t in T_GRID) + " |")
    md += ["", "## Fine threshold scan at best w (0.005 steps)", "",
           "| thr | thr-w | official_score |", "|---:|---:|---:|"]
    for t in sorted(fine):
        md.append(f"| {t:.3f} | {t-bw:+.3f} | {fine[t]:.5f} |")
    md += ["", "## 提交阈值两档对比 (w+0.005 峰点 vs w+0.010 已验证稳健点)", "",
           "主提交固定取 w+0.010; 不再自动右移到 +0.015/+0.020/+0.025/+0.030, 避免过度保守白丢分数。", "",
           "| point | thr | thr-w | official_score | d vs fine best |", "|---|---:|---:|---:|---:|"]
    for key, d in margin.items():
        md.append(f"| {key} | {d['thr']:.3f} | {d['delta_thr_minus_w']:.3f} | "
                  f"{d['official_score']:.5f} | {d['official_score']-fine_best:+.5f} |")
    md += ["", "## Reference", "",
           f"- TruFor-only 5-fold OOF best: {trufor_only['best_score']:.5f} @ thr {trufor_only['best_thr']:.2f}",
           f"- Global-only 5-fold OOF best: {global_only['best_score']:.5f} @ thr {global_only['best_thr']:.2f}",
           f"- Fusion final: {sc_f.mean():.5f} @ w={bw:.2f}, thr={final_thr:.3f}", "",
           "| fold | n | official_score | Dice |", "|---|---:|---:|---:|"]
    for k in folds:
        d = per_fold[k]
        md.append(f"| {k} | {d['n']} | {d['official_score']:.5f} | {d['dice']:.5f} |")
    md += ["", "## Full-OOF bucket table (final config)", "",
           "| bucket | n | official_score | Dice | IoU | Recall | empty-GT FP |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for b in BUCKETS:
        d = buckets[b]
        if d["n"] == 0:
            md.append(f"| {b} | 0 | - | - | - | - | 0 |")
        else:
            md.append(f"| {b} | {d['n']} | {d['official_score']:.5f} | {d['dice']:.5f} | "
                      f"{d['iou']:.5f} | {d['recall']:.5f} | {d['empty_gt_false_positives']} |")
    md += ["", "## CSV validation", "", "| check | value |", "|---|---|"] + \
          [f"| {k2} | {v2} |" for k2, v2 in val.items()]
    (OUTD / f"summary_5fold_full{a.tag}.md").write_text("\n".join(md), encoding="utf-8")
    log("ALL DONE")


if __name__ == "__main__":
    main()
