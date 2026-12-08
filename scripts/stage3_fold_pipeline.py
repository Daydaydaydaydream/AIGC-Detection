"""Stage 3 per-fold pipeline: train TruFor v2 -> full OOF inference -> test inference -> report.

Reproduces the Fold 0/1 pipeline exactly:
  python train_iml_native.py --fold F --crop_size 640 --epochs 25 --batch_size 2
      --grad_accum 8 --patches_per_image 1 --split_csv splits/folds_phash5.csv
      --output_dir outputs/phase5_v2/trufor_v2_1to1/foldF
  python scripts/infer_trufor_v2_fold.py --fold F      (4-view TTA, tile 640, overlap 0.33)
Other hyperparameters are script defaults (seed 42, lr 1e-5/3e-5/1.5e-4, AdamW,
bf16 autocast, Noiseprint++ frozen 2 epochs then unfrozen, EMA 0.999).
"""
from __future__ import annotations
import os, sys, json, time, subprocess, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.insert(0, r"D:/projects/AIGC_Detection_Project")
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"D:/projects/AIGC_Detection_Project")
PY = sys.executable
OUTD = ROOT / "outputs" / "phase5_v2"
GX = {k: OUTD / f"global1024_seg/fold{k}/oof" for k in range(5)}
TC = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(5)}
NBINS = 201
W_FUSE, T_FUSE = 0.40, 0.41
BUCKETS = ["empty", "tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"]


def log(*a):
    print(*a, flush=True)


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


def hist(p, gt):
    bins = np.clip((p * NBINS).astype(np.int32), 0, NBINS)
    return (np.bincount(bins[gt], minlength=NBINS + 1)[:NBINS + 1],
            np.bincount(bins[~gt], minlength=NBINS + 1)[:NBINS + 1])


def img_metrics(F, B, fg, thr):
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
                  "recall": float(rec[sel].mean()), "gt_area_frac_mean": float(frac[sel].mean())}
    return out


def run(cmd, logfile):
    log("RUN:", " ".join(str(c) for c in cmd))
    t0 = time.time()
    with open(logfile, "a", encoding="utf-8", errors="replace") as f:
        f.write("\n=== " + time.strftime("%Y-%m-%d %H:%M:%S") + " CMD: " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        rc = subprocess.call([str(c) for c in cmd], cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    log(f"  rc={rc} elapsed={time.time()-t0:.0f}s")
    return rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--skip_infer", action="store_true")
    ap.add_argument("--dry_suffix", default="")
    a = ap.parse_args()
    k = a.fold
    t_start = time.time()
    out_dir = OUTD / f"trufor_v2_1to1/fold{k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_log = out_dir / "train.log"
    sfx = a.dry_suffix
    rep = {"stage": 3, "fold": k, "config": {
        "train_script": "train_iml_native.py", "infer_script": "scripts/infer_trufor_v2_fold.py",
        "fold": k, "crop_size": 640, "epochs": 25, "batch_size": 2, "grad_accum": 8,
        "patches_per_image": 1, "seed": 42, "split_csv": "splits/folds_phash5.csv",
        "precision": "bf16 autocast", "optimizer": "AdamW betas(0.9,0.999)",
        "lr": {"noiseprint": 1e-5, "encoder": 3e-5, "head": 1.5e-4},
        "scheduler": "cosine, 1-epoch warmup", "ema_decay": 0.999,
        "noiseprint_frozen_epochs": 2,
        "loss": "MetricAlignedSegLoss bce0.4/tversky0.6, lovasz0.25 from ep3",
        "tta": "4 views none/hflip/rot180/vflip", "tile": 640, "tile_overlap": 0.33,
        "calibration": "threshold search on full OOF"}}

    if not a.skip_train:
        rc, dt = run([PY, "train_iml_native.py", "--fold", str(k), "--crop_size", "640",
                      "--epochs", "25", "--batch_size", "2", "--grad_accum", "8",
                      "--patches_per_image", "1", "--split_csv", "splits/folds_phash5.csv",
                      "--output_dir", f"outputs/phase5_v2/trufor_v2_1to1/fold{k}"], train_log)
        rep["train_seconds"] = round(dt, 1)
        if rc != 0:
            rep["error"] = f"training failed rc={rc}"
            (OUTD / f"stage3_fold{k}_report{sfx}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            log("TRAIN FAILED")
            sys.exit(1)
    import torch
    ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    rep["best_epoch"] = int(ck.get("best_epoch", -1))
    rep["val_subset_score"] = float(ck.get("best_score", -1))
    rep["ckpt_crop_size"] = int(ck.get("crop_size", -1))
    log("fold", k, "best_epoch", rep["best_epoch"], "val_subset", rep["val_subset_score"])

    if not a.skip_infer:
        rc, dt = run([PY, "scripts/infer_trufor_v2_fold.py", "--fold", str(k)], train_log)
        rep["infer_seconds"] = round(dt, 1)
        if rc != 0:
            rep["error"] = f"inference failed rc={rc}"
            (OUTD / f"stage3_fold{k}_report{sfx}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            log("INFER FAILED")
            sys.exit(1)

    import dataset as D
    from metrics_and_loss import rle_decode
    T = {k2: OUTD / f"trufor_v2_1to1/fold{k2}/oof" for k2 in range(5)}
    split = pd.read_csv(ROOT / "splits/folds_phash5.csv", dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6)
    ids = split.loc[split.fold == k, "ID"].tolist()
    meta = D.meta_lookup(D.load_train_meta())
    Ft, Bt, Fg, Bg, Ffu, Bfu, fg, frac = [], [], [], [], [], [], [], []
    for i, rid in enumerate(ids, 1):
        t = np.load(T[k] / f"{rid}.npy").astype(np.float32)
        g = np.load(GX[k] / f"{rid}.npy").astype(np.float32)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        x = hist(t, gt); Ft.append(x[0]); Bt.append(x[1])
        x = hist(g, gt); Fg.append(x[0]); Bg.append(x[1])
        p = np.float32(W_FUSE) * t + np.float32(1.0 - W_FUSE) * g
        x = hist(p, gt); Ffu.append(x[0]); Bfu.append(x[1])
        fg.append(int(gt.sum()))
        frac.append(float(gt.mean()))
        if i % 200 == 0:
            log(f"  oof eval {i}/{len(ids)}")
    Ft, Bt = np.asarray(Ft, np.int32), np.asarray(Bt, np.int32)
    Fg, Bg = np.asarray(Fg, np.int32), np.asarray(Bg, np.int32)
    Ffu, Bfu = np.asarray(Ffu, np.int32), np.asarray(Bfu, np.int32)
    fg = np.asarray(fg, np.int64)
    frac = np.asarray(frac, np.float64)

    thrs = np.round(np.arange(0.10, 0.9001, 0.005), 3)

    def best_thr(F, B):
        sc = [float(img_metrics(F, B, fg, t)[0].mean()) for t in thrs]
        j = int(np.argmax(sc))
        return float(thrs[j]), float(sc[j])

    tb, ts = best_thr(Ft, Bt)
    gb, gs = best_thr(Fg, Bg)
    sc_t, dc_t, io_t, rc_t, pr_t, _ = img_metrics(Ft, Bt, fg, tb)
    sc_g, dc_g, io_g, rc_g, pr_g, _ = img_metrics(Fg, Bg, fg, gb)
    sc_f, dc_f, io_f, rc_f, pr_f, _ = img_metrics(Ffu, Bfu, fg, T_FUSE)
    rep["oof_single_trufor"] = {"best_thr": tb, "official_score": float(sc_t.mean()),
                                "dice": float(dc_t.mean()), "iou": float(io_t.mean()),
                                "recall": float(rc_t.mean()),
                                "buckets": btab(sc_t, dc_t, io_t, rc_t, pr_t, fg, frac)}
    rep["oof_global_only"] = {"best_thr": gb, "official_score": float(sc_g.mean()),
                              "dice": float(dc_g.mean()), "iou": float(io_g.mean()),
                              "recall": float(rc_g.mean()),
                              "buckets": btab(sc_g, dc_g, io_g, rc_g, pr_g, fg, frac)}
    rep["oof_fusion_w040_thr041"] = {"official_score": float(sc_f.mean()),
                                     "dice": float(dc_f.mean()), "iou": float(io_f.mean()),
                                     "recall": float(rc_f.mean()),
                                     "buckets": btab(sc_f, dc_f, io_f, rc_f, pr_f, fg, frac)}
    rep["fusion_gain_vs_trufor"] = float(sc_f.mean()) - ts
    rep["fusion_gain_vs_global"] = float(sc_f.mean()) - gs
    rep["bucket_gain_vs_trufor"] = {}
    rep["bucket_gain_vs_global"] = {}
    for b in BUCKETS:
        fb = rep["oof_fusion_w040_thr041"]["buckets"][b]
        if fb["n"] == 0:
            continue
        rep["bucket_gain_vs_trufor"][b] = fb["official_score"] - rep["oof_single_trufor"]["buckets"][b]["official_score"]
        rep["bucket_gain_vs_global"][b] = fb["official_score"] - rep["oof_global_only"]["buckets"][b]["official_score"]
    log("fold", k, "trufor", ts, "global", gs, "fusion", float(sc_f.mean()))

    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    tids = test.ID.tolist()
    refs = [x for x in (0, 1) if x != k and len(list(TC[x].glob("*.npy"))) == 500]
    cnt = 0.0
    s1 = 0.0
    s2 = 0.0
    pos = 0.0
    nser = 1 + len(refs)
    csum = np.zeros(nser)
    csq = np.zeros(nser)
    cross = np.zeros((nser, nser))
    ns = 0
    for rid in tids:
        p = np.load(TC[k] / f"{rid}.npy").astype(np.float64)
        cnt += p.size
        s1 += p.sum()
        s2 += (p * p).sum()
        pos += np.count_nonzero(p > 0.5)
        arrs = [p.astype(np.float32)]
        for x in refs:
            arrs.append(np.load(TC[x] / f"{rid}.npy").astype(np.float32))
        idx = np.random.default_rng(int(rid) * 7919 + 13).choice(p.size, min(4000, p.size), replace=False)
        v = np.stack([z.ravel()[idx] for z in arrs]).astype(np.float64)
        csum += v.sum(1)
        csq += (v * v).sum(1)
        cross += v @ v.T
        ns += v.shape[1]
    m = s1 / cnt
    stats = {"mean": float(m), "std": float(np.sqrt(max(s2 / cnt - m * m, 0.0))),
             "frac_gt_05": float(pos / cnt)}
    names = [f"trufor{k}"] + [f"trufor{x}" for x in refs]
    corr = {}
    for i in range(nser):
        for j in range(i + 1, nser):
            cov = cross[i, j] / ns - (csum[i] / ns) * (csum[j] / ns)
            va = csq[i] / ns - (csum[i] / ns) ** 2
            vb = csq[j] / ns - (csum[j] / ns) ** 2
            corr[f"{names[i]}~{names[j]}"] = float(cov / np.sqrt(max(va, 1e-30) * max(vb, 1e-30)))
    rep["test_prob_stats"] = stats
    rep["test_prob_corr_vs_folds01"] = corr
    om = out_dir / "oof_metrics.json"
    rep["oof_metrics_json"] = json.loads(om.read_text()) if om.exists() else None
    rep["runtime_seconds"] = round(time.time() - t_start, 1)
    rep["oof_files"] = len(list(T[k].glob("*.npy")))
    rep["test_cache_files"] = len(list(TC[k].glob("*.npy")))
    (OUTD / f"stage3_fold{k}_report{sfx}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    md = [f"# Stage 3 - TruFor v2 Fold {k}", "",
          f"best_epoch={rep['best_epoch']} val_subset={rep['val_subset_score']:.5f} "
          f"train={rep.get('train_seconds')}s infer={rep.get('infer_seconds')}s", "",
          "| quantity | value |", "|---|---|",
          f"| TruFor-only OOF (best thr {tb:.3f}) | {ts:.5f} |",
          f"| TruFor-only Dice / IoU | {dc_t.mean():.5f} / {io_t.mean():.5f} |",
          f"| Global-only OOF (best thr {gb:.3f}) | {gs:.5f} |",
          f"| Fusion (w=0.40, thr=0.41) OOF | {sc_f.mean():.5f} |",
          f"| Fusion Dice / IoU | {dc_f.mean():.5f} / {io_f.mean():.5f} |",
          f"| gain vs TruFor-only | {rep['fusion_gain_vs_trufor']:+.5f} |",
          f"| gain vs Global-only | {rep['fusion_gain_vs_global']:+.5f} |", "",
          "## Buckets (fusion w=0.40 / thr=0.41)", "",
          "| bucket | n | official_score | Dice | IoU | d vs TruFor | d vs Global |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for bb in BUCKETS:
        d = rep["oof_fusion_w040_thr041"]["buckets"][bb]
        if d["n"] == 0:
            md.append(f"| {bb} | 0 | - | - | - | - | - |")
            continue
        md.append(f"| {bb} | {d['n']} | {d['official_score']:.5f} | {d['dice']:.5f} | {d['iou']:.5f} | "
                  f"{rep['bucket_gain_vs_trufor'].get(bb, 0):+.5f} | {rep['bucket_gain_vs_global'].get(bb, 0):+.5f} |")
    md += ["", "## Test probability statistics (float64, 500 images)", "",
           f"mean={stats['mean']:.6f} std={stats['std']:.6f} frac>0.5={stats['frac_gt_05']:.6f}", "",
           "| correlation pair | Pearson |", "|---|---:|"]
    for kk, vv in corr.items():
        md.append(f"| {kk} | {vv:.6f} |")
    (OUTD / f"stage3_fold{k}_report{sfx}.md").write_text("\n".join(md), encoding="utf-8")
    log("FOLD", k, "REPORT DONE")


if __name__ == "__main__":
    main()
