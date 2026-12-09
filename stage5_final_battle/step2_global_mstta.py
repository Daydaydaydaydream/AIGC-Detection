"""Step 2: free multi-scale TTA health check for the existing Global1024 SegFormer-B4.

The shipped inference script scripts/infer_global1024_v2.py already does D4 (8-view)
flip TTA at 1024 only. This script adds a 1280 pass and averages it with the already
cached 1024 probabilities (no retraining, no overwrite of any historical cache).

Modes
  --mode fold2   : regenerate only the missing 1024 chroma maps for the Fold 2
                   validation split, run the 1280 pass, evaluate the fusion with the
                   frozen recipe (0.4*TruFor + 0.6*Global @ 0.41) and the local
                   re-tuned optimum. Gate: net gain >= +0.0008.
  --mode extend  : (only after the gate) add 1280 OOF for F0,F1,F3,F4 and 1280 test
                   caches for all 5 folds, then export sub_stage5_step2_global_mstta.csv.
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENDPOINT"] = os.environ["HF_ENDPOINT"]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

CHROMA = C.OUTPUTS / "forensic_cache" / "global1024_chroma_png"
MS_DIR = C.BATTLE / "global1280"
SIZES = (1024, 1280)


def fit_size(img, size, interp):
    import cv2
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    y = cv2.resize(img, (nw, nh), interpolation=interp)
    top = (size - nh) // 2
    left = (size - nw) // 2
    return cv2.copyMakeBorder(y, top, size - nh - top, left, size - nw - left,
                              cv2.BORDER_REFLECT_101), (top, left, nh, nw)


def make_chroma_one(rid, img_path):
    """Same 4-channel chroma/high-pass map as scripts/precompute_global_chroma_maps.py."""
    import cv2
    if (CHROMA / (rid + ".png")).exists():
        return True
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return False
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    small = cv2.resize(np.dstack([cr, cb]),
                       (max(1, bgr.shape[1] // 2), max(1, bgr.shape[0] // 2)),
                       interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    c420 = cv2.GaussianBlur(np.abs(np.dstack([cr, cb]) - up).mean(axis=2).astype(np.float32),
                            (5, 5), 0)
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    hf = np.mean([np.abs(cv2.filter2D(ch, cv2.CV_32F, lap)) for ch in (cr, cb)], axis=0).astype(np.float32)
    k = 15
    m = cv2.boxFilter(hf, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(hf * hf, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    hfstd = np.sqrt(np.maximum(m2 - m * m, 0)).astype(np.float32)
    med = float(np.median(hf))
    q1, q3 = np.percentile(hf, [25, 75])
    iqr = max(float(q3 - q1), 1e-4)
    z = np.clip((hf - med) / iqr, -4.0, 10.0)
    z8 = ((z + 4.0) / 14.0 * 255.0).clip(0, 255).astype(np.uint8)
    ch1 = (fit_size(c420, 1024, cv2.INTER_AREA)[0] * 255.0 / max(1e-6, float(c420.max()))).clip(0, 255).astype(np.uint8)
    ch2 = (fit_size(hfstd, 1024, cv2.INTER_AREA)[0] * 255.0 / max(1e-6, float(hfstd.max()))).clip(0, 255).astype(np.uint8)
    ch3 = fit_size(cv2.dilate(hfstd, np.ones((3, 3), np.uint8)), 1024, cv2.INTER_NEAREST)[0]
    ch3 = (ch3 * 255.0 / max(1e-6, float(ch3.max()))).clip(0, 255).astype(np.uint8)
    ch4 = fit_size(z8, 1024, cv2.INTER_AREA)[0]
    CHROMA.mkdir(parents=True, exist_ok=True)
    import cv2 as cv
    cv.imwrite(str(CHROMA / (rid + ".png")), np.dstack([ch1, ch2, ch3, ch4]),
               [int(cv.IMWRITE_PNG_COMPRESSION), 3])
    return True


def load_model(fold):
    import torch
    from train_global1024_v2 import Global7
    ck = torch.load(C.OUTPUTS / ("phase5_v2/global1024_seg/fold%d/best.pt" % fold),
                    map_location="cpu", weights_only=False)
    m = Global7()
    m.load_state_dict(ck["model"])
    m = m.cuda().eval()
    return m


def predict_scale(model, rgb, rid, size, mean, std, views=4):
    import cv2
    import torch
    rgb_s, box = fit_size(rgb, size, cv2.INTER_AREA)
    f = cv2.imread(str(CHROMA / (rid + ".png")), cv2.IMREAD_UNCHANGED)
    if f.shape[:2] != (size, size):
        f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
    x = np.concatenate([((rgb_s.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1),
                        (f.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)], 0)
    x = torch.from_numpy(x)[None].float().cuda()
    acc = 0.0
    n = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for k in (range(4) if views >= 8 else range(2)):
            for flip in (False, True):
                xv = torch.rot90(x, k * (1 if views >= 8 else 2), dims=(2, 3))
                if flip:
                    xv = torch.flip(xv, [3])
                p = torch.sigmoid(model(xv).float())
                if flip:
                    p = torch.flip(p, [3])
                p = torch.rot90(p, -(k * (1 if views >= 8 else 2)), dims=(2, 3))
                acc = acc + p
                n += 1
    p = (acc / n)[0, 0].float().cpu().numpy()
    top, left, nh, nw = box
    p = p[top:top + nh, left:left + nw]
    return cv2.resize(p, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float16)


def run_1280(ids, img_dir, out_dir, fold, mean, std, views=4):
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(fold)
    t0 = time.time()
    for i, rid in enumerate(ids, 1):
        dst = out_dir / (rid + ".npy")
        if dst.exists():
            continue
        bgr = cv2.imread(str(Path(img_dir) / (rid + ".webp")))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        p = predict_scale(model, rgb, rid, 1280, mean, std, views=views)
        np.save(dst, p)
        if i % 10 == 0:
            C.log("  1280 fold%d %d/%d %.0fs" % (fold, i, len(ids), time.time() - t0))
    del model
    C.free_gpu()
    return time.time() - t0


def eval_scales(fold, ids, meta, w=0.4):
    """Streaming histogram evaluation: 1024-only vs 1024+1280 average."""
    from metrics_and_loss import rle_decode
    thr_grid = np.round(np.arange(0.38, 0.4601, 0.005), 3)
    H1 = np.zeros((len(ids), C.NBINS + 1), np.int64)
    Hm = np.zeros((len(ids), C.NBINS + 1), np.int64)
    H1g = np.zeros((len(ids), C.NBINS + 1), np.int64)
    Hmg = np.zeros((len(ids), C.NBINS + 1), np.int64)
    fg = np.zeros(len(ids), np.int64)
    for i, rid in enumerate(ids):
        g = np.load(C.G_OOF[fold] / (rid + ".npy")).astype(np.float32)
        g2 = np.load(MS_DIR / ("oof_fold%d" % fold) / (rid + ".npy")).astype(np.float32)
        t = np.load(C.T_OOF[fold] / (rid + ".npy")).astype(np.float32)
        h, w0, ann = meta[rid]
        gt = rle_decode(ann, (h, w0)).astype(bool)
        p1 = w * t + (1.0 - w) * g
        pm = w * t + (1.0 - w) * (0.5 * g + 0.5 * g2)
        i1 = np.clip((p1 * C.NBINS).astype(np.int32), 0, C.NBINS).ravel()
        im = np.clip((pm * C.NBINS).astype(np.int32), 0, C.NBINS).ravel()
        gtm = gt.ravel()
        H1[i] = np.bincount(i1, minlength=C.NBINS + 1)
        Hm[i] = np.bincount(im, minlength=C.NBINS + 1)
        H1g[i] = np.bincount(i1[gtm], minlength=C.NBINS + 1)
        Hmg[i] = np.bincount(im[gtm], minlength=C.NBINS + 1)
        fg[i] = int(gt.sum())
        if (i + 1) % 100 == 0:
            C.log("  eval %d/%d" % (i + 1, len(ids)))
    s1 = {float(th): C.score_at_thr(H1g, H1, fg, float(th))[0] for th in thr_grid}
    sm = {float(th): C.score_at_thr(Hmg, Hm, fg, float(th))[0] for th in thr_grid}
    best_m = max(sm.items(), key=lambda kv: kv[1])
    return {"baseline_1024_at_041": s1.get(0.41, s1.get(0.410)),
            "ms_at_041": sm.get(0.41, sm.get(0.410)),
            "gain_at_041": sm.get(0.41, sm.get(0.410)) - s1.get(0.41, s1.get(0.410)),
            "ms_best": [best_m[1], best_m[0]],
            "thr_scan_1024": s1, "thr_scan": sm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fold2", "extend", "eval"], default="fold2")
    ap.add_argument("--fold", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--views", type=int, default=4, choices=[4, 8])
    a = ap.parse_args()
    import dataset as D
    split = C.load_split()
    meta = C.meta_lookup(C.load_meta())
    paths = D.dataset_paths()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    C.MS_DIR = MS_DIR

    if a.mode == "eval":
        ids = split.loc[split.fold == a.fold, "ID"].tolist()
        ev = eval_scales(a.fold, ids, meta)
        passed = bool(ev["gain_at_041"] >= 0.0008)
        res = {"mode": "fold2", "fold": a.fold, "n": len(ids),
               "baseline_1024_at_041": ev["baseline_1024_at_041"],
               "ms_at_041": ev["ms_at_041"], "gain_at_041": ev["gain_at_041"],
               "ms_best": ev["ms_best"], "thr_scan": ev["thr_scan"],
               "thr_scan_1024": ev["thr_scan_1024"], "passed": passed}
        C.save_json(C.BATTLE / "step2_fold2_eval.json", res)
        C.log("STEP2(eval) baseline %.5f -> ms %.5f gain %+.5f passed=%s" %
              (ev["baseline_1024_at_041"], ev["ms_at_041"], ev["gain_at_041"], passed))
        C.update_state(step2={"status": "fold2_done", "gain": ev["gain_at_041"],
                              "passed": passed})
        return

    if a.mode == "fold2":
        ids = split.loc[split.fold == a.fold, "ID"].tolist()
        if a.limit:
            ids = ids[:a.limit]
        C.log("STEP 2 fold2 health check: %d images" % len(ids))
        t0 = time.time()
        for i, rid in enumerate(ids, 1):
            make_chroma_one(rid, paths["train_images"] / (rid + ".webp"))
            if i % 100 == 0:
                C.log("  chroma %d/%d %.0fs" % (i, len(ids), time.time() - t0))
        C.log("chroma ready %.0fs" % (time.time() - t0))
        sec = run_1280(ids, paths["train_images"], MS_DIR / ("oof_fold%d" % a.fold),
                       a.fold, mean, std, views=a.views)
        C.log("1280 inference %.0fs" % sec)
        ev = eval_scales(a.fold, ids, meta)
        base1024 = ev["baseline_1024_at_041"]
        base = ev["ms_at_041"]
        gain = ev["gain_at_041"]
        passed = bool(gain >= 0.0008)
        res = {"mode": "fold2", "fold": a.fold, "n": len(ids),
               "baseline_1024_at_041": base1024,
               "ms_at_041": base, "gain_at_041": gain,
               "ms_best": ev["ms_best"], "thr_scan": ev["thr_scan"],
               "thr_scan_1024": ev["thr_scan_1024"],
               "passed": passed, "runtime_s": round(time.time() - t0, 1)}
        C.save_json(C.BATTLE / "step2_fold2_eval.json", res)
        C.log("STEP2 fold2 baseline %.5f -> ms %.5f gain %+.5f best %s passed=%s" %
              (base1024, base, gain, ev["ms_best"], passed))
        C.update_state(step2={"status": "fold2_done", "gain": gain, "passed": passed,
                              "baseline": base1024, "ms": base})
        C.render_dashboard([{"stage": "Step2 multi-scale TTA", "status":
                             "PASS" if passed else "FAIL", "metric":
                             "fold2 %.5f (%+.5f)" % (base, gain), "note": "1024+1280"}])
        return

    # ------------------------- extend -------------------------------------
    ev = C.load_json(C.BATTLE / "step2_fold2_eval.json", {}) or {}
    if not ev.get("passed"):
        C.log("STEP2 extend refused: fold2 gate not passed")
        return
    t0 = time.time()
    test = C.load_test_ids()
    tids = test.ID.tolist()
    # chroma for all train + test (skips the 1000 already done)
    all_ids = split.ID.tolist() + tids
    for i, rid in enumerate(all_ids, 1):
        img = paths["train_images"] / (rid + ".webp")
        if not img.exists():
            img = paths["test_images"] / (rid + ".webp")
        make_chroma_one(rid, img)
        if i % 200 == 0:
            C.log("  chroma %d/%d %.0fs" % (i, len(all_ids), time.time() - t0))
    for k in range(5):
        ids = split.loc[split.fold == k, "ID"].tolist()
        out = MS_DIR / ("oof_fold%d" % k)
        done = len(list(out.glob("*.npy"))) if out.exists() else 0
        if done >= len(ids):
            C.log("fold%d 1280 OOF already complete" % k)
            continue
        run_1280(ids, paths["train_images"], out, k, mean, std, views=a.views)
        C.free_gpu()
    for k in range(5):
        out = MS_DIR / ("test_fold%d" % k)
        run_1280(tids, paths["test_images"], out, k, mean, std, views=a.views)
        C.free_gpu()

    # export: 0.4*TruFor + 0.6*(mean of 1024/1280 Global) over 5 folds, thr 0.41
    from metrics_and_loss import rle_encode
    rows = []
    for i, tid in enumerate(tids, 1):
        g = []
        for k in range(5):
            g.append(np.load(C.G_TEST[k] / (tid + ".npy")).astype(np.float32))
            g.append(np.load(MS_DIR / ("test_fold%d" % k) / (tid + ".npy")).astype(np.float32))
        g = np.mean(g, 0)
        t = np.mean([np.load(C.T_TEST[k] / (tid + ".npy")).astype(np.float32) for k in range(4)], 0)
        p = 0.4 * t + 0.6 * g
        rows.append((tid, rle_encode((p > np.float32(0.41)).astype(np.uint8))))
        if i % 100 == 0:
            C.log("  csv %d/500" % i)
    out_csv = C.OUTPUTS / "sub_stage5_step2_global_mstta.csv"
    C.write_submission(rows, out_csv)
    val = C.validate_submission(out_csv, C.OUTPUTS / "sub_stage4_m1_g5_t4_raw.csv")
    C.log("STEP2 CSV %s" % json.dumps(val))
    C.save_json(C.BATTLE / "step2_extend.json", {"csv": val, "runtime_s": round(time.time() - t0, 1)})
    C.update_state(step2={"status": "extended", "csv": str(out_csv), "csv_val": val})
    C.render_dashboard([{"stage": "Step2 multi-scale TTA", "status": "DONE",
                         "metric": "exported", "note": out_csv.name}])


if __name__ == "__main__":
    main()