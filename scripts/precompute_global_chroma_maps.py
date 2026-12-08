"""Precompute 4-channel 1024 forensic chroma maps for all train/test images (CPU)."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, time
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dataset as D

OUT = ROOT / "outputs/forensic_cache/global1024_chroma_png"
OUT.mkdir(parents=True, exist_ok=True)
SIZE = 1024


def fit1024(x, interp=cv2.INTER_AREA):
    h, w = x.shape[:2]
    s = SIZE / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    y = cv2.resize(x, (nw, nh), interpolation=interp)
    top = (SIZE - nh) // 2; left = (SIZE - nw) // 2
    return cv2.copyMakeBorder(y, top, SIZE - nh - top, left, SIZE - nw - left,
                              cv2.BORDER_REFLECT_101)


def process(args):
    rid, path, out = args
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return rid, False
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    small = cv2.resize(np.dstack([cr, cb]), (max(1, bgr.shape[1] // 2), max(1, bgr.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    c420 = cv2.GaussianBlur(np.abs(np.dstack([cr, cb]) - up).mean(axis=2).astype(np.float32), (5, 5), 0)
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    hf = np.mean([np.abs(cv2.filter2D(ch, cv2.CV_32F, lap)) for ch in (cr, cb)], axis=0).astype(np.float32)
    k = 15
    m = cv2.boxFilter(hf, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(hf * hf, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)
    hfstd = np.sqrt(np.maximum(m2 - m * m, 0)).astype(np.float32)
    med = float(np.median(hf)); q1, q3 = np.percentile(hf, [25, 75]); iqr = max(float(q3 - q1), 1e-4)
    z = np.clip((hf - med) / iqr, -4.0, 10.0)
    z8 = ((z + 4.0) / 14.0 * 255.0).clip(0, 255).astype(np.uint8)
    ch1 = (fit1024(c420) * 255.0 / max(1e-6, float(c420.max()))).clip(0, 255).astype(np.uint8)
    ch2 = (fit1024(hfstd) * 255.0 / max(1e-6, float(hfstd.max()))).clip(0, 255).astype(np.uint8)
    # max-like channel: nearest up/area mixing to preserve peaks
    ch3 = fit1024(cv2.dilate(hfstd, np.ones((3, 3), np.uint8)), cv2.INTER_NEAREST)
    ch3 = (ch3 * 255.0 / max(1e-6, float(ch3.max()))).clip(0, 255).astype(np.uint8)
    ch4 = fit1024(z8)
    out_img = np.dstack([ch1, ch2, ch3, ch4])
    cv2.imwrite(str(out), out_img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    return rid, True


def main():
    paths = D.dataset_paths()
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str}); test["ID"] = test["ID"].str.zfill(6)
    split = pd.read_csv(ROOT / "splits/folds.csv", dtype={"ID": str}); split["ID"] = split["ID"].str.zfill(6)
    tasks = []
    for rid in split.ID:
        out = OUT / f"{rid}.png"
        if not out.exists(): tasks.append((rid, paths["train_images"] / f"{rid}.webp", out))
    for rid in test.ID:
        out = OUT / f"{rid}.png"
        if not out.exists(): tasks.append((rid, paths["test_images"] / f"{rid}.webp", out))
    print("tasks", len(tasks), flush=True)
    if not tasks:
        return
    t0 = time.time()
    with Pool(processes=min(8, os.cpu_count() or 4)) as pool:
        for i, (rid, ok) in enumerate(pool.imap_unordered(process, tasks, chunksize=4), 1):
            if i % 250 == 0:
                print(f"{i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    print("done", len(list(OUT.glob("*.png"))), "png", time.time()-t0, flush=True)


if __name__ == "__main__":
    main()
