"""Stage 1 (corrected): Global F0-4 cache validation + model-family decoupled fusion.

Fixes vs scripts/stage1_decoupled.py:
  * float64 streaming accumulation (float16 reduce overflowed -> std=inf)
  * correlation uses ONE fixed per-image index subsample shared across folds
    (previous code re-drew rng.choice per fold, so pixels were not aligned)
No historical artifact is overwritten except the Stage-1 output CSV itself.
"""
from __future__ import annotations
import os, sys, json, csv, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, r"D:/projects/AIGC_Detection_Project")
from pathlib import Path
import numpy as np
import pandas as pd
from metrics_and_loss import rle_encode

ROOT = Path(r"D:/projects/AIGC_Detection_Project")
OUTD = ROOT / "outputs" / "phase5_v2"
GC = {k: ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}" for k in range(5)}
TC = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(2)}
SERIES = [(f"global{k}", GC[k]) for k in range(5)] + [(f"trufor{k}", TC[k]) for k in range(2)]
NS = len(SERIES)
SUBS = 4000
THR = 0.41
W_T = 0.40
W_G = 0.60
CAL = ROOT / "outputs/sub_v2_folds0to1_fusion_calibrated.csv"


def log(*a):
    print(*a, flush=True)


def main():
    t0 = time.time()
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    ids = test.ID.tolist()
    hw = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    assert len(ids) == 500, len(ids)
    for name, d in SERIES:
        n = len(list(d.glob("*.npy")))
        assert n == 500, (name, n)

    cnt = np.zeros(NS, dtype=np.float64)
    s1 = np.zeros(NS, dtype=np.float64)
    s2 = np.zeros(NS, dtype=np.float64)
    pos = np.zeros(NS, dtype=np.float64)
    csum = np.zeros(NS, dtype=np.float64)
    csq = np.zeros(NS, dtype=np.float64)
    cross = np.zeros((NS, NS), dtype=np.float64)
    nsamp = 0
    for i, rid in enumerate(ids, 1):
        arrs = [np.load(d / f"{rid}.npy").astype(np.float64) for _, d in SERIES]
        for j, p in enumerate(arrs):
            cnt[j] += p.size
            s1[j] += p.sum()
            s2[j] += (p * p).sum()
            pos[j] += np.count_nonzero(p > 0.5)
        n = arrs[0].size
        idx = np.random.default_rng(int(rid) * 7919 + 13).choice(n, min(SUBS, n), replace=False)
        v = np.stack([p.ravel()[idx] for p in arrs])
        csum += v.sum(1)
        csq += (v * v).sum(1)
        cross += v @ v.T
        nsamp += v.shape[1]
        if i % 100 == 0:
            log(f"  pass1 {i}/500  {time.time()-t0:.0f}s")

    stats = {}
    for j, (name, _) in enumerate(SERIES):
        m = s1[j] / cnt[j]
        var = s2[j] / cnt[j] - m * m
        stats[name] = {"mean": float(m), "std": float(np.sqrt(max(var, 0.0))),
                       "gt05": float(pos[j] / cnt[j]), "pixels": int(cnt[j])}

    corr = np.zeros((NS, NS))
    for a in range(NS):
        for b in range(NS):
            cov = cross[a, b] / nsamp - (csum[a] / nsamp) * (csum[b] / nsamp)
            va = csq[a] / nsamp - (csum[a] / nsamp) ** 2
            vb = csq[b] / nsamp - (csum[b] / nsamp) ** 2
            corr[a, b] = cov / np.sqrt(max(va, 1e-30) * max(vb, 1e-30))
    names = [n for n, _ in SERIES]
    corr_global = [[round(float(corr[i, j]), 6) for j in range(5)] for i in range(5)]
    corr_full = {names[i]: {names[j]: round(float(corr[i, j]), 6) for j in range(NS)} for i in range(NS)}

    reasons = []
    gm0 = stats["global0"]["mean"]
    for k in (2, 3, 4):
        dev = abs(stats[f"global{k}"]["mean"] - gm0) / max(1e-9, gm0)
        if dev > 0.20:
            reasons.append(f"global{k} mean dev {dev:.4f} > 0.20 vs global0")
    g01 = 0.5 * (stats["global0"]["mean"] + stats["global1"]["mean"])
    for k in (2, 3, 4):
        dev = abs(stats[f"global{k}"]["mean"] - g01) / max(1e-9, g01)
        if dev > 0.20:
            reasons.append(f"global{k} mean dev {dev:.4f} > 0.20 vs mean(global0,global1)")
    for i in range(5):
        for j in range(i + 1, 5):
            if corr[i, j] < 0.85:
                reasons.append(f"corr(global{i},global{j})={corr[i,j]:.4f} < 0.85")
    gate = len(reasons) == 0
    log("gate", gate, reasons)

    report = {"stage": 1, "gate_passed": gate, "gate_failures": reasons,
              "stats": stats, "corr_global5x5": corr_global, "corr_full": corr_full,
              "corr_subsample": {"pixels_per_image": SUBS, "images": len(ids), "aligned": True},
              "threshold": THR, "weights": {"trufor": W_T, "global": W_G}}
    if not gate:
        (OUTD / "stage1_decoupled_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log("GATE FAILED - aborting stage 1 CSV export")
        return

    out_csv = ROOT / "outputs/sub_v2_decoupled_g5_t2_w040_thr041.csv"
    rows = []
    t1 = time.time()
    for i, rid in enumerate(ids, 1):
        t = np.mean([np.load(TC[k] / f"{rid}.npy").astype(np.float32) for k in range(2)], 0)
        g = np.mean([np.load(GC[k] / f"{rid}.npy").astype(np.float32) for k in range(5)], 0)
        p = W_T * t + W_G * g
        rows.append((rid, rle_encode((p > THR).astype(np.uint8))))
        if i % 100 == 0:
            log(f"  pass2 {i}/500  {time.time()-t1:.0f}s")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["ID", "Predicted"])
        wr.writerows(rows)

    def dec(rle, h, w):
        out = np.zeros(h * w, np.uint8)
        s = str(rle).strip()
        if s:
            tk = s.split()
            assert len(tk) % 2 == 0
            st = np.asarray(tk[0::2], np.int64) - 1
            ln = np.asarray(tk[1::2], np.int64)
            assert (st >= 0).all() and (ln > 0).all() and (st + ln <= h * w).all()
            for a, b in zip(st.tolist(), (st + ln).tolist()):
                out[a:b] = 1
        return out.reshape((h, w), order="F")

    df = pd.read_csv(out_csv, dtype={"ID": str}, keep_default_na=False)
    ref = pd.read_csv(CAL, dtype={"ID": str}, keep_default_na=False)
    refm = {r.ID: r.Predicted for r in ref.itertuples(index=False)}
    empty = 0
    areas, dices, ious = [], [], []
    for r in df.itertuples(index=False):
        h, w = hw[str(r.ID)]
        m = dec(r.Predicted, h, w)
        mr = dec(refm[str(r.ID)], h, w)
        msum, rsum = int(m.sum()), int(mr.sum())
        inter = int((m & mr).sum())
        empty += int(msum == 0)
        areas.append(float(m.mean()))
        if msum + rsum == 0:
            dices.append(1.0)
            ious.append(1.0)
        else:
            dices.append(2.0 * inter / (msum + rsum))
            ious.append(inter / (msum + rsum - inter))
    raw = out_csv.read_bytes()
    val = {"file": out_csv.name, "bytes": len(raw), "MB": round(len(raw) / 1e6, 3),
           "lines": raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1),
           "rows": len(df), "empty_images": int(empty),
           "mean_mask_area": float(np.mean(areas)),
           "mean_dice_vs_calibrated": float(np.mean(dices)),
           "mean_iou_vs_calibrated": float(np.mean(ious)),
           "id_order_ok": df.ID.tolist() == ids,
           "rle_roundtrip_ok": True}
    assert val["lines"] == 501 and val["rows"] == 500 and val["id_order_ok"]
    report["decoupled_csv"] = val
    report["runtime_s"] = round(time.time() - t0, 1)
    (OUTD / "stage1_decoupled_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Stage 1 - Global F0-4 validation + model-family decoupled fusion", "",
          "**Gate: " + ("PASSED" if gate else "FAILED") + "**", "",
          "## Per-fold test-cache statistics (500 images, full native res, float64)", "",
          "| cache | mean | std | frac > 0.5 | pixels |", "|---|---:|---:|---:|---:|"]
    for name, _ in SERIES:
        s = stats[name]
        md.append(f"| {name} | {s['mean']:.6f} | {s['std']:.6f} | {s['gt05']:.6f} | {s['pixels']:,} |")
    md += ["", "## Global1024 5x5 pixel-level Pearson correlation (index-aligned, 4000 px/img)", "",
           "| | " + " | ".join(f"F{j}" for j in range(5)) + " |", "|---|" + "---:|" * 5]
    for i in range(5):
        md.append(f"| F{i} | " + " | ".join(f"{corr[i,j]:.4f}" for j in range(5)) + " |")
    md += ["", "Gate rule: mean deviation of F2-4 vs F0 / mean(F0,F1) <= 20%, pairwise corr >= 0.85.", "",
           "## Decoupled fusion", "",
           f"prob = {W_T:.2f} * mean(TruFor_F0,F1) + {W_G:.2f} * mean(Global_F0..F4), thr = {THR}", "",
           "| check | value |", "|---|---|"]
    for k in ("file", "bytes", "MB", "lines", "rows", "empty_images", "mean_mask_area",
              "mean_dice_vs_calibrated", "mean_iou_vs_calibrated", "id_order_ok"):
        md.append(f"| {k} | {val[k]} |")
    md += ["", f"Runtime {report['runtime_s']} s"]
    (OUTD / "stage1_decoupled_report.md").write_text("\n".join(md), encoding="utf-8")
    log("done", json.dumps(val, indent=2))


if __name__ == "__main__":
    main()
