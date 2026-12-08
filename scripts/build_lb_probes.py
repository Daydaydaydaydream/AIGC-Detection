"""CPU-only LB probe builder from outputs/test_prob_cache and Phase-2 OOF."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from metrics_and_loss import rle_encode, rle_decode
import dataset as D

CACHE = PROJECT_ROOT / "outputs/test_prob_cache"
PROBES = PROJECT_ROOT / "outputs/probes"; PROBES.mkdir(parents=True, exist_ok=True)
AUDIT = PROJECT_ROOT / "outputs/audit_cv_lb_gap"; AUDIT.mkdir(parents=True, exist_ok=True)
W_CONV, W_SEG, THR = 0.4, 0.6, 0.45
QS = [1, 5, 10, 15, 25, 50, 75, 90]
BINS = [0.45, 0.55, 0.65, 0.75, 0.85, 1.0001]


def load_test():
    sub = pd.read_csv(PROJECT_ROOT / "outputs/sub_round1_ensemble.csv", dtype={"ID": str}, keep_default_na=False)
    test = pd.read_csv(PROJECT_ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    ids = [str(x) for x in test.ID]
    hw = {str(r.ID).zfill(6): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    return ids, hw, sub


def tprob(rid, arch):
    return np.load(CACHE / f"{arch}_mean" / f"{rid}.npy").astype(np.float32)


def stats_one(p):
    flat = p.ravel(); k = min(100, flat.size)
    top = np.partition(flat, flat.size - k)[-k:]
    return float(flat.max()), float(np.percentile(flat, 99)), float(top.mean())


def quantiles(vals):
    return {f"p{q:02d}": round(float(np.percentile(vals, q)), 6) for q in QS}


def iou_masks(a, b):
    union = int((a | b).sum()); inter = int((a & b).sum())
    return 1.0 if union == 0 else inter / union


def load_oof():
    split = pd.read_csv(PROJECT_ROOT / "splits/folds.csv", dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6); split = split[split.fold.isin([0, 1])]
    meta = D.meta_lookup(D.load_train_meta())
    rows = []
    for rid, fold in zip(split.ID, split.fold):
        h, w, ann = meta[rid]
        rows.append((rid, fold, h, w))
    return rows


def plot_hist(test_max, oof_max):
    bins = np.linspace(0, 1, 51)
    h1, _ = np.histogram(oof_max, bins=bins); h2, _ = np.histogram(test_max, bins=bins)
    h1 = h1 / max(1, len(oof_max)); h2 = h2 / max(1, len(test_max))
    W, H, pad = 900, 420, 50
    img = np.full((H, W, 3), 255, np.uint8)
    cv2.rectangle(img, (pad, pad), (W - 20, H - 60), (0, 0, 0), 1)
    n = len(h1); bw = (W - pad - 20) / n
    for i in range(n):
        x = int(pad + i * bw)
        y1 = int((H - 60) - h1[i] / max(h1.max(), 1e-9) * (H - 110))
        y2 = int((H - 60) - h2[i] / max(h2.max(), 1e-9) * (H - 110))
        cv2.rectangle(img, (x, y1), (x + int(bw * 0.45), H - 60), (0, 0, 255), -1)
        cv2.rectangle(img, (x + int(bw * 0.5), y2), (x + int(bw * 0.95), H - 60), (255, 0, 0), -1)
    cv2.putText(img, "OOF (red) vs Test (blue) max_prob histogram", (pad, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "0", (pad, H - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "1", (W - 25, H - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(AUDIT / "test_vs_oof_maxprob_dist.png"), img)


def main():
    ids, hw, sub = load_test()
    sub_map = {str(r.ID): str(r.Predicted) for r in sub.itertuples(index=False)}
    test_max, test_p99, test_top, test_iou = [], [], [], []
    fused_max = {}
    for rid in ids:
        c = tprob(rid, "convnext"); s = tprob(rid, "segformer")
        f = W_CONV * c + W_SEG * s
        a, b, d = stats_one(f); test_max.append(a); test_p99.append(b); test_top.append(d)
        test_iou.append(iou_masks(c > THR, s > THR))
        fused_max[rid] = a
    test_max = np.asarray(test_max); test_p99 = np.asarray(test_p99); test_top = np.asarray(test_top)
    # OOF streaming
    oof_max, oof_p99, oof_top, oof_iou = [], [], [], []
    for rid, fold, h, w in load_oof():
        pc = np.load(PROJECT_ROOT / f"outputs/convnext_base_fold{fold}/oof/{rid}.npy").astype(np.float32)
        ps = np.load(PROJECT_ROOT / f"outputs/segformer_b4_fold{fold}/oof/{rid}.npy").astype(np.float32)
        f = W_CONV * pc + W_SEG * ps
        a, b, d = stats_one(f); oof_max.append(a); oof_p99.append(b); oof_top.append(d)
        oof_iou.append(iou_masks(pc > THR, ps > THR))
    oof_max = np.asarray(oof_max); oof_p99 = np.asarray(oof_p99); oof_top = np.asarray(oof_top)
    # cache vs submission
    diff_pixels = 0; diff_rows = 0; total_pixels = 0
    for rid in ids:
        c = tprob(rid, "convnext"); s = tprob(rid, "segformer")
        pred = (W_CONV * c + W_SEG * s) > THR
        enc = rle_encode(pred.astype(np.uint8))
        if enc != sub_map.get(rid, ""):
            diff_rows += 1
            ref = rle_decode(sub_map.get(rid, ""), hw[rid][0], hw[rid][1]).astype(bool)
            diff_pixels += int(np.logical_xor(pred, ref).sum())
        total_pixels += pred.size
    cache_check = {"rows": len(ids), "rle_rows_different": diff_rows,
                   "pixel_diff_ratio": float(diff_pixels / max(1, total_pixels))}
    def bins(v):
        return {f"[{BINS[i]:.2f},{BINS[i+1]:.2f})": int(((v >= BINS[i]) & (v < BINS[i+1])).sum()) for i in range(len(BINS)-1)}
    dist = {
        "test": {"n": len(ids), "max_prob": quantiles(test_max), "p99_prob": quantiles(test_p99),
                 "top100px_mean_prob": quantiles(test_top), "max_bins": bins(test_max)},
        "oof": {"n": len(oof_max), "max_prob": quantiles(oof_max), "p99_prob": quantiles(oof_p99),
                "top100px_mean_prob": quantiles(oof_top), "max_bins": bins(oof_max)},
    }
    plot_hist(test_max, oof_max)
    cross = {"test": {**quantiles(np.asarray(test_iou)), "mean": float(np.mean(test_iou))},
             "oof": {**quantiles(np.asarray(oof_iou)), "mean": float(np.mean(oof_iou))}}
    taus = [0.55, 0.60, 0.65, 0.70]
    tau_table = [{"tau_empty": t, "empty": int(sum(1 for rid in ids if fused_max[rid] < t)),
                  "empty_rate": float(sum(1 for rid in ids if fused_max[rid] < t) / len(ids))} for t in taus]
    chosen = min(taus, key=lambda t: abs(sum(1 for rid in ids if fused_max[rid] < t) / len(ids) - 0.10))
    hh, edges = np.histogram(test_max, bins=np.linspace(0.45, 0.75, 31))
    valley_tau = float((edges[int(np.argmin(hh))] + edges[int(np.argmin(hh)) + 1]) / 2)
    # probes: stream rows
    files = {}
    def write(name, make_mask):
        rows = []; empty = 0; areas = []; ok = True
        for rid in ids:
            c = tprob(rid, "convnext"); s = tprob(rid, "segformer")
            m = make_mask(rid, c, s)
            rows.append({"ID": rid, "Predicted": rle_encode(m.astype(np.uint8))})
            empty += int(m.sum() == 0); areas.append(float(m.mean()))
        df = pd.DataFrame(rows); path = PROBES / name; df.to_csv(path, index=False)
        for r in df.itertuples(index=False):
            h, w = hw[str(r.ID)]
            try:
                mm = rle_decode(r.Predicted, (h, w))
            except Exception:
                ok = False
        files[name] = {"path": str(path), "rows": len(df), "decode_ok": ok,
                       "empty": int(empty), "empty_rate": float(empty / len(ids)),
                       "mean_area": float(np.mean(areas)), "p50_area": float(np.percentile(areas, 50))}
    write("sub_probe1_empty_gate.csv",
          lambda rid, c, s: np.zeros(c.shape, np.uint8) if fused_max[rid] < chosen
          else ((W_CONV * c + W_SEG * s) > THR).astype(np.uint8))
    write("sub_probe2_segformer_only.csv", lambda rid, c, s: (s > THR).astype(np.uint8))
    write("sub_probe2b_thr_shift.csv", lambda rid, c, s: ((W_CONV * c + W_SEG * s) > 0.55).astype(np.uint8))
    summary = {"cache_check": cache_check, "distribution": dist, "cross_arch_consistency": cross,
               "tau_table": tau_table, "tau_empty_chosen": chosen, "tau_valley": valley_tau,
               "probes": files}
    (AUDIT / "lb_probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# LB probes (CPU)", "", "## Cache consistency", json.dumps(cache_check, indent=2), "",
             "## max_prob quantiles", json.dumps(dist, indent=2), "",
             "## cross-architecture consistency", json.dumps(cross, indent=2), "",
             "## empty-gate tau", json.dumps(tau_table, indent=2),
             "chosen=%.2f valley=%.3f" % (chosen, valley_tau), "",
             "## probes", json.dumps(files, indent=2), ""]
    (AUDIT / "lb_probe_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
