"""CPU-only 1:1 vs 768 physical-forensics audit (zero training).

Outputs under outputs/audit_forensic_1to1/ only.
"""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, random, sys, time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dataset as D  # noqa: E402
from metrics_and_loss import rle_decode  # noqa: E402

OUT = ROOT / "outputs/audit_forensic_1to1"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)
FEATURES = ["srm_std", "haar_hh", "chroma_hf", "median_noise", "ela_webp90", "ela_jpeg90"]
DISPLAY_FEATURES = ["srm_std", "chroma_hf", "ela_webp90"]
BOX = 15
SRM_KERNELS = [
    np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], np.float32),
    np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float32),
    np.array([[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, 24, -1, -1],
              [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]], np.float32),
]
HAAR = np.array([[1, -1], [-1, 1]], np.float32)


def box_mean(x, k=BOX):
    return cv2.boxFilter(x.astype(np.float32), -1, (k, k), normalize=True,
                         borderType=cv2.BORDER_REFLECT)


def box_std(x, k=BOX):
    m = box_mean(x, k)
    m2 = box_mean(x * x, k)
    return np.sqrt(np.maximum(m2 - m * m, 0.0)).astype(np.float32)


def local_std_from_residual(res):
    return box_std(np.abs(res).astype(np.float32))


def srm_std(gray):
    res = np.zeros_like(gray, dtype=np.float32)
    for k in SRM_KERNELS:
        res += np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, k))
    return local_std_from_residual(res / len(SRM_KERNELS))


def haar_hh(gray):
    return box_mean(np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, HAAR)))


def chroma_hf(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    out = []
    for ch in (1, 2):
        hf = np.abs(cv2.filter2D(ycrcb[:, :, ch], cv2.CV_32F, lap))
        out.append(hf)
    return local_std_from_residual(np.mean(out, axis=0))


def median_noise(bgr):
    med = cv2.medianBlur(bgr, 3)
    return local_std_from_residual(np.abs(bgr.astype(np.float32) - med.astype(np.float32)).mean(axis=2))


def ela_webp(bgr):
    ok, enc = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 90])
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else bgr
    return box_mean(np.abs(bgr.astype(np.float32) - dec.astype(np.float32)).mean(axis=2))


def ela_jpeg(bgr):
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else bgr
    return box_mean(np.abs(bgr.astype(np.float32) - dec.astype(np.float32)).mean(axis=2))


def features_all(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return {
        "srm_std": srm_std(gray),
        "haar_hh": haar_hh(gray),
        "chroma_hf": chroma_hf(bgr),
        "median_noise": median_noise(bgr),
        "ela_webp90": ela_webp(bgr),
        "ela_jpeg90": ela_jpeg(bgr),
    }


def sample_auc(feat, gt, max_points=100000):
    f = feat.reshape(-1); g = gt.reshape(-1).astype(bool)
    n = f.size
    if n > max_points:
        idx = RNG.choice(n, max_points, replace=False)
        f = f[idx]; g = g[idx]
    pos = g; neg = ~g
    if pos.sum() == 0 or neg.sum() == 0:
        return None, int(len(f))
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(g.astype(np.uint8), f)), int(len(f))


def color_map(arr):
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    if hi <= lo:
        hi = lo + 1e-6
    z = np.clip((a - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((z * 255).astype(np.uint8), cv2.COLORMAP_JET)


def display_img(bgr, cell=230):
    return cv2.resize(bgr, (cell, cell), interpolation=cv2.INTER_AREA)


def display_map(feat, cell=230):
    return cv2.resize(color_map(feat), (cell, cell), interpolation=cv2.INTER_AREA)


def label_panel(panel, text):
    cv2.putText(panel, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)


def make_montage(rows, path, header_text, has_pred=False):
    cell = 230
    out_rows = []
    for r in rows:
        panels = [r["orig"], r["mask"] if not has_pred else r["pred"]]
        panels += [r["srm1"], r["srm768"], r["chroma"], r["ela"]]
        row = np.hstack(panels)
        label_panel(row, r["label"])
        out_rows.append(row)
    if out_rows:
        cv2.imwrite(str(path), np.vstack(out_rows))


def ensure_test_confidence():
    p = ROOT / "outputs/audit_cv_lb_gap/test_all500_confidence.csv"
    if p.exists():
        return pd.read_csv(p, dtype={"ID": str})
    cache = ROOT / "outputs/test_prob_cache"
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    rows = []
    for r in test.itertuples(index=False):
        rid = str(r.ID)
        c = np.load(cache / "convnext_mean" / f"{rid}.npy").astype(np.float32)
        s = np.load(cache / "segformer_mean" / f"{rid}.npy").astype(np.float32)
        f = 0.4 * c + 0.6 * s
        a = c > 0.45; b = s > 0.45
        union = int((a | b).sum()); inter = int((a & b).sum())
        rows.append({"ID": rid, "max_prob": float(f.max()), "arch_iou": 1.0 if union == 0 else inter / union})
    df = pd.DataFrame(rows)
    p.write_text("", encoding="utf-8")
    df.to_csv(p, index=False)
    return df


def webp_headers():
    paths = D.dataset_paths()
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    train_split = pd.read_csv(ROOT / "splits/folds.csv", dtype={"ID": str}); train_split["ID"] = train_split["ID"].str.zfill(6)
    def scan(ids, base):
        c = Counter()
        for rid in ids:
            p = base / f"{rid}.webp"
            with open(p, "rb") as f:
                head = f.read(16)
            tag = head[12:16].decode("ascii", errors="ignore") if len(head) >= 16 else "?"
            c[tag] += 1
        return dict(c)
    return {"train": scan(train_split.ID.tolist(), paths["train_images"]),
            "test": scan(test.ID.tolist(), paths["test_images"])}


def main():
    t0 = time.time()
    paths = D.dataset_paths()
    split = pd.read_csv(ROOT / "splits/folds.csv", dtype={"ID": str}); split["ID"] = split["ID"].str.zfill(6)
    meta = D.meta_lookup(D.load_train_meta())
    area = split.set_index("ID")["area_frac"].to_dict() if "area_frac" in split else {}
    worst = pd.read_csv(ROOT / "outputs/diagnosis_round1/worst_samples.csv", dtype={"sample_id": str})
    worst_ids = list(dict.fromkeys(worst.sample_id.str.zfill(6).tolist()))[:20]
    rng = random.Random(42)
    train_ids = list(split.ID)
    tiny = [i for i in train_ids if 0 < area.get(i, 0) < 0.01]
    small = [i for i in train_ids if 0.01 <= area.get(i, 0) < 0.05]
    medlarge = [i for i in train_ids if area.get(i, 0) >= 0.05]
    # prioritize long side >1500 for tiny
    tiny.sort(key=lambda i: -max(meta[i][0], meta[i][1]))
    picks = list(worst_ids[:20])
    group_map = {i: "Worst20" for i in picks}
    for pool, k, gname in ((tiny, 30, "Tiny30"), (small, 25, "Small25"), (medlarge, 25, "MedLarge25")):
        cand = [i for i in pool if i not in group_map]
        rng.shuffle(cand)
        for i in cand[:k]:
            group_map[i] = gname
    for i in train_ids:
        if len(group_map) >= 100: break
        if i not in group_map: group_map[i] = "Fill"
    picks = list(group_map)[:100]
    group_map = {i: group_map[i] for i in picks}
    test_conf = ensure_test_confidence()
    ood = list(dict.fromkeys(test_conf.sort_values("arch_iou").head(8).ID.tolist() +
                             test_conf.sort_values("max_prob").head(7).ID.tolist()))
    for rid in test_conf.sort_values("max_prob").ID.tolist() + test_conf.sort_values("arch_iou").ID.tolist():
        if len(ood) >= 15: break
        if rid not in ood: ood.append(rid)
    ood = ood[:15]
    sub = pd.read_csv(ROOT / "outputs/sub_round1_ensemble.csv", dtype={"ID": str}, keep_default_na=False)
    sub_map = {str(r.ID): str(r.Predicted) for r in sub.itertuples(index=False)}
    test_meta = {str(r.ID).zfill(6): (int(r.height), int(r.width)) for r in D.load_test_meta().itertuples(index=False)}
    # visual selections: first 15 unique worst
    vis_train = worst_ids[:15]
    vis_test = ood[:15]
    rows = []
    vis_data = {}
    highres_count = 0
    for rid in picks:
        h, w, ann = meta[rid]
        bgr = cv2.imread(str(paths["train_images"] / f"{rid}.webp"))
        gt = rle_decode(ann, (h, w))
        f1 = features_all(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img768, mask768, (rh, rw) = D.preprocess_pair(rgb, gt, max_size=768)
        f7 = features_all(img768)
        m7 = mask768[:rh, :rw] > 0
        for name in FEATURES:
            auc1, n1 = sample_auc(f1[name], gt)
            auc7, n7 = sample_auc(f7[name][:rh, :rw], m7)
            if auc1 is None or auc7 is None:
                continue
            rows.append({"ID": rid, "split": "train", "group": group_map.get(rid, "Fill"),
                         "bucket": "tiny" if area.get(rid, 0) < 0.01 else ("small" if area.get(rid, 0) < 0.05 else "med+large"),
                         "H": h, "W": w, "area_frac": float(area.get(rid, 0)), "feature": name,
                         "auc_1to1": auc1, "auc_768": auc7,
                         "unsigned_1to1": max(auc1, 1 - auc1), "unsigned_768": max(auc7, 1 - auc7),
                         "feat_dir": "noisier" if auc1 > 0.55 else ("smoother" if auc1 < 0.45 else "mixed")})
        if rid in vis_train:
            row = {"label": f"{rid} {w}x{h} {rows[-1]['bucket'] if rows else ''}"}
            # recompute label cleanly
            bucket = "tiny" if area.get(rid, 0) < 0.01 else ("small" if area.get(rid, 0) < 0.05 else "med+large")
            best1 = max(r["unsigned_1to1"] for r in rows if r["ID"] == rid) if any(r["ID"] == rid for r in rows) else 0
            best7 = max(r["unsigned_768"] for r in rows if r["ID"] == rid) if any(r["ID"] == rid for r in rows) else 0
            direction = "noisier" if any(r["ID"] == rid and r["auc_1to1"] > 0.55 for r in rows) else "smoother"
            row["label"] = f"{rid} {w}x{h} {bucket} 1:1={best1:.3f} 768={best7:.3f} {direction}"
            row["orig"] = display_img(bgr)
            row["mask"] = cv2.cvtColor(cv2.resize(gt, (230, 230), interpolation=cv2.INTER_NEAREST) * 255, cv2.COLOR_GRAY2BGR)
            row["srm1"] = display_map(f1["srm_std"])
            row["srm768"] = display_map(f7["srm_std"][:rh, :rw])
            row["chroma"] = display_map(f1["chroma_hf"])
            row["ela"] = display_map(f1["ela_webp90"])
            vis_data[rid] = row
        if max(h, w) > 2000:
            highres_count += 1
        if len(rows) % 60 == 0:
            print(f"[train] {picks.index(rid)+1}/{len(picks)} elapsed={time.time()-t0:.1f}s", flush=True)
    # test OOD rows
    for rid in ood:
        h, w = test_meta[rid]
        bgr = cv2.imread(str(paths["test_images"] / f"{rid}.webp"))
        f1 = features_all(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img768, _, (rh, rw) = D.preprocess_pair(rgb, None, max_size=768)
        f7 = features_all(img768)
        # no GT: still store feature maps; no AUC
        pred = rle_decode(sub_map.get(rid, ""), (h, w)).astype(np.uint8)
        row = {"label": f"{rid} {w}x{h} maxp={test_conf.set_index('ID').loc[rid,'max_prob']:.3f} archIoU={test_conf.set_index('ID').loc[rid,'arch_iou']:.3f}"}
        row["orig"] = display_img(bgr)
        ov = bgr.copy(); ms = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        ov[ms > 0] = (0.5 * ov[ms > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        row["pred"] = display_img(ov)
        row["srm1"] = display_map(f1["srm_std"])
        row["srm768"] = display_map(f7["srm_std"][:rh, :rw])
        row["chroma"] = display_map(f1["chroma_hf"])
        row["ela"] = display_map(f1["ela_webp90"])
        vis_data[rid] = row
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_image_auc.csv", index=False)
    # subsets and summary
    subsets = {"All 100": df, "Worst 20": df[df.group == "Worst20"],
               "Tiny 30": df[df.group == "Tiny30"],
               "High-Res >2000px": df[df.apply(lambda r: max(r.H, r.W) > 2000, axis=1)]}
    summary_rows = []
    for sname, sdf in subsets.items():
        for feat in FEATURES:
            x = sdf[sdf.feature == feat]
            if len(x) == 0: continue
            summary_rows.append({"subset": sname, "feature": feat, "n_images": int(x.ID.nunique()),
                                 "mean_unsigned_1to1": float(x.unsigned_1to1.mean()),
                                 "median_unsigned_1to1": float(x.unsigned_1to1.median()),
                                 "mean_unsigned_768": float(x.unsigned_768.mean()),
                                 "median_unsigned_768": float(x.unsigned_768.median()),
                                 "delta_mean": float(x.unsigned_1to1.mean() - x.unsigned_768.mean()),
                                 "frac_ge075_1to1": float((x.unsigned_1to1 >= 0.75).mean()),
                                 "frac_ge075_768": float((x.unsigned_768 >= 0.75).mean()),
                                 "frac_ge085_1to1": float((x.unsigned_1to1 >= 0.85).mean()),
                                 "frac_ge085_768": float((x.unsigned_768 >= 0.85).mean())})
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(OUT / "forensic_auc_table.csv", index=False)
    # directions
    direction = {}
    for feat in FEATURES:
        x = df[df.feature == feat]
        direction[feat] = {"noisier_>0.55": int((x.auc_1to1 > 0.55).sum()),
                           "smoother_<0.45": int((x.auc_1to1 < 0.45).sum()),
                           "n": int(len(x))}
    # structure checks
    heads = webp_headers()
    bbox_mod = {str(g): {"n": 0, "aligned": 0} for g in (8, 16, 32, 64)}
    rectangular = 0
    tiny_side = []
    for rid in picks:
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w))
        ys, xs = np.nonzero(gt)
        if len(xs) == 0: continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        for g in (8, 16, 32, 64):
            bbox_mod[str(g)]["n"] += 1
            if x0 % g == 0 and y0 % g == 0 and x1 % g == 0 and y1 % g == 0:
                bbox_mod[str(g)]["aligned"] += 1
        if gt.sum() / max(1, bw * bh) > 0.95:
            rectangular += 1
        if area.get(rid, 0) < 0.01:
            scale = 768.0 / max(h, w)
            tiny_side.append(min(bw, bh) * scale)
    structure = {"webp_headers": heads, "bbox_mod_alignment": bbox_mod,
                 "rectangular_fraction": rectangular / max(1, len(picks)),
                 "tiny_resize_min_side_lt16": float(np.mean(np.array(tiny_side) < 16)) if tiny_side else None,
                 "tiny_resize_min_side_lt32": float(np.mean(np.array(tiny_side) < 32)) if tiny_side else None,
                 "tiny_n": len(tiny_side)}
    # montages
    vis_train_rows = [vis_data[i] for i in vis_train if i in vis_data]
    vis_test_rows = [vis_data[i] for i in vis_test if i in vis_data]
    make_montage(vis_train_rows[:8], OUT / "train_hard_forensics_p1.png", "train hard")
    make_montage(vis_train_rows[8:], OUT / "train_hard_forensics_p2.png", "train hard")
    make_montage(vis_test_rows[:8], OUT / "test_ood_forensics_p1.png", "test OOD", has_pred=True)
    make_montage(vis_test_rows[8:], OUT / "test_ood_forensics_p2.png", "test OOD", has_pred=True)
    # strongest feature on all 100
    best_feat = None; best_val = -1
    for feat in FEATURES:
        v = df[df.feature == feat].unsigned_1to1.mean()
        if v > best_val: best_val = v; best_feat = feat
    summary = {"sampling": {"train_n": len(picks), "worst20": sum(1 for i in picks if group_map[i]=="Worst20"),
                            "tiny": sum(1 for i in picks if group_map[i]=="Tiny30"),
                            "small": sum(1 for i in picks if group_map[i]=="Small25"),
                            "medlarge": sum(1 for i in picks if group_map[i]=="MedLarge25"),
                            "test_ood_n": len(ood), "highres_gt2000": highres_count},
               "auc_table": summary_rows, "direction": direction, "structure": structure,
               "strongest_feature": {"name": best_feat, "mean_unsigned_1to1": float(best_val)}}
    (OUT / "forensic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # markdown
    L = ["# 1:1 vs 768 Forensic Audit", "",
         f"train sampled={len(picks)}, test OOD={len(ood)}, elapsed={time.time()-t0:.1f}s", "",
         "## AUC table", "", "| subset | feature | mean 1:1 | mean 768 | delta | >=0.75 1:1/768 | >=0.85 1:1/768 |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary_rows:
        if r["subset"] in ("All 100", "Worst 20", "Tiny 30", "High-Res >2000px"):
            L.append(f"| {r['subset']} | {r['feature']} | {r['mean_unsigned_1to1']:.4f} | {r['mean_unsigned_768']:.4f} | {r['delta_mean']:+.4f} | {r['frac_ge075_1to1']:.2f}/{r['frac_ge075_768']:.2f} | {r['frac_ge085_1to1']:.2f}/{r['frac_ge085_768']:.2f} |")
    L += ["", "## direction (1:1)", "~~~json", json.dumps(direction, indent=2), "~~~", "",
          "## structure", "~~~json", json.dumps(structure, indent=2), "~~~", "",
          "## strongest", f"{best_feat}: mean unsigned AUC 1:1 = {best_val:.4f}", ""]
    (OUT / "forensic_report.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(summary["sampling"], indent=2))
    print("strongest", best_feat, best_val)
    print("elapsed", time.time()-t0)


if __name__ == "__main__":
    main()
