"""Full 1:1 sliding OOF / test inference for the native IML Fold0 model."""
from __future__ import annotations
import os, json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dataset as D
from models.iml_pretrained import TruForIML
from metrics_and_loss import rle_decode, rle_encode, compute_image_metrics

OUT = ROOT / "outputs/phase5_v2/trufor_v2_1to1/fold0"
OOF_DIR = OUT / "oof"
TEST_CACHE = ROOT / "outputs/test_prob_cache/v2_trufor1to1_f0"
VIEWS = ["none", "hflip"]


def tta_native(model, rgb, tile, overlap, views=2, batch_size=2):
    probs = []
    for v in VIEWS[:max(1, views)]:
        img = rgb
        if v == "hflip": img = rgb[:, ::-1]
        p = model.predict_native(np.ascontiguousarray(img), tile_size=tile, overlap=overlap, batch_size=batch_size)
        if v == "hflip": p = p[:, ::-1]
        probs.append(p)
    return np.mean(probs, axis=0)


def load_iml():
    ckpt = torch.load(OUT / "best.pt", map_location="cpu", weights_only=False)
    model = TruForIML(device="cuda")
    state = ckpt.get("model") or ckpt.get("ema")  # raw model beat EMA on 30-image check
    model.load_state_dict(state)
    model.eval()
    return model, int(ckpt.get("crop_size", 640)), float(ckpt.get("best_score", 0.0))


def search_threshold(probs, gts):
    """Fast macro threshold search via 100-bin per-image histograms."""
    F = []; B = []
    for p, g in zip(probs, gts):
        bins = np.clip((p * 100).astype(np.int32), 0, 100)
        F.append(np.bincount(bins[g], minlength=101)[:101])
        B.append(np.bincount(bins[~g], minlength=101)[:101])
    F = np.asarray(F); B = np.asarray(B); fg = F.sum(1)
    best = (-1.0, 0.5)
    for t in np.arange(0.10, 0.901, 0.05):
        idx = int(round(t * 100))
        inter = F[:, idx:].sum(1); pred = inter + B[:, idx:].sum(1)
        union = pred + fg - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
        rec = inter / np.maximum(fg, 1)
        m = float((0.7 * iou + 0.3 * rec).mean())
        if m > best[0]: best = (m, float(t))
    return best


def oof_stage(model, crop, views):
    split = pd.read_csv(ROOT / "splits/folds_phash5.csv", dtype={"ID": str}); split["ID"] = split["ID"].str.zfill(6)
    ids = split.loc[split.fold == 0, "ID"].tolist()
    meta = D.meta_lookup(D.load_train_meta()); paths = D.dataset_paths()
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    probs, gts, rows = [], [], []
    t0 = time.time()
    for n, rid in enumerate(ids, 1):
        h, w, ann = meta[rid]
        bgr = cv2.imread(str(paths["train_images"] / f"{rid}.webp")); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        p = tta_native(model, rgb, crop, 0.33, views).astype(np.float16)
        np.save(OOF_DIR / f"{rid}.npy", p)
        probs.append(p.astype(np.float32)); gts.append(rle_decode(ann, (h, w)).astype(bool))
        if n % 25 == 0: print(f"[oof] {n}/{len(ids)} elapsed={time.time()-t0:.0f}s", flush=True)
    best_score, best_t = search_threshold(probs, gts)
    buckets = [("tiny",0,0.01),("small",0.01,0.05),("medium",0.05,0.15),("large",0.15,1.01)]
    table = {}
    for name, lo, hi in buckets + [("all",0,1.01)]:
        sel = [i for i,g in enumerate(gts) if lo <= g.mean() < hi]
        vals = [compute_image_metrics(probs[i] > best_t, gts[i]) for i in sel]
        table[name] = {"n": len(sel),
                       "score": float(np.mean([v["official_score"] for v in vals])) if vals else None,
                       "iou": float(np.mean([v["iou"] for v in vals])) if vals else None,
                       "recall": float(np.mean([v["recall"] for v in vals])) if vals else None}
    out = {"best_score": best_score, "best_threshold": best_t, "buckets": table, "n": len(ids)}
    (OUT / "oof_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[oof]", json.dumps(out, indent=2), flush=True)
    return out


def test_stage(model, crop, views):
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str}); test["ID"] = test["ID"].str.zfill(6)
    paths = D.dataset_paths(); TEST_CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, r in enumerate(test.itertuples(index=False), 1):
        rid = str(r.ID); h, w = int(r.height), int(r.width)
        bgr = cv2.imread(str(paths["test_images"] / f"{rid}.webp")); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        p = tta_native(model, rgb, crop, 0.33, views, batch_size=1).astype(np.float16)
        np.save(TEST_CACHE / f"{rid}.npy", p)
        torch.cuda.empty_cache()
        if n % 10 == 0: print(f"[test] {n}/500 elapsed={time.time()-t0:.0f}s", flush=True)
    # submissions
    oof = json.load(open(OUT / "oof_metrics.json"))
    t_thr = float(oof["best_threshold"])
    rows = []
    for r in test.itertuples(index=False):
        rid = str(r.ID); h, w = int(r.height), int(r.width)
        p = np.load(TEST_CACHE / f"{rid}.npy").astype(np.float32)
        rows.append({"ID": rid, "Predicted": rle_encode((p > t_thr).astype(np.uint8))})
    pd.DataFrame(rows).to_csv(ROOT / "outputs/sub_iml_native1to1_f0_only.csv", index=False)
    # fusion OOF search
    split = pd.read_csv(ROOT / "splits/folds_phash5.csv", dtype={"ID": str}); split["ID"] = split["ID"].str.zfill(6)
    ids = split.loc[split.fold == 0, "ID"].tolist(); meta = D.meta_lookup(D.load_train_meta())
    conv = ROOT / "outputs/convnext_base_fold0/oof"; expb = ROOT / "outputs/phase3_expB_fixed_lovasz/segformer_b4_fold0/oof"
    iml_probs = {rid: np.load(OOF_DIR / f"{rid}.npy").astype(np.float32) for rid in ids}
    gts = {rid: rle_decode(meta[rid][2], (meta[rid][0], meta[rid][1])).astype(bool) for rid in ids}
    glob = {rid: 0.4*np.load(conv / f"{rid}.npy").astype(np.float32) + 0.6*np.load(expb / f"{rid}.npy").astype(np.float32) for rid in ids}
    best = (-1.0, 0.5, 0.5)
    for w in np.arange(0, 1.001, 0.1):
        F=[]; B=[]
        for rid in ids:
            p = w*iml_probs[rid] + (1-w)*glob[rid]
            g = gts[rid]; bins=np.clip((p*100).astype(np.int32),0,100)
            F.append(np.bincount(bins[g],minlength=101)[:101])
            B.append(np.bincount(bins[~g],minlength=101)[:101])
        F=np.asarray(F); B=np.asarray(B); fg=F.sum(1)
        for t in np.arange(0.10, 0.901, 0.05):
            idx=int(round(t*100)); inter=F[:,idx:].sum(1); pred=inter+B[:,idx:].sum(1)
            union=pred+fg-inter; iou=np.where(union>0,inter/np.maximum(union,1),1.0); rec=inter/np.maximum(fg,1)
            sc=float((0.7*iou+0.3*rec).mean())
            if sc>best[0]: best=(sc,float(t),float(w))
    # test global
    conv_t = ROOT / "outputs/test_prob_cache/convnext_mean"; e0 = ROOT / "outputs/phase3_expB_fixed_lovasz/test_cache"; s1 = ROOT / "outputs/phase3_expB_fixed_lovasz/test_cache_phase2"
    rows = []
    for r in test.itertuples(index=False):
        rid = str(r.ID)
        iml = np.load(TEST_CACHE / f"{rid}.npy").astype(np.float32)
        c = np.load(conv_t / f"{rid}.npy").astype(np.float32)
        e = np.load(e0 / f"{rid}.npy").astype(np.float32); f1 = np.load(s1 / f"{rid}.npy").astype(np.float32)
        glob_t = 0.4*c + 0.6*0.5*(e+f1)
        p = best[2]*iml + (1-best[2])*glob_t
        rows.append({"ID": rid, "Predicted": rle_encode((p > best[1]).astype(np.uint8))})
    pd.DataFrame(rows).to_csv(ROOT / "outputs/sub_iml_native1to1_plus_global768.csv", index=False)
    fus = {"best_score": best[0], "best_threshold": best[1], "best_weight_iml": best[2]}
    (OUT / "fusion_metrics.json").write_text(json.dumps(fus, indent=2), encoding="utf-8")
    print("[fusion]", fus, flush=True)
    make_ood_compare(best)


def make_ood_compare(fusion):
    conf_path = ROOT / "outputs/audit_cv_lb_gap/test_all500_confidence.csv"
    conf = pd.read_csv(conf_path, dtype={"ID": str}); conf["ID"] = conf["ID"].str.zfill(6)
    prefer = ["005361", "005246", "005029", "005061"]
    ids = [i for i in prefer if i in set(conf.ID)]
    for rid in conf.sort_values("arch_iou").ID.tolist():
        if len(ids) >= 15: break
        if rid not in ids: ids.append(rid)
    ids = ids[:15]
    sub = pd.read_csv(ROOT / "outputs/sub_round1_ensemble.csv", dtype={"ID": str}, keep_default_na=False)
    sub_map = {str(r.ID): str(r.Predicted) for r in sub.itertuples(index=False)}
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str}); test["ID"] = test["ID"].str.zfill(6)
    hw = {r.ID: (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    paths = D.dataset_paths(); rows = []; cell = 230
    iml_thr = json.load(open(OUT / "oof_metrics.json"))["best_threshold"]
    for rid in ids:
        h, w = hw[rid]
        bgr = cv2.imread(str(paths["test_images"] / f"{rid}.webp")); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = cv2.resize(bgr, (cell, cell))
        old = rle_decode(sub_map.get(rid, ""), (h, w)).astype(np.uint8)
        old_s = cv2.resize(old, (cell, cell), interpolation=cv2.INTER_NEAREST)
        ov_old = im.copy(); ov_old[old_s > 0] = (0.5*ov_old[old_s > 0] + 0.5*np.array([0,0,255])).astype(np.uint8)
        p = np.load(TEST_CACHE / f"{rid}.npy").astype(np.float32)
        lo, hi = np.percentile(p, 2), np.percentile(p, 98)
        z = np.clip((p-lo)/max(1e-6, hi-lo), 0, 1)
        heat = cv2.applyColorMap((cv2.resize(z, (cell, cell))*255).astype(np.uint8), cv2.COLORMAP_JET)
        new = (p > iml_thr).astype(np.uint8); new_s = cv2.resize(new, (cell, cell), interpolation=cv2.INTER_NEAREST)
        ov_new = im.copy(); ov_new[new_s > 0] = (0.5*ov_new[new_s > 0] + 0.5*np.array([0,0,255])).astype(np.uint8)
        panel = np.hstack([im, ov_old, heat, ov_new])
        cv2.putText(panel, f"{rid} {w}x{h}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1)
        rows.append(panel)
    cv2.imwrite(str(ROOT / "outputs/phase4_iml_native1to1/test_ood_15_compare.png"), np.vstack(rows))


if __name__ == "__main__":
    model, crop, val = load_iml(); print("[iml] loaded", crop, val, flush=True)
    oof = oof_stage(model, crop, 4)
    test_stage(model, crop, 4)
