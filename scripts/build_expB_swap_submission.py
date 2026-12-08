"""Build single-fold-swap submission: ExpB segformer Fold0 + Phase2 segformer Fold1."""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dataset as D, train  # noqa: E402
from metrics_and_loss import rle_encode, rle_decode  # noqa: E402


def run_tta(ckpt_path, out_dir, arch, ids, meta, paths, device, batch_size=4):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = train.build_model(arch, pretrained=False)
    model.load_state_dict(ckpt.get("model") or ckpt.get("ema"))
    model.to(device)
    ds = D.SegDataset(ids, meta, paths["test_images"], None, train_aug=False)
    loader = D.make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.predict_tta_to_dir(model, loader, device, out_dir)
    del model
    torch.cuda.empty_cache()


def main():
    cache = ROOT / "outputs/test_prob_cache"
    out = ROOT / "outputs/sub_expB_swap_segf0.csv"
    expb_cache = ROOT / "outputs/phase3_expB_fixed_lovasz/test_cache"
    phase2_cache = ROOT / "outputs/phase3_expB_fixed_lovasz/test_cache_phase2"
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    ids = test.ID.tolist()
    hw = {str(r.ID).zfill(6): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    meta = {rid: (hw[rid][0], hw[rid][1], "") for rid in ids}
    paths = D.dataset_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    expb_ckpt = ROOT / "outputs/phase3_expB_fixed_lovasz/segformer_b4_fold0/best.pt"
    phase2_ckpt = ROOT / "outputs/segformer_b4_fold1/best.pt"
    if not (expb_cache.exists() and len(list(expb_cache.glob("*.npy"))) == len(ids)):
        print("[swap] running ExpB F0 test TTA", flush=True)
        run_tta(expb_ckpt, expb_cache, "segformer_b4", ids, meta, paths, device)
    if not (phase2_cache.exists() and len(list(phase2_cache.glob("*.npy"))) == len(ids)):
        print("[swap] running Phase2 segformer F1 test TTA", flush=True)
        run_tta(phase2_ckpt, phase2_cache, "segformer_b4", ids, meta, paths, device)
    rows = []
    for rid in ids:
        conv = np.load(cache / "convnext_mean" / f"{rid}.npy").astype(np.float32)
        e0 = np.load(expb_cache / f"{rid}.npy").astype(np.float32)
        s1 = np.load(phase2_cache / f"{rid}.npy").astype(np.float32)
        seg = 0.5 * (e0 + s1)
        fused = 0.4 * conv + 0.6 * seg
        pred = (fused > 0.45).astype(np.uint8)
        rows.append({"ID": rid, "Predicted": rle_encode(pred)})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    empties = 0; areas = []
    for r in df.itertuples(index=False):
        h, w = hw[str(r.ID)]
        m = rle_decode(r.Predicted, (h, w))
        empties += int(m.sum() == 0); areas.append(float(m.mean()))
    print("[swap] wrote", out, "rows", len(df), "empty", empties,
          "mean_area", float(np.mean(areas)), flush=True)


if __name__ == "__main__":
    main()
