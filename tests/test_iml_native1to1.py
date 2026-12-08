"""CPU tests for native 1:1 IML pipeline."""
from __future__ import annotations
import os, sys, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.native_1to1 import Native1to1Patches
from metrics_and_loss import rle_encode
from inference.sliding_window import sliding_window_predict
from models.iml_pretrained import TruForIML


def _make_tmp():
    td = tempfile.TemporaryDirectory()
    p = Path(td.name)
    img = np.random.default_rng(0).integers(0, 255, (100, 120, 3), dtype=np.uint8)
    cv2.imwrite(str(p / "000001.webp"), img, [int(cv2.IMWRITE_WEBP_QUALITY), 100])
    mask = np.zeros((100, 120), np.uint8); mask[30:60, 40:80] = 1
    return td, p, mask, rle_encode(mask)


def test_native_dataset_pads_instead_of_resizing():
    td, p, mask, ann = _make_tmp()
    try:
        ds = Native1to1Patches(["000001"], {"000001": (100, 120, ann)}, p,
                               crop_size=200, patches_per_image=1, train=False)
        item = ds[0]
        assert tuple(item["image"].shape) == (3, 200, 200)
        assert tuple(item["mask"].shape) == (1, 200, 200)
    finally:
        td.cleanup()


def test_native_dataset_three_crop_families_have_signal():
    td, p, mask, ann = _make_tmp()
    try:
        ds = Native1to1Patches(["000001"], {"000001": (100, 120, ann)}, p,
                               crop_size=24, patches_per_image=1, train=True, seed=1)
        pure_bg = pure_fg = mixed = 0
        for i in range(120):
            m = ds[i]["mask"].numpy()
            s = float(m.mean())
            if s == 0: pure_bg += 1
            elif s == 1: pure_fg += 1
            else: mixed += 1
        assert pure_bg > 0 and (pure_fg + mixed) > 0
    finally:
        td.cleanup()


def test_sliding_window_arbitrary_sizes():
    rng = np.random.default_rng(2)
    for h, w, tile in ((1037, 1523, 512), (400, 480, 256)):
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        def cb(tiles):
            return np.full((tiles.shape[0], tiles.shape[1], tiles.shape[2]), 0.7, np.float32)
        out = sliding_window_predict(cb, img, tile_size=tile, overlap=0.25, batch_size=2)
        assert out.shape == (h, w)
        assert abs(float(out.mean()) - 0.7) < 1e-5


def test_trufor_param_groups_disjoint_and_complete():
    m = TruForIML(device="cpu")
    groups = m.param_groups()
    ids = []
    for name, plist in groups.items():
        for p in plist: ids.append(id(p))
    assert len(ids) == len(set(ids))
    total = sum(p.numel() for p in m.parameters() if p.requires_grad is not None)
    grouped = sum(p.numel() for plist in groups.values() for p in plist)
    assert grouped == total
    # freeze/unfreeze Noiseprint++
    for p in groups["noiseprint"]: p.requires_grad = False
    assert all(not p.requires_grad for p in groups["noiseprint"])
    for p in groups["noiseprint"]: p.requires_grad = True
