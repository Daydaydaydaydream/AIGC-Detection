"""Native 1:1 patch dataset for IML forensic pretraining.

NO resize is ever performed. If an image side is shorter than crop_size the image
and mask are reflected with cv2.BORDER_REFLECT_101 to crop_size. Augmentation is
limited to lossless D4 (hflip/vflip/rot90).
"""
from __future__ import annotations
import random
from pathlib import Path
from typing import Dict, Sequence, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info
from metrics_and_loss import rle_decode


class Native1to1Patches(Dataset):
    def __init__(self, ids: Sequence[str], meta: Dict[str, Tuple[int, int, str]],
                 images_dir: Path, crop_size: int = 512, patches_per_image: int = 1,
                 train: bool = True, seed: int = 42, edge_prob: float = 0.50,
                 fg_prob: float = 0.25):
        self.ids = list(ids); self.meta = meta; self.images_dir = Path(images_dir)
        self.crop = int(crop_size); self.patches = max(1, int(patches_per_image))
        self.train = bool(train); self.seed = int(seed)
        self.edge_prob = float(edge_prob); self.fg_prob = float(fg_prob)
        self._rng = random.Random(seed + (0 if train else 7777))

    def __len__(self):
        return len(self.ids) * self.patches

    def _load(self, rid):
        h, w, ann = self.meta[rid]
        bgr = cv2.imread(str(self.images_dir / f"{rid}.webp"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read {rid}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = rle_decode(ann, (h, w)).astype(np.uint8)
        if rgb.shape[:2] != (h, w):
            raise ValueError(f"shape mismatch {rid}: {rgb.shape[:2]} vs {(h,w)}")
        return rgb, mask

    def _pad(self, rgb, mask):
        h, w = rgb.shape[:2]; c = self.crop
        ph = max(0, c - h); pw = max(0, c - w)
        if ph or pw:
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        return rgb, mask

    def _anchor_crop(self, rgb, mask, rng):
        h, w = rgb.shape[:2]; c = self.crop
        mode = rng.random()
        if mode < self.edge_prob:
            ys, xs = np.nonzero(mask)
            if len(xs) > 0:
                k = rng.randrange(len(xs)); ax, ay = int(xs[k]), int(ys[k])
            else:
                ax, ay = rng.randrange(w), rng.randrange(h)
        elif mode < self.edge_prob + self.fg_prob:
            ys, xs = np.nonzero(mask)
            if len(xs) > 0:
                k = rng.randrange(len(xs)); ax, ay = int(xs[k]), int(ys[k])
            else:
                ax, ay = rng.randrange(w), rng.randrange(h)
        else:
            ax, ay = rng.randrange(w), rng.randrange(h)
        jitter = 0.30 * c
        ax = int(ax + rng.uniform(-jitter, jitter)); ay = int(ay + rng.uniform(-jitter, jitter))
        x0 = max(0, min(w - c, ax - c // 2)); y0 = max(0, min(h - c, ay - c // 2))
        return rgb[y0:y0 + c, x0:x0 + c], mask[y0:y0 + c, x0:x0 + c]

    def __getitem__(self, index):
        n_ids = len(self.ids)
        rid = self.ids[index % n_ids]
        rng = random.Random(self.seed + index * 1009)
        rgb, mask = self._load(rid)
        rgb, mask = self._pad(rgb, mask)
        if self.train:
            rgb, mask = self._anchor_crop(rgb, mask, rng)
            if rng.random() < 0.5: rgb = rgb[:, ::-1]; mask = mask[:, ::-1]
            if rng.random() < 0.5: rgb = rgb[::-1]; mask = mask[::-1]
            k = rng.randrange(4)
            if k: rgb = np.rot90(rgb, k); mask = np.rot90(mask, k)
        else:
            # deterministic center crop only (validation uses full sliding anyway)
            h, w = rgb.shape[:2]
            x0 = max(0, (w - self.crop) // 2); y0 = max(0, (h - self.crop) // 2)
            rgb = rgb[y0:y0 + self.crop, x0:x0 + self.crop]
            mask = mask[y0:y0 + self.crop, x0:x0 + self.crop]
        rgb = np.ascontiguousarray(rgb)
        mask = np.ascontiguousarray(mask)
        x = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 256.0
        y = torch.from_numpy((mask > 0).astype(np.float32))[None]
        return {"image": x, "mask": y, "id": rid}
