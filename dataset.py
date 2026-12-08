"""Dataset, deterministic 768 preprocessing, D4 D4-augmentation and 5-fold splits.

Data layout (auto-detected):
    <root>/AIGC Detection Dataset 2026/
        train/images/000001.webp ... 005000.webp
        train.csv         (ID, annotation=column-major RLE, height, width)
        test/images/005001.webp ...
        test.csv          (ID, annotation='', height, width)
        sample_submission.csv

Masks are decoded from train.csv (the package ships no mask PNGs); a train/masks
directory is auto-detected and used instead when present.

Preprocessing is aspect preserving and executed as two explicit steps so the
true resized size can be recorded without any 1-pixel rounding drift:
    1. A.LongestMaxSize(max_size=768)            -> (resized_h, resized_w)
    2. A.PadIfNeeded(768, 768, position="top_left", border_mode=cv2.BORDER_CONSTANT, fill=0)
Training-only, applied AFTER padding (albumentations version auto-adapted):
    HorizontalFlip(p=0.5), VerticalFlip(p=0.5), RandomRotate90(p=0.5),
    ImageCompression(quality_range=(75, 95), p=0.3)
Forbidden: GaussianBlur / ColorJitter / strong colour jitter.
Normalisation: ImageNet mean/std.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Never let albumentations phone home for a version check during training.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from metrics_and_loss import BUCKET_LABELS, area_bucket_name, rle_decode

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIRNAME = "AIGC Detection Dataset 2026"
SPLIT_CSV = PROJECT_ROOT / "splits" / "folds.csv"
IMG_SIZE = 768
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Full dihedral group D4: 4 rotations x 2 flips (PLAN.md section 4.4).
D4_VIEW_SPECS: Dict[str, Tuple[int, bool]] = {
    "rot0": (0, False),
    "rot90": (1, False),
    "rot180": (2, False),
    "rot270": (3, False),
    "hflip_rot0": (0, True),
    "hflip_rot90": (1, True),
    "hflip_rot180": (2, True),
    "hflip_rot270": (3, True),
}
D4_VIEWS: Tuple[str, ...] = tuple(D4_VIEW_SPECS.keys())

A_VERSION = tuple(int(x) for x in A.__version__.split(".")[:2])
A_MAJOR = A_VERSION[0]


def _pad_transform(max_size: int):
    """PadIfNeeded with version-specific keyword names (Albumentations 1.x vs 2.x)."""
    if A_MAJOR >= 2:
        return A.PadIfNeeded(min_height=max_size, min_width=max_size,
                             position="top_left", border_mode=cv2.BORDER_CONSTANT,
                             fill=0, fill_mask=0)
    return A.PadIfNeeded(min_height=max_size, min_width=max_size,
                         position="top_left", border_mode=cv2.BORDER_CONSTANT,
                         value=0, mask_value=0)


def _jpeg_transform(p: float = 0.3):
    """Light whole-image JPEG compression, adapted to the installed version."""
    q_lo, q_hi = 75, 95
    if A_MAJOR >= 2:
        return A.ImageCompression(quality_range=(q_lo, q_hi), p=p)
    try:
        return A.ImageCompression(quality_range=(q_lo, q_hi), p=p)
    except TypeError:  # pragma: no cover - Albumentations 1.3 and older
        return A.ImageCompression(quality_lower=q_lo, quality_upper=q_hi, p=p)


def build_train_aug(ood_robust: bool = False) -> A.Compose:
    """Forensic-friendly D4 + light JPEG. Deliberately no blur/colour jitter.

    ood_robust=True is an opt-in Round-2 recipe that adds mild photometric/
    compression corruption to better match unseen public-test conditions. The
    default False path is byte-for-byte the original Phase-2 transform.
    """
    ops = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        _jpeg_transform(p=0.3),
    ]
    if ood_robust:
        ops += [
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.25),
            A.GaussNoise(p=0.15),
            A.GaussianBlur(blur_limit=(3, 5), p=0.12),
            A.ImageCompression(quality_range=(50, 90), p=0.25) if A_MAJOR >= 2
            else A.ImageCompression(quality_lower=50, quality_upper=90, p=0.25),
        ]
    return A.Compose(ops)


# ---------------------------------------------------------------------------
# Paths / metadata
# ---------------------------------------------------------------------------
def resolve_data_dir(data_dir: Optional[str | Path] = None) -> Path:
    if data_dir is not None:
        p = Path(data_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"data dir not found: {p}")
        return p
    candidates = [PROJECT_ROOT / DATA_DIRNAME]
    candidates += sorted([p for p in PROJECT_ROOT.iterdir() if p.is_dir() and "AIGC" in p.name])
    for p in candidates:
        if (p / "train.csv").exists():
            return p
    raise FileNotFoundError(
        f"could not find {DATA_DIRNAME}/train.csv under {PROJECT_ROOT}; pass --data_dir")


def dataset_paths(data_dir: Optional[str | Path] = None) -> Dict[str, Path]:
    root = resolve_data_dir(data_dir)
    return {
        "root": root,
        "train_csv": root / "train.csv",
        "test_csv": root / "test.csv",
        "sample_submission": root / "sample_submission.csv",
        "train_images": root / "train" / "images",
        "test_images": root / "test" / "images",
        "train_masks": root / "train" / "masks",
    }


def _read_csv(path: Path) -> pd.DataFrame:
    csv.field_size_limit(1_000_000_000)
    df = pd.read_csv(path, dtype={"ID": str, "annotation": str})
    df["ID"] = df["ID"].str.zfill(6)
    return df


def load_train_meta(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Load train.csv with parsed RLE statistics (no image decoding)."""
    paths = dataset_paths(data_dir)
    df = _read_csv(paths["train_csv"])
    df["height"] = df["height"].astype(int)
    df["width"] = df["width"].astype(int)
    areas: List[int] = []
    for ann in df["annotation"].fillna("").tolist():
        toks = ann.split()
        areas.append(int(np.asarray(toks[1::2], dtype=np.int64).sum()) if toks else 0)
    df["mask_area"] = np.asarray(areas, dtype=np.int64)
    df["area_frac"] = df["mask_area"] / (df["height"] * df["width"]).astype(np.float64)
    df["area_bucket"] = [area_bucket_name(v) for v in df["area_frac"]]
    return df


def load_test_meta(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    paths = dataset_paths(data_dir)
    df = _read_csv(paths["test_csv"])
    df["height"] = df["height"].astype(int)
    df["width"] = df["width"].astype(int)
    return df


def meta_lookup(df: pd.DataFrame) -> Dict[str, Tuple[int, int, str]]:
    """ID -> (height, width, annotation)."""
    return {
        str(r.ID): (int(r.height), int(r.width), str(r.annotation) if isinstance(r.annotation, str) else "")
        for r in df.itertuples(index=False)
    }


# ---------------------------------------------------------------------------
# 5-fold split (stratified by edit-area bucket, duplicate-pixel groups kept)
# ---------------------------------------------------------------------------
def _pixel_hash(img_path: Path, thumb: int = 32) -> str:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read image {img_path}")
    small = cv2.resize(img, (thumb, thumb), interpolation=cv2.INTER_AREA)
    return hashlib.md5(small.tobytes()).hexdigest()


def build_split_csv(data_dir: Optional[str | Path] = None, force: bool = False,
                    n_folds: int = 5, seed: int = 42, split_path: Optional[Path] = None,
                    thumb: int = 32, verbose: bool = True) -> pd.DataFrame:
    """Deterministically build stratified folds while keeping duplicate pixels together."""
    split_path = Path(split_path) if split_path is not None else SPLIT_CSV
    if split_path.exists() and not force:
        df = pd.read_csv(split_path, dtype={"ID": str})
        df["ID"] = df["ID"].str.zfill(6)
        validate_split(df)
        if verbose:
            print(f"[split] reusing {split_path} ({len(df)} rows)")
        return df

    paths = dataset_paths(data_dir)
    meta = load_train_meta(data_dir)
    if verbose:
        print(f"[split] hashing {len(meta)} train images (duplicate-pixel grouping) ...")
    hashes = []
    for i, rid in enumerate(meta["ID"].tolist()):
        hashes.append(_pixel_hash(paths["train_images"] / f"{rid}.webp", thumb=thumb))
        if verbose and (i + 1) % 500 == 0:
            print(f"[split]   hashed {i + 1}/{len(meta)}", flush=True)
    meta = meta.copy()
    meta["group_id"] = hashes

    group_rows: Dict[str, List[int]] = {}
    for idx, g in enumerate(meta["group_id"].tolist()):
        group_rows.setdefault(g, []).append(idx)
    rng = random.Random(seed)
    groups = list(group_rows.items())
    rng.shuffle(groups)
    groups.sort(key=lambda kv: (-len(kv[1]), kv[0]))

    fold_bucket_counts = {b: np.zeros(n_folds, dtype=np.int64) for b in BUCKET_LABELS}
    fold_total = np.zeros(n_folds, dtype=np.int64)
    assign = np.full(len(meta), -1, dtype=np.int64)
    for gid, idxs in groups:
        bucket = str(meta.iloc[idxs[0]]["area_bucket"])
        if bucket not in fold_bucket_counts:
            bucket = BUCKET_LABELS[-1]
        counts = fold_bucket_counts[bucket]
        order = sorted(range(n_folds), key=lambda f: (counts[f], fold_total[f], f))
        fold = order[0]
        assign[idxs] = fold
        counts[fold] += len(idxs)
        fold_total[fold] += len(idxs)

    meta["fold"] = assign
    out = meta[["ID", "fold", "area_frac", "height", "width", "group_id"]].copy()
    split_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(split_path, index=False, float_format="%.10f")
    fold_sizes = out["fold"].value_counts().sort_index().to_dict()
    dup_groups = sum(1 for v in group_rows.values() if len(v) > 1)
    if verbose:
        print(f"[split] wrote {split_path}")
        print(f"[split] fold sizes: {fold_sizes}")
        print(f"[split] duplicate-pixel groups: {dup_groups} covering "
              f"{sum(len(v) for v in group_rows.values() if len(v) > 1)} images")
    validate_split(out)
    return out


def validate_split(df: pd.DataFrame, n_folds: int = 5, expected: int = 5000,
                   tol: int = 25) -> None:
    if "ID" not in df.columns or "fold" not in df.columns:
        raise ValueError("split CSV must contain ID and fold columns")
    if df["ID"].duplicated().any():
        raise ValueError("split CSV contains duplicated IDs")
    if len(df) != expected:
        raise ValueError(f"split CSV has {len(df)} rows, expected {expected}")
    if df["fold"].isna().any() or not df["fold"].between(0, n_folds - 1).all():
        raise ValueError(f"fold values must be in [0, {n_folds - 1}]")
    sizes = df["fold"].value_counts().sort_index()
    if len(sizes) != n_folds or (sizes - expected / n_folds).abs().max() > tol:
        raise ValueError(f"unbalanced folds: {sizes.to_dict()}")
    if "group_id" in df.columns:
        spans = df.groupby("group_id")["fold"].nunique()
        if (spans > 1).any():
            raise ValueError(f"duplicate-pixel groups span multiple folds ({int((spans > 1).sum())} groups)")


def load_split(data_dir: Optional[str | Path] = None, split_path: Optional[Path] = None,
               verbose: bool = True) -> pd.DataFrame:
    split_path = Path(split_path) if split_path is not None else SPLIT_CSV
    if not split_path.exists():
        return build_split_csv(data_dir=data_dir, split_path=split_path, verbose=verbose)
    df = pd.read_csv(split_path, dtype={"ID": str})
    df["ID"] = df["ID"].str.zfill(6)
    validate_split(df)
    return df


def fold_ids(split: pd.DataFrame, fold: int) -> List[str]:
    return split.loc[split["fold"] == int(fold), "ID"].tolist()


def train_val_ids(split: pd.DataFrame, fold: int) -> Tuple[List[str], List[str]]:
    val = fold_ids(split, fold)
    train = split.loc[split["fold"] != int(fold), "ID"].tolist()
    return train, val


# ---------------------------------------------------------------------------
# Preprocessing: two explicit albumentations steps + inverse mapping
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _longest_transform(max_size: int) -> A.LongestMaxSize:
    return A.LongestMaxSize(max_size=int(max_size), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=8)
def _pad_transform_cached(max_size: int):
    return _pad_transform(int(max_size))


def preprocess_pair(image: np.ndarray, mask: Optional[np.ndarray], max_size: int = IMG_SIZE,
                    augment: Optional[A.Compose] = None):
    """LongestMaxSize(768) -> PadIfNeeded(768, 768, top_left) -> optional augment.

    Returns (image_768, mask_768_or_None, (resized_h, resized_w)).
    The resized size is read from the actual LongestMaxSize output (not computed
    by hand), so unpad_and_resize can never be off by a rounding pixel.
    """
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    if mask is not None and mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    if mask is None:
        r1 = _longest_transform(max_size)(image=image)
        img1 = r1["image"]
        mask1 = None
    else:
        r1 = _longest_transform(max_size)(image=image, mask=mask)
        img1, mask1 = r1["image"], r1["mask"]
    rh, rw = int(img1.shape[0]), int(img1.shape[1])

    if mask1 is None:
        r2 = _pad_transform_cached(max_size)(image=img1)
        img2, mask2 = r2["image"], None
    else:
        r2 = _pad_transform_cached(max_size)(image=img1, mask=mask1)
        img2, mask2 = r2["image"], r2["mask"]

    if augment is not None:
        if mask2 is None:
            img2 = augment(image=img2)["image"]
        else:
            r3 = augment(image=img2, mask=mask2)
            img2, mask2 = r3["image"], r3["mask"]

    if img2.shape[0] != max_size or img2.shape[1] != max_size:
        raise RuntimeError(f"padding failed: got {img2.shape}, expected {(max_size, max_size)}")
    return img2, mask2, (rh, rw)


def unpad_and_resize(prob_768, meta) -> np.ndarray:
    """Slice away top-left padding then bilinearly resize to the original size.

    meta is the dict stored by SegDataset: id, orig_h, orig_w, resized_h,
    resized_w. A 4-tuple (orig_h, orig_w, resized_h, resized_w) or a tensor of
    those values is also accepted.
    """
    if isinstance(meta, dict):
        oh = int(np.asarray(meta["orig_h"]).item())
        ow = int(np.asarray(meta["orig_w"]).item())
        rh = int(np.asarray(meta["resized_h"]).item())
        rw = int(np.asarray(meta["resized_w"]).item())
    elif torch.is_tensor(meta):
        vals = meta.detach().cpu().numpy().astype(np.int64).tolist()
        oh, ow, rh, rw = int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])
    else:
        vals = list(meta)
        oh, ow, rh, rw = int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])

    p = np.asarray(prob_768, dtype=np.float32)
    if p.shape[0] < rh or p.shape[1] < rw:
        raise ValueError(f"prob shape {p.shape} smaller than resized size {(rh, rw)}")
    cropped = np.ascontiguousarray(p[:rh, :rw])
    restored = cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_LINEAR)
    return np.asarray(restored, dtype=np.float32)


# ---------------------------------------------------------------------------
# 8-view D4 TTA (4 rotations x 2 flips), exact torch forward/inverse
# ---------------------------------------------------------------------------
def tta_forward(x: torch.Tensor, view: str) -> torch.Tensor:
    """Forward D4 view on a (B, C, H, W) tensor (square H == W).

    Forward order: rotate by k*90 deg, then optional horizontal flip.
    """
    if view not in D4_VIEW_SPECS:
        raise ValueError(f"unknown D4 view {view!r}")
    k, flip = D4_VIEW_SPECS[view]
    y = torch.rot90(x, k=k, dims=[2, 3]) if k else x
    if flip:
        y = torch.flip(y, dims=[3])
    return y


def tta_inverse(y: torch.Tensor, view: str) -> torch.Tensor:
    """Exact inverse of tta_forward on the same square canvas."""
    if view not in D4_VIEW_SPECS:
        raise ValueError(f"unknown D4 view {view!r}")
    k, flip = D4_VIEW_SPECS[view]
    if flip:
        y = torch.flip(y, dims=[3])
    if k:
        y = torch.rot90(y, k=-k, dims=[2, 3])
    return y


# Backwards-compatible alias.
d4_tensor = tta_forward


# ---------------------------------------------------------------------------
# Torch dataset
# ---------------------------------------------------------------------------
class SegDataset(Dataset):
    """Segmentation dataset returning 768x768 tensors plus original-size meta.

    Masks come from the CSV RLE annotations (or train/masks/*.png if present).
    Training augmentation is applied AFTER padding and is limited to the D4 group
    plus light whole-image JPEG (q in [75, 95], p=0.3).
    """

    def __init__(self, ids: Sequence[str], meta: Dict[str, Tuple[int, int, str]],
                 images_dir: Path, masks_dir: Optional[Path] = None,
                 train_aug: bool = False, size: int = IMG_SIZE,
                 limit: Optional[int] = None, seed: int = 42,
                 fg_crop_prob: float = 0.0, fg_crop_small_boost: bool = False,
                 ood_robust: bool = False):
        self.ids = list(ids)[: int(limit)] if limit else list(ids)
        self.meta = meta
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir) if masks_dir is not None else None
        self.train_aug = bool(train_aug)
        self.size = int(size)
        self.ood_robust = bool(ood_robust)
        self.augment = build_train_aug(ood_robust=self.ood_robust) if self.train_aug else None
        self.seed = int(seed)
        self.fg_crop_prob = float(fg_crop_prob)
        self.fg_crop_small_boost = bool(fg_crop_small_boost)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.ids)

    def _fg_crop(self, img: np.ndarray, mask: np.ndarray):
        """Foreground-biased crop around a random GT anchor (never empty).

        The window side is 50%-100% of min(H, W); the anchor gets +/-35% of the
        side as jitter to avoid always centering the target. The window is
        re-centered on the anchor if the first attempt loses all foreground.
        """
        h, w = mask.shape
        if mask.sum() == 0 or min(h, w) < 16:
            return img, mask
        side = int(round(min(h, w) * self._rng.uniform(0.5, 1.0)))
        side = max(16, min(side, min(h, w)))
        ys, xs = np.nonzero(mask)
        idx = self._rng.randrange(len(ys))
        cy, cx = float(ys[idx]), float(xs[idx])
        jitter_y = self._rng.uniform(-0.35, 0.35) * side
        jitter_x = self._rng.uniform(-0.35, 0.35) * side
        y0 = int(round(cy + jitter_y - side / 2.0))
        x0 = int(round(cx + jitter_x - side / 2.0))
        y0 = max(0, min(h - side, y0))
        x0 = max(0, min(w - side, x0))
        crop_img = img[y0:y0 + side, x0:x0 + side]
        crop_mask = mask[y0:y0 + side, x0:x0 + side]
        if crop_mask.sum() == 0:
            y0 = max(0, min(h - side, int(round(cy - side / 2.0))))
            x0 = max(0, min(w - side, int(round(cx - side / 2.0))))
            crop_img = img[y0:y0 + side, x0:x0 + side]
            crop_mask = mask[y0:y0 + side, x0:x0 + side]
        if crop_mask.sum() == 0:
            return img, mask
        return np.ascontiguousarray(crop_img), np.ascontiguousarray(crop_mask)

    def _load_mask(self, rid: str, h: int, w: int) -> np.ndarray:
        if self.masks_dir is not None and self.masks_dir.exists():
            for ext in (".png", ".webp", ".jpg"):
                p = self.masks_dir / f"{rid}{ext}"
                if p.exists():
                    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if m is None:
                        raise RuntimeError(f"cannot read mask {p}")
                    return (m > 127).astype(np.uint8)
        ann = self.meta[rid][2] if rid in self.meta else ""
        return rle_decode(ann, (h, w))

    def __getitem__(self, index: int):
        rid = self.ids[index]
        h, w, _ann = self.meta[rid]
        img_path = self.images_dir / f"{rid}.webp"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read image {img_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = self._load_mask(rid, h, w)
        if mask.shape != (h, w):
            raise ValueError(f"mask shape {mask.shape} != declared {(h, w)} for {rid}")

        if self.train_aug and self.fg_crop_prob > 0.0:
            p_crop = self.fg_crop_prob
            if self.fg_crop_small_boost and float(mask.mean()) < 0.05:
                p_crop = max(p_crop, 0.85)
            if self._rng.random() < p_crop:
                img, mask = self._fg_crop(img, mask)

        img_p, mask_p, (rh, rw) = preprocess_pair(
            img, mask, max_size=self.size,
            augment=self.augment if self.train_aug else None,
        )

        x = img_p.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1))
        mask_t = (mask_p > 0).astype(np.float32)

        return {
            "image": torch.from_numpy(x),
            "mask": torch.from_numpy(mask_t).unsqueeze(0),
            "meta": {
                "id": rid,
                "orig_h": int(h),
                "orig_w": int(w),
                "resized_h": int(rh),
                "resized_w": int(rw),
            },
            "index": torch.tensor(index, dtype=torch.int64),
        }


def _worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker its own deterministic RNG stream."""
    seed = int(torch.initial_seed() % (2 ** 31)) + int(worker_id)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_rng"):
        info.dataset._rng = random.Random(seed)


def make_loader(ds: Dataset, batch_size: int = 4, shuffle: bool = False,
                num_workers: int = 4, pin_memory: bool = True,
                persistent_workers: bool = True, drop_last: bool = False) -> DataLoader:
    nw = int(num_workers)
    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=nw,
        pin_memory=bool(pin_memory) and torch.cuda.is_available(),
        persistent_workers=bool(persistent_workers) and nw > 0,
        drop_last=bool(drop_last),
        prefetch_factor=2 if nw > 0 else None,
        worker_init_fn=_worker_init_fn if nw > 0 else None,
    )


# ---------------------------------------------------------------------------
# CLI: build / inspect splits
# ---------------------------------------------------------------------------
def _main() -> int:
    ap = argparse.ArgumentParser(description="Dataset utilities (splits / inspection)")
    ap.add_argument("--make-splits", "--make_splits", action="store_true",
                    help="build or validate splits/folds.csv")
    ap.add_argument("--force", action="store_true", help="rebuild split CSV even if present")
    ap.add_argument("--data-dir", "--data_dir", default=None)
    ap.add_argument("--split-csv", "--split_csv", default=None)
    ap.add_argument("--num-folds", "--num_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inspect", action="store_true", help="print dataset/split diagnostics")
    args = ap.parse_args()

    paths = dataset_paths(args.data_dir)
    print(f"[dataset] data dir: {paths['root']}")
    print(f"[dataset] train images: {paths['train_images']} exists={paths['train_images'].exists()}")
    print(f"[dataset] test images : {paths['test_images']} exists={paths['test_images'].exists()}")

    if args.make_splits:
        split_path = Path(args.split_csv) if args.split_csv else SPLIT_CSV
        df = build_split_csv(args.data_dir, force=args.force, n_folds=args.num_folds,
                             seed=args.seed, split_path=split_path)
        print(df.groupby("fold").size().to_string())
    if args.inspect:
        meta = load_train_meta(args.data_dir)
        print(f"[dataset] train rows: {len(meta)}")
        print(meta.groupby("area_bucket").size().to_string())
        split = load_split(args.data_dir, Path(args.split_csv) if args.split_csv else None)
        print("[dataset] fold sizes:")
        print(split.groupby("fold").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
