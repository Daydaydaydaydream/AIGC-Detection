"""Generic 2D sliding-window inference with Gaussian overlap blending.

The caller supplies a batch prediction callback:
    predict_fn(tiles: np.ndarray[B, H, W, 3]) -> np.ndarray[B, H, W] probabilities

Any H x W image is supported (including H/W not divisible by the stride); the
image is reflection-padded, tiled, predicted in batches, blended with a 2D
Gaussian importance map, and cropped back to the original size.
"""
from __future__ import annotations

from typing import Callable, List

import cv2
import numpy as np


def gaussian_importance_map(tile_size: int, sigma_frac: float = 0.25) -> np.ndarray:
    """2D Gaussian weights centered on the tile; strictly positive everywhere."""
    tile_size = int(tile_size)
    sigma = max(1.0, float(tile_size) * float(sigma_frac))
    yy, xx = np.mgrid[0:tile_size, 0:tile_size].astype(np.float32)
    cy = cx = (tile_size - 1) / 2.0
    w = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)))
    w = np.maximum(w, 1e-6)
    return w.astype(np.float32)


def _tile_starts(length: int, tile: int, stride: int) -> List[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, max(1, stride)))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return sorted(set(starts))


def sliding_window_predict(predict_fn: Callable[[np.ndarray], np.ndarray],
                           image: np.ndarray, tile_size: int = 768,
                           overlap: float = 0.25, batch_size: int = 4) -> np.ndarray:
    """Predict a full-resolution probability map with Gaussian-weighted tiles.

    Parameters
    ----------
    predict_fn : callable
        Takes a uint8 RGB batch (B, tile, tile, 3) and returns (B, tile, tile)
        probabilities (float).
    image : np.ndarray
        HWC uint8 RGB image.
    tile_size : int
    overlap : float
        Fractional overlap in [0, 0.75); stride = round(tile_size * (1-overlap)).
    batch_size : int

    Returns
    -------
    prob : np.ndarray (H, W) float32
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be HWC RGB, got {image.shape}")
    tile = int(tile_size)
    if tile < 16:
        raise ValueError("tile_size must be >= 16")
    overlap = float(overlap)
    if not 0.0 <= overlap < 0.9:
        raise ValueError("overlap must be in [0, 0.9)")
    stride = max(1, int(round(tile * (1.0 - overlap))))
    h, w = image.shape[:2]
    pad_h = max(0, tile - h)
    pad_w = max(0, tile - w)
    if pad_h or pad_w:
        padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        padded = image
    ph, pw = padded.shape[:2]
    starts_y = _tile_starts(ph, tile, stride)
    starts_x = _tile_starts(pw, tile, stride)
    weight = gaussian_importance_map(tile)
    acc = np.zeros((ph, pw), dtype=np.float64)
    wsum = np.zeros((ph, pw), dtype=np.float64)

    coords = [(y, x) for y in starts_y for x in starts_x]
    for begin in range(0, len(coords), max(1, int(batch_size))):
        chunk = coords[begin:begin + max(1, int(batch_size))]
        tiles = np.stack([padded[y:y + tile, x:x + tile] for y, x in chunk], axis=0)
        probs = np.asarray(predict_fn(tiles), dtype=np.float32)
        if probs.shape != (len(chunk), tile, tile):
            raise ValueError(f"predict_fn returned {probs.shape}, expected {(len(chunk), tile, tile)}")
        for j, (y, x) in enumerate(chunk):
            acc[y:y + tile, x:x + tile] += probs[j].astype(np.float64) * weight
            wsum[y:y + tile, x:x + tile] += weight
    out = (acc / np.maximum(wsum, 1e-8)).astype(np.float32)
    return out[:h, :w]
