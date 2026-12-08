"""Deterministic unit tests for the CS5489 AI-edit segmentation pipeline.

Run:  python -m pytest tests/test_pipeline.py -v

Hard requirements covered:
  1. test_official_metric_edge_cases   - perfect / disjoint / empty-GT boundaries
                                         and hand-computed partial overlap;
  2. test_pad_unpad_alignment          - LongestMaxSize + top-left Pad and the
                                         inverse mapping on 513x800 and 900x420
                                         with features at four corners + centre;
  3. test_d4_tta_roundtrip             - 4-view D4 forward/inverse is exactly 0.0;
  4. test_rle_roundtrip                - random / all-zero / all-one masks match an
                                         independent reference column-major encoder
                                         byte for byte.
Plus hysteresis, loss asymmetry, bucket diagnostics and preprocessing helpers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataset as D  # noqa: E402
import metrics_and_loss as M  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Official metric edge cases
# ---------------------------------------------------------------------------
def test_official_metric_edge_cases():
    z = np.zeros((8, 8), dtype=np.uint8)
    o = np.ones((8, 8), dtype=np.uint8)
    block = z.copy()
    block[2:4, 2:4] = 1

    # perfect overlap
    m = M.compute_image_metrics(block, block)
    assert m["iou"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["official_score"] == pytest.approx(1.0)

    # disjoint non-empty masks
    gt = z.copy()
    gt[5:, 5:] = 1
    m = M.compute_image_metrics(block, gt)
    assert m["iou"] == pytest.approx(0.0)
    assert m["recall"] == pytest.approx(0.0)
    assert m["official_score"] == pytest.approx(0.0)

    # empty GT + empty prediction -> perfect
    m = M.compute_image_metrics(z, z)
    assert (m["iou"], m["recall"], m["official_score"]) == (1.0, 1.0, 1.0)

    # empty GT + non-empty prediction -> IoU 0, Recall 1 (spec convention)
    m = M.compute_image_metrics(block, z)
    assert m["iou"] == pytest.approx(0.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["official_score"] == pytest.approx(0.3)
    assert m["gt_area_frac"] == pytest.approx(0.0)

    # hand-computed partial overlap: gt 4 px, pred 4 px, 1 px overlap
    gt2 = z.copy()
    gt2[0:2, 0:2] = 1
    pred2 = z.copy()
    pred2[1:3, 1:3] = 1
    m = M.compute_image_metrics(pred2, gt2)
    assert m["iou"] == pytest.approx(1.0 / 7.0)
    assert m["recall"] == pytest.approx(1.0 / 4.0)
    assert m["official_score"] == pytest.approx(0.7 * (1.0 / 7.0) + 0.3 * 0.25)

    # evaluate_dataset aggregation + official 0.7/0.3 weighting
    preds = [block, z, pred2]
    gts = [block, z, gt2]
    out = M.evaluate_dataset(preds, gts)
    expected_iou = (1.0 + 1.0 + 1.0 / 7.0) / 3.0
    expected_rec = (1.0 + 1.0 + 0.25) / 3.0
    assert out["mean_iou"] == pytest.approx(expected_iou)
    assert out["mean_recall"] == pytest.approx(expected_rec)
    assert out["official_score"] == pytest.approx(0.7 * expected_iou + 0.3 * expected_rec)
    assert out["n"] == 3

    # bucket labels and counts: 20x20 images -> 0%, 1/400=0.25%, 4/400=1%,
    # 60/400=15%, 320/400=80%
    def _mask(n_pix):
        m_ = np.zeros((20, 20), dtype=np.uint8)
        m_.flat[:n_pix] = 1
        return m_
    gts_b = [_mask(0), _mask(1), _mask(12), _mask(60), _mask(320)]
    out_b = M.evaluate_dataset(gts_b, gts_b)
    assert out_b["buckets"]["0%"]["n"] == 1
    assert out_b["buckets"]["(0, 2%)"]["n"] == 1
    assert out_b["buckets"]["[2%, 10%)"]["n"] == 1
    assert out_b["buckets"]["[10%, 30%)"]["n"] == 1
    assert out_b["buckets"]["[30%, 100%]"]["n"] == 1
    for label in M.BUCKET_LABELS:
        assert out_b["buckets"][label]["official_score"] == pytest.approx(1.0)
    assert M.area_bucket_name(0.0) == "0%"
    assert M.area_bucket_name(0.019) == "(0, 2%)"
    assert M.area_bucket_name(0.10) == "[10%, 30%)"
    assert M.area_bucket_name(0.30) == "[30%, 100%]"


# ---------------------------------------------------------------------------
# 2. LongestMaxSize + Pad / inverse alignment on non-square images
# ---------------------------------------------------------------------------
def _blocks_mask(h: int, w: int, size: int = 40, margin: int = 20):
    mask = np.zeros((h, w), dtype=np.uint8)
    coords = [
        (margin, margin),
        (margin, w - margin - size),
        (h - margin - size, margin),
        (h - margin - size, w - margin - size),
        (h // 2 - size // 2, w // 2 - size // 2),
    ]
    for y, x in coords:
        mask[y:y + size, x:x + size] = 1
    return mask, coords, size


@pytest.mark.parametrize("h,w", [(513, 800), (900, 420)])
def test_pad_unpad_alignment(h, w):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask, coords, size = _blocks_mask(h, w)

    padded_img, padded_mask, (rh, rw) = D.preprocess_pair(img, mask, max_size=768)
    assert padded_img.shape == (768, 768, 3)
    assert padded_mask.shape == (768, 768)
    assert 1 <= rh <= 768 and 1 <= rw <= 768
    assert max(rh, rw) == 768
    # top-left padding is exactly zero
    if rh < 768:
        assert int(padded_img[rh:, :, :].max()) == 0
        assert int(padded_mask[rh:, :].max()) == 0
    if rw < 768:
        assert int(padded_img[:, rw:, :].max()) == 0
        assert int(padded_mask[:, rw:].max()) == 0

    back = D.unpad_and_resize(padded_mask.astype(np.float32), {
        "orig_h": h, "orig_w": w, "resized_h": rh, "resized_w": rw,
    })
    assert back.shape == (h, w)
    pred = back > 0.5
    iou = np.logical_and(pred, mask > 0).sum() / max(1, np.logical_or(pred, mask > 0).sum())
    assert iou > 0.90, f"IoU after round-trip too low: {iou}"

    # every corner/centre feature keeps its position (centroid error <= 2 px)
    for (y, x) in coords:
        ys0, xs0 = np.nonzero(mask[y:y + size, x:x + size])
        ys1, xs1 = np.nonzero(pred[y:y + size, x:x + size])
        assert ys1.size > 0, f"feature at {(y, x)} disappeared"
        cy0, cx0 = ys0.mean() + y, xs0.mean() + x
        cy1, cx1 = ys1.mean() + y, xs1.mean() + x
        assert abs(cy0 - cy1) <= 2.0 and abs(cx0 - cx1) <= 2.0, ((y, x), (cy0, cx0), (cy1, cx1))

    # anything in the padding area must be discarded
    dirty = np.zeros((768, 768), dtype=np.float32)
    dirty[:rh, :rw] = padded_mask[:rh, :rw].astype(np.float32)
    dirty[rh:, :] = 5.0
    dirty[:, rw:] = 5.0
    clean = D.unpad_and_resize(dirty, (h, w, rh, rw))
    assert clean.shape == (h, w)
    assert clean.max() <= 1.0001

    # meta accepted as dict / tensor / tuple
    for meta in ({"orig_h": h, "orig_w": w, "resized_h": rh, "resized_w": rw},
                 torch.tensor([h, w, rh, rw], dtype=torch.int64),
                 (h, w, rh, rw)):
        assert D.unpad_and_resize(padded_mask.astype(np.float32), meta).shape == (h, w)


# ---------------------------------------------------------------------------
# 3. D4 TTA exact round-trip
# ---------------------------------------------------------------------------
def test_d4_tta_roundtrip():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 768, 768)
    assert not torch.allclose(x, torch.flip(x, dims=[3]))  # non-symmetric input
    # PLAN.md 4.4: full dihedral group, 4 rotations x 2 flips = 8 views.
    assert len(D.D4_VIEWS) == 8
    for view in D.D4_VIEWS:
        y = D.tta_forward(x, view)
        z = D.tta_inverse(y, view)
        max_err = float(torch.max(torch.abs(z - x)).item())
        assert max_err == 0.0, f"D4 round-trip not exact for {view}: {max_err}"
    assert torch.equal(D.tta_forward(x, "hflip_rot0"), torch.flip(x, dims=[3]))
    assert torch.equal(D.tta_forward(x, "rot90"), torch.rot90(x, k=1, dims=[2, 3]))
    assert torch.equal(D.tta_forward(x, "hflip_rot90"),
                       torch.flip(torch.rot90(x, k=1, dims=[2, 3]), dims=[3]))
    assert torch.equal(D.tta_forward(x, "rot180"), torch.rot90(x, k=2, dims=[2, 3]))
    assert torch.equal(D.tta_inverse(D.tta_forward(x, "rot270"), "rot270"), x)


# ---------------------------------------------------------------------------
# 4. RLE round-trip vs independent reference implementation
# ---------------------------------------------------------------------------
def _reference_rle(mask: np.ndarray) -> str:
    flat = np.asarray(mask).ravel(order="F")
    runs = []
    i, n = 0, flat.size
    while i < n:
        if flat[i]:
            j = i
            while j < n and flat[j]:
                j += 1
            runs.append(f"{i + 1} {j - i}")
            i = j
        else:
            i += 1
    return " ".join(runs)


def test_rle_roundtrip():
    rng = np.random.default_rng(1)
    for h, w in [(1, 1), (3, 7), (64, 48), (128, 256)]:
        for density in (0.0, 0.05, 0.5, 1.0):
            mask = (rng.random((h, w)) < density).astype(np.uint8)
            enc = M.rle_encode(mask)
            assert enc == _reference_rle(mask), (h, w, density)
            dec = M.rle_decode(enc, (h, w))
            assert dec.shape == (h, w)
            assert np.array_equal(dec.astype(bool), mask.astype(bool))
            # both call styles supported
            assert np.array_equal(M.rle_decode(enc, h, w), dec)

    zeros = np.zeros((17, 23), np.uint8)
    ones = np.ones((17, 23), np.uint8)
    assert M.rle_encode(zeros) == ""
    assert M.rle_decode("", (17, 23)).sum() == 0
    assert M.rle_encode(ones) == f"1 {17 * 23}"
    assert np.array_equal(M.rle_decode(f"1 {17 * 23}", (17, 23)), ones)

    # column-major 1-indexed orientation checks
    h, w = 10, 7
    m = np.zeros((h, w), np.uint8)
    m[0, 0] = 1
    assert M.rle_encode(m) == "1 1"
    m = np.zeros((h, w), np.uint8)
    m[1, 0] = 1
    assert M.rle_encode(m) == "2 1"
    m = np.zeros((h, w), np.uint8)
    m[0, 1] = 1
    assert M.rle_encode(m) == f"{h + 1} 1"
    with pytest.raises(ValueError):
        M.rle_decode("1", (h, w))
    with pytest.raises(ValueError):
        M.rle_decode(f"{h * w + 1} 2", (h, w))


# ---------------------------------------------------------------------------
# Extra tests: hysteresis / loss / precompute interface
# ---------------------------------------------------------------------------
def test_hysteresis_semantics():
    prob = np.zeros((40, 40), dtype=np.float32)
    prob[5:15, 5:15] = 0.9
    prob[20:24, 20:24] = 0.35
    prob[30, 30] = 0.30
    out = M.apply_hysteresis(prob, t_high=0.5, t_low=0.2, min_area=0)
    assert out.dtype == np.uint8
    assert out[5:15, 5:15].all()
    assert int(out.sum()) == 100

    prob2 = np.zeros((40, 40), dtype=np.float32)
    prob2[5:15, 5:15] = 0.9
    prob2[20:22, 20:22] = 0.9
    out2 = M.apply_hysteresis(prob2, t_high=0.5, t_low=0.2, min_area=10)
    assert out2[5:15, 5:15].all()
    assert not out2[20:22, 20:22].any()

    ring = np.zeros((20, 20), dtype=np.float32)
    ring[3:17, 3:17] = 0.9
    ring[8:12, 8:12] = 0.0
    filled = M.apply_hysteresis(ring, t_high=0.5, t_low=0.2, fill_holes=True)
    assert filled[8:12, 8:12].all()

    comp = M.precompute_low_components(prob, 0.2)
    assert set(comp.keys()) >= {"labels", "stats", "n", "t_low", "areas", "max_prob"}
    assert int(comp["n"]) >= 3
    # precompute-driven selection must match the full hysteresis implementation
    labels = comp["labels"]
    areas, max_prob = comp["areas"], comp["max_prob"]
    for high, min_area in ((0.5, 0), (0.5, 10), (0.8, 0)):
        keep = (max_prob > high) & (areas >= min_area)
        valid = np.nonzero(keep)[0] + 1
        mask = np.isin(labels, valid).astype(np.uint8)
        direct = M.apply_hysteresis(prob, t_high=high, t_low=0.2, min_area=min_area)
        assert np.array_equal(mask, direct)


def test_tversky_loss_and_buckets():
    loss_fn = M.SamplewiseTverskyBCELoss(alpha=0.3, beta=0.7, bce_weight=0.5)
    target = torch.zeros((1, 1, 10, 10))
    target[:, :, :5, :] = 1.0
    l_fn = float(loss_fn(torch.full_like(target, -6.0), target))
    l_fp = float(loss_fn(torch.full_like(target, 6.0), target))
    assert l_fn > l_fp

    logits = torch.randn((2, 1, 32, 32), requires_grad=True)
    target2 = (torch.rand((2, 1, 32, 32)) > 0.7).float()
    total = loss_fn(logits, target2)
    total.backward()
    assert np.isfinite(float(total.detach()))
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # components recorded for logging
    parts = loss_fn.last_parts
    assert np.isfinite(parts["bce"]) and np.isfinite(parts["tversky"])


def test_preprocess_dirty_padding_and_geometry():
    # square image keeps its size
    img = np.zeros((768, 768, 3), np.uint8)
    m = np.zeros((768, 768), np.uint8)
    _, _, (rh, rw) = D.preprocess_pair(img, m, 768)
    assert (rh, rw) == (768, 768)
    # extreme aspect ratio stays >= 1 px
    img2 = np.zeros((4000, 100, 3), np.uint8)
    m2 = np.zeros((4000, 100), np.uint8)
    _, _, (rh2, rw2) = D.preprocess_pair(img2, m2, 768)
    assert (rh2, rw2) == (768, 19)
