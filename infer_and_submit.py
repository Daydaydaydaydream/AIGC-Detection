"""OOF post-processing search and test-set submission.

Stage 1 (--mode search): stream original-size OOF probability maps and search
only on validation folds (zero data leakage):
  (a) architecture fusion weight w in [0, 1] step 0.05 at thr=0.40:
      fused = w * p_segformer + (1 - w) * p_convnext
  (b) single threshold baseline 0.20..0.55 step 0.02
  (c) hysteresis grid t_low in [0.20..0.40], t_high in [0.40..0.60]
      (t_high > t_low), min_area in [0, 32, 64, 128, 256]; one connected-
      component pass per t_low is reused via precompute_low_components.
      fill_holes=True is evaluated as a cheap refinement of the winner.
The winner is written to outputs/best_postproc.json together with single-model
vs fused comparisons and the per-area-bucket diagnostics.

Stage 2 (--mode submit): 4-view D4 TTA for every trained arch/fold on the 500
test images -> equal-weight average within arch -> weighted fusion across arch
-> best post-processing -> outputs/submission.csv, then a hard read-back check
(500 rows, exact header, no NaN, every RLE decodes to the official test shape).
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

import dataset as D
from dataset import (
    D4_VIEWS,
    SegDataset,
    load_split,
    load_test_meta,
    load_train_meta,
    make_loader,
    meta_lookup,
    tta_forward,
    tta_inverse,
)
from inference.sliding_window import sliding_window_predict
from metrics_and_loss import (
    apply_hysteresis,
    apply_postproc,
    compute_image_metrics,
    precompute_low_components,
    rle_decode,
    rle_encode,
    summarize_metrics,
)
from train import build_model, predict_tta_to_dir
from models.aux_cls import AuxClsWrapper

DEFAULT_ARCHS = ["segformer_b4", "convnext_base"]
FUSION_THRESHOLD = 0.40
SINGLE_THRESHOLDS = [round(0.20 + 0.02 * i, 3) for i in range(18)] + [0.55]
T_LOWS = [0.20, 0.25, 0.30, 0.35, 0.40]
T_HIGHS = [0.40, 0.45, 0.50, 0.55, 0.60]
MIN_AREAS = [0, 32, 64, 128, 256]


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------
def discover_oof(outputs: Path, archs: Sequence[str], allow_partial: bool = False,
                 verbose: bool = True) -> Dict[str, Dict[int, Path]]:
    """Return {arch: {fold: oof_dir}} for folds that contain probability maps.

    Primary layout (PLAN.md section 4.3): outputs/{arch}_fold{k}/oof/*.npy.
    The legacy outputs/oof/{arch}/fold{k}/ layout is still accepted.
    """
    root = Path(outputs)
    found: Dict[str, Dict[int, Path]] = {}
    for d in sorted(root.glob("*_fold*")):
        if not d.is_dir():
            continue
        try:
            arch, fold_part = d.name.rsplit("_fold", 1)
            k = int(fold_part)
        except ValueError:
            continue
        if arch not in archs:
            continue
        oof_dir = d / "oof"
        if oof_dir.is_dir() and len(list(oof_dir.glob("*.npy"))) > 0:
            found.setdefault(arch, {})[k] = oof_dir
    # Backwards-compatible legacy layout.
    legacy_root = root / "oof"
    for arch in archs:
        arch_dir = legacy_root / arch
        if not arch_dir.exists():
            continue
        for d in sorted(arch_dir.glob("fold*")):
            if not d.is_dir():
                continue
            try:
                k = int(d.name.replace("fold", ""))
            except ValueError:
                continue
            if len(list(d.glob("*.npy"))) > 0:
                found.setdefault(arch, {}).setdefault(k, d)
    if verbose:
        for arch, folds in sorted(found.items()):
            print(f"[oof] {arch}: folds {sorted(folds)} "
                  f"({', '.join(str(len(list(folds[k].glob('*.npy')))) for k in sorted(folds))} imgs)")
    if not found:
        raise FileNotFoundError(f"no OOF probability maps under {root} (expected "
                                f"outputs/{{arch}}_fold{{k}}/oof/*.npy)")
    return found


def _present_ids(oof_dir: Path) -> set:
    return {p.stem for p in Path(oof_dir).glob("*.npy")}


def resolve_search_ids(avail: Dict[str, Dict[int, Path]], split: pd.DataFrame,
                       requested_folds: Optional[Sequence[int]],
                       allow_partial: bool) -> Tuple[List[int], Dict[int, List[str]]]:
    """Choose common folds and IDs covered by every architecture in avail."""
    all_folds = set.intersection(*[set(v.keys()) for v in avail.values()])
    if requested_folds:
        all_folds = all_folds & set(int(f) for f in requested_folds)
    folds = sorted(all_folds)
    if not folds:
        raise RuntimeError("no common fold with OOF probability maps for all architectures")
    per_fold: Dict[int, List[str]] = {}
    fold_ids = split.groupby("fold")["ID"].apply(list).to_dict()
    present = {a: {k: _present_ids(d) for k, d in avail[a].items()} for a in avail}
    for k in folds:
        candidates = [str(x) for x in fold_ids.get(k, [])]
        if allow_partial:
            ids = [rid for rid in candidates if all(rid in present[a][k] for a in avail)]
        else:
            missing = [rid for rid in candidates if any(rid not in present[a][k] for a in avail)]
            if missing:
                raise RuntimeError(
                    f"fold {k}: {len(missing)} validation images missing OOF files "
                    f"(use --allow-partial-oof for debugging)")
            ids = candidates
        per_fold[k] = ids
    return folds, per_fold


def stratified_subset(ids: List[str], split: pd.DataFrame, max_n: int) -> List[str]:
    """Evenly spaced subset ordered by GT area fraction (keeps bucket coverage)."""
    if max_n <= 0 or len(ids) <= max_n:
        return list(ids)
    area = split.set_index("ID")["area_frac"].to_dict()
    ordered = sorted(ids, key=lambda rid: (float(area.get(rid, 0.0)), rid))
    idx = np.linspace(0, len(ordered) - 1, num=max_n)
    return [ordered[int(round(i))] for i in sorted({int(round(i)) for i in idx})]


# ---------------------------------------------------------------------------
# Search: architecture fusion weight
# ---------------------------------------------------------------------------
def _binary_stats(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    m = compute_image_metrics(pred, gt)
    return float(m["iou"]), float(m["recall"])


def search_fusion_weight(avail, folds, per_fold_ids, meta,
                         step: float = 0.05, threshold: float = FUSION_THRESHOLD,
                         verbose: bool = True) -> Dict[str, object]:
    archs = sorted(avail.keys())
    if len(archs) == 1:
        print(f"[fusion] only one architecture available ({archs[0]}); w=1.0")
        return {"weights": {archs[0]: 1.0}, "table": [], "archs": archs}
    assert len(archs) == 2, "fusion search supports one or two architectures"
    # Follow the spec exactly: fused = w * p_segformer + (1 - w) * p_convnext.
    seg_name = "segformer_b4" if "segformer_b4" in archs else archs[0]
    conv_name = [a for a in archs if a != seg_name][0]
    w_grid = [round(float(w), 4) for w in np.arange(0.0, 1.0 + 1e-9, step)]
    sums = {w: np.zeros(3, dtype=np.float64) for w in w_grid}
    n = 0
    for k in folds:
        for rid in per_fold_ids[k]:
            pa = np.load(avail[seg_name][k] / f"{rid}.npy").astype(np.float32)
            pb = np.load(avail[conv_name][k] / f"{rid}.npy").astype(np.float32)
            oh, ow, ann = meta[rid]
            gt = rle_decode(ann, (oh, ow)).astype(bool)
            for w in w_grid:
                iou, rec = _binary_stats((w * pa + (1.0 - w) * pb) > float(threshold), gt)
                sums[w] += np.array([iou, rec, 0.7 * iou + 0.3 * rec])
            n += 1
        if verbose:
            print(f"[fusion] fold {k}: {len(per_fold_ids[k])} images (running n={n})", flush=True)
    table = [{"w_segformer": w,
              "mean_iou": float(sums[w][0] / max(1, n)),
              "mean_recall": float(sums[w][1] / max(1, n)),
              "official_score": float(sums[w][2] / max(1, n))} for w in w_grid]
    best = max(table, key=lambda r: r["official_score"])
    w = float(best["w_segformer"])
    weights = {seg_name: w, conv_name: 1.0 - w}
    if verbose:
        print(f"[fusion] weight sweep at threshold {threshold:.2f} (n={n}):")
        for row in table:
            marker = "  <- best" if row["w_segformer"] == w else ""
            print(f"  w_seg={row['w_segformer']:.2f} iou={row['mean_iou']:.5f} "
                  f"recall={row['mean_recall']:.5f} score={row['official_score']:.5f}{marker}")
        print(f"[fusion] single-model scores @t={threshold:.2f}: "
              f"{seg_name}={table[-1]['official_score']:.5f} "
              f"{conv_name}={table[0]['official_score']:.5f}")
    return {"weights": weights, "table": table, "archs": archs, "n": n,
            "threshold": float(threshold)}


# ---------------------------------------------------------------------------
# Search: post-processing grid (single + hysteresis)
# ---------------------------------------------------------------------------
def _fused_prob(avail, weights: Dict[str, float], k: int, rid: str) -> np.ndarray:
    acc = None
    for arch, w in weights.items():
        if w <= 0:
            continue
        p = np.load(avail[arch][k] / f"{rid}.npy").astype(np.float32)
        acc = (w * p) if acc is None else (acc + w * p)
    if acc is None:  # pragma: no cover
        raise RuntimeError("all fusion weights are zero")
    return acc


def _single_candidates(prob: np.ndarray, gt: np.ndarray) -> Dict[Tuple, Tuple[float, float]]:
    out = {}
    for t in SINGLE_THRESHOLDS:
        out[("single", float(t), 0.0, 0, False)] = _binary_stats(prob > t, gt)
    return out


def _hysteresis_candidates(prob: np.ndarray, gt: np.ndarray) -> Dict[Tuple, Tuple[float, float]]:
    """Exact hysteresis grid from ONE connected-component pass per t_low."""
    out: Dict[Tuple, Tuple[float, float]] = {}
    gsum = float(gt.sum())
    for low in T_LOWS:
        # Reuse one labelling per t_low; areas + per-component max confidence are
        # precomputed so no per-candidate full-image pass is needed.
        comp = precompute_low_components(prob, low)
        labels = comp["labels"]
        n = int(comp["n"])
        if n <= 1:
            for high in T_HIGHS:
                if high <= low:
                    continue
                for area in MIN_AREAS:
                    out[("hysteresis", float(low), float(high), int(area), False)] = (
                        (1.0, 1.0) if gsum == 0 else (0.0, 0.0))
            continue
        areas = np.asarray(comp["areas"], dtype=np.float64)
        max_prob = np.asarray(comp["max_prob"], dtype=np.float32)
        inter = (np.bincount(labels[gt], minlength=n)[1:].astype(np.float64)
                 if gsum > 0 else np.zeros(n - 1, dtype=np.float64))
        for high in T_HIGHS:
            if high <= low:
                continue
            high_ok = max_prob > float(high)
            for area in MIN_AREAS:
                keep = high_ok if area <= 0 else (high_ok & (areas >= area))
                pa = float(areas[keep].sum())
                it = float(inter[keep].sum())
                if gsum == 0:
                    iou = 1.0 if pa == 0 else 0.0
                    rec = 1.0
                else:
                    union = pa + gsum - it
                    iou = it / union if union > 0 else 0.0
                    rec = it / gsum
                out[("hysteresis", float(low), float(high), int(area), False)] = (float(iou), float(rec))
    return out


def search_postproc(avail, folds, per_fold_ids, meta, weights: Dict[str, float],
                    verbose: bool = True) -> Dict[str, object]:
    sums: Dict[Tuple, np.ndarray] = {}
    n = 0
    for k in folds:
        for rid in per_fold_ids[k]:
            prob = _fused_prob(avail, weights, k, rid)
            oh, ow, ann = meta[rid]
            gt = rle_decode(ann, (oh, ow)).astype(bool)
            candidates = _single_candidates(prob, gt)
            candidates.update(_hysteresis_candidates(prob, gt))
            for key, (iou, rec) in candidates.items():
                sums.setdefault(key, np.zeros(3, dtype=np.float64))
                sums[key] += np.array([iou, rec, 0.7 * iou + 0.3 * rec])
            n += 1
        if verbose:
            print(f"[postproc] fold {k}: {len(per_fold_ids[k])} images (running n={n})", flush=True)

    rows = []
    for key, s in sums.items():
        mode, a, b, c, fill = key
        rows.append({
            "mode": mode,
            "threshold": float(a) if mode == "single" else 0.0,
            "t_low": float(a) if mode == "hysteresis" else 0.0,
            "t_high": float(b) if mode == "hysteresis" else 0.0,
            "min_area": int(c) if mode == "hysteresis" else 0,
            "fill_holes": bool(fill),
            "mean_iou": float(s[0] / n),
            "mean_recall": float(s[1] / n),
            "official_score": float(s[2] / n),
        })
    rows.sort(key=lambda r: r["official_score"], reverse=True)
    best_single = max((r for r in rows if r["mode"] == "single"), key=lambda r: r["official_score"])
    best_hyst = max((r for r in rows if r["mode"] == "hysteresis"), key=lambda r: r["official_score"])
    best = best_hyst if best_hyst["official_score"] > best_single["official_score"] + 5e-4 else best_single

    # Cheap fill_holes refinement of the hysteresis winner (one mask per image).
    if best["mode"] == "hysteresis":
        scorer = np.zeros(3, dtype=np.float64)
        m = 0
        for k in folds:
            for rid in per_fold_ids[k]:
                prob = _fused_prob(avail, weights, k, rid)
                oh, ow, ann = meta[rid]
                gt = rle_decode(ann, (oh, ow)).astype(bool)
                pred = apply_hysteresis(prob, t_high=best["t_high"], t_low=best["t_low"],
                                        min_area=best["min_area"], fill_holes=True)
                iou, rec = _binary_stats(pred, gt)
                scorer += np.array([iou, rec, 0.7 * iou + 0.3 * rec])
                m += 1
        filled = dict(best)
        filled["fill_holes"] = True
        filled["mean_iou"] = float(scorer[0] / max(1, m))
        filled["mean_recall"] = float(scorer[1] / max(1, m))
        filled["official_score"] = float(scorer[2] / max(1, m))
        if filled["official_score"] > best["official_score"]:
            print(f"[postproc] fill_holes=True improves hysteresis: "
                  f"{best['official_score']:.5f} -> {filled['official_score']:.5f}")
            best = filled
        else:
            print(f"[postproc] fill_holes=True not better ({filled['official_score']:.5f} "
                  f"<= {best['official_score']:.5f}); keeping fill_holes=False")

    if verbose:
        print(f"[postproc] searched {len(rows)} candidates on {n} OOF images")
        print(f"[postproc] best single: score={best_single['official_score']:.5f} "
              f"(t={best_single['threshold']:.3f})")
        print(f"[postproc] best overall: {best['mode']} score={best['official_score']:.5f} "
              f"t_high={best['t_high']:.3f} t_low={best['t_low']:.3f} "
              f"min_area={best['min_area']} fill_holes={best['fill_holes']} "
              f"t={best['threshold']:.3f}")
        print("[postproc] top 10 candidates:")
        for r in rows[:10]:
            print("  {mode:10s} t={threshold:.3f} t_low={t_low:.3f} t_high={t_high:.3f} "
                  "min_area={min_area:5d} fill={fill_holes} iou={mean_iou:.5f} "
                  "recall={mean_recall:.5f} score={official_score:.5f}".format(**r))
        print(f"[postproc] single-threshold vs hysteresis: "
              f"single={best_single['official_score']:.5f} hysteresis={best_hyst['official_score']:.5f}")
    return {"best": best, "rows": rows, "n": n, "best_single": best_single,
            "best_hysteresis": best_hyst}


# ---------------------------------------------------------------------------
# Final evaluation with bucket diagnostics
# ---------------------------------------------------------------------------
def evaluate_config(avail, folds, per_fold_ids, meta, weights, best_cfg,
                    verbose: bool = True) -> Dict[str, object]:
    mode = best_cfg["mode"]
    ious, recalls, fracs, pred_fracs, nonempty = [], [], [], [], []
    for k in folds:
        for rid in per_fold_ids[k]:
            prob = _fused_prob(avail, weights, k, rid)
            oh, ow, ann = meta[rid]
            gt = rle_decode(ann, (oh, ow)).astype(bool)
            pred = apply_postproc(prob, mode=mode, threshold=best_cfg["threshold"],
                                  t_high=best_cfg["t_high"], t_low=best_cfg["t_low"],
                                  min_area=best_cfg["min_area"],
                                  fill_holes=bool(best_cfg.get("fill_holes", False)))
            m = compute_image_metrics(pred, gt)
            ious.append(m["iou"])
            recalls.append(m["recall"])
            fracs.append(m["gt_area_frac"])
            pred_fracs.append(float(pred.sum()) / float(oh * ow))
            nonempty.append(bool(pred.any()))
    summary = summarize_metrics(ious, recalls, fracs)
    overall = {
        "n": int(summary["n"]),
        "mean_iou": float(summary["mean_iou"]),
        "mean_recall": float(summary["mean_recall"]),
        "official_score": float(summary["official_score"]),
        "nonempty_rate": float(np.mean(nonempty)) if nonempty else 0.0,
        "mean_pred_area_frac": float(np.mean(pred_fracs)) if pred_fracs else 0.0,
        "mean_gt_area_frac": float(np.mean(fracs)) if fracs else 0.0,
    }
    buckets = summary["buckets"]
    if verbose:
        print("[diagnostics] overall: " + " ".join(
            f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in overall.items() if k != "n")
            + f" n={overall['n']}")
        print("[diagnostics] per GT area bucket:")
        print("  {:12s} {:>5s} {:>9s} {:>9s} {:>9s}".format("bucket", "n", "iou", "recall", "score"))
        for name, row in buckets.items():
            if row.get("n", 0) == 0:
                print("  {:12s} {:>5d}".format(name, 0))
                continue
            print("  {:12s} {:>5d} {:>9.5f} {:>9.5f} {:>9.5f}".format(
                name, row["n"], row["mean_iou"], row["mean_recall"], row["official_score"]))
    return {"overall": overall, "buckets": buckets}


# ---------------------------------------------------------------------------
# Search driver
# ---------------------------------------------------------------------------
def run_search(args) -> Dict[str, object]:
    outputs = Path(args.outputs)
    split = load_split(args.data_dir, Path(args.split_csv) if args.split_csv else None)
    train_meta = load_train_meta(args.data_dir)
    meta = meta_lookup(train_meta)
    avail = discover_oof(outputs, args.archs, allow_partial=args.allow_partial_oof)
    folds, per_fold = resolve_search_ids(avail, split, args.folds, args.allow_partial_oof)
    print(f"[search] architectures={list(avail)} folds={folds} "
          f"images={sum(len(v) for v in per_fold.values())}")

    fusion = search_fusion_weight(
        avail, folds,
        {k: stratified_subset(v, split, args.fusion_max_per_fold) for k, v in per_fold.items()},
        meta, step=args.fusion_step, threshold=FUSION_THRESHOLD)
    weights = fusion["weights"]
    print(f"[search] chosen fusion weights: {weights}")

    post = search_postproc(
        avail, folds,
        {k: stratified_subset(v, split, args.postproc_max_per_fold) for k, v in per_fold.items()},
        meta, weights)
    best = post["best"]
    print(f"[search] best postproc: {json.dumps({k: best[k] for k in ('mode', 'threshold', 't_high', 't_low', 'min_area', 'fill_holes', 'official_score')})}")

    diag = evaluate_config(avail, folds, per_fold, meta, weights, best, verbose=True)

    cfg = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": best["mode"],
        "threshold": float(best["threshold"]),
        "t_high": float(best["t_high"]),
        "t_low": float(best["t_low"]),
        "min_area": int(best["min_area"]),
        "fill_holes": bool(best["fill_holes"]),
        "fusion": weights,
        "archs": list(weights.keys()),
        "folds": folds,
        "n_images": post["n"],
        "oof": diag["overall"],
        "buckets": diag["buckets"],
        "fusion_search": fusion,
        "postproc_top": post["rows"][:20],
        "best_single": post["best_single"],
        "best_hysteresis": post["best_hysteresis"],
        "notes": "All parameters fitted on OOF validation folds only; test labels untouched.",
    }
    out_path = outputs / "best_postproc.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"[search] saved {out_path}")
    return cfg


# ---------------------------------------------------------------------------
# Test inference + submission
# ---------------------------------------------------------------------------
def load_trained_model(arch: str, ckpt_path: Path, device: torch.device,
                       aux_cls_head: bool = False):
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"checkpoint missing: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(arch, pretrained=False)
    if aux_cls_head:
        model = AuxClsWrapper(model)
    state = ckpt.get("model") or ckpt.get("ema")
    if state is None:
        raise RuntimeError(f"checkpoint {ckpt_path} has no model weights")
    model.load_state_dict(state)
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_tta_multiscale_to_dir(model, test_ids, paths, test_meta, device, out_dir,
                                  scales=(768, 1024), batch_size: int = 1) -> None:
    """Full-image 8-view D4 TTA averaged over one or more input resolutions."""
    model.eval()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    for rid in test_ids:
        h, w, _ = test_meta[rid]
        bgr = cv2.imread(str(paths["test_images"] / f"{rid}.webp"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read test image {rid}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        acc = None
        for scale in scales:
            img_p, _, (rh, rw) = D.preprocess_pair(rgb, None, max_size=int(scale))
            x = torch.from_numpy(img_p).permute(2, 0, 1).float().to(device) / 255.0
            x = (x - mean) / std
            prob_sum = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for view in D4_VIEWS:
                    xv = tta_forward(x[None], view)
                    logits = model(xv)
                    pp = tta_inverse(torch.sigmoid(logits.float()), view)
                    prob_sum = pp if prob_sum is None else prob_sum + pp
            prob = (prob_sum / float(len(D4_VIEWS)))[0, 0].float().cpu().numpy()
            full = unpad_and_resize(prob, {"orig_h": h, "orig_w": w, "resized_h": rh, "resized_w": rw})
            acc = full if acc is None else acc + full
        np.save(out_dir / f"{rid}.npy", (acc / float(len(scales))).astype(np.float16))


@torch.no_grad()
def predict_tta_sliding_to_dir(model, test_ids, paths, test_meta, device, out_dir,
                               tile_size: int = 768, overlap: float = 0.25,
                               batch_size: int = 4) -> None:
    """Sliding-window 8-view D4 TTA at native resolution; writes float16 OOF-style maps."""
    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def predict_tiles(tiles: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(tiles).permute(0, 3, 1, 2).float() / 255.0
        x = ((x.to(device) - mean) / std)
        prob_sum = None
        for view in D4_VIEWS:
            xv = tta_forward(x, view)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xv)
            p = tta_inverse(torch.sigmoid(logits.float()), view)
            prob_sum = p if prob_sum is None else prob_sum + p
        return (prob_sum / float(len(D4_VIEWS))).float().cpu().numpy()[:, 0]

    for rid in test_ids:
        h, w, _ = test_meta[rid]
        bgr = cv2.imread(str(paths["test_images"] / f"{rid}.webp"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read test image {rid}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prob = sliding_window_predict(predict_tiles, rgb, tile_size=int(tile_size),
                                      overlap=float(overlap), batch_size=int(batch_size))
        if prob.shape != (h, w):
            raise RuntimeError(f"sliding prediction {prob.shape} != {(h, w)} for {rid}")
        np.save(out_dir / f"{rid}.npy", prob.astype(np.float16))


def run_submit(args, cfg: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    outputs = Path(args.outputs)
    if cfg is None:
        cfg_path = outputs / "best_postproc.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"{cfg_path} not found; run --mode search first")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    weights = {k: float(v) for k, v in cfg["fusion"].items() if float(v) > 0}
    folds = [int(k) for k in cfg.get("folds", [])]
    if not folds:
        raise RuntimeError("best_postproc.json has no folds")
    print(f"[submit] fusion={weights} folds={folds} postproc={cfg['mode']} "
          f"t={cfg['threshold']} t_high={cfg['t_high']} t_low={cfg['t_low']} "
          f"min_area={cfg['min_area']} fill_holes={cfg.get('fill_holes', False)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for test inference")
    test_df = load_test_meta(args.data_dir)
    if int(args.test_limit) > 0:
        test_df = test_df.head(int(args.test_limit)).reset_index(drop=True)
        print(f"[submit] DEBUG test_limit={args.test_limit}: only {len(test_df)} test images")
    paths = D.dataset_paths(args.data_dir)
    test_ids = [str(x) for x in test_df["ID"].tolist()]
    if paths["sample_submission"].exists():
        sample_ids = pd.read_csv(paths["sample_submission"], dtype={"ID": str})["ID"].str.zfill(6).tolist()
        expected = sample_ids[: len(test_ids)]
        if expected != test_ids:
            raise AssertionError("test.csv ID order does not match sample_submission.csv")
    test_meta = {str(r.ID): (int(r.height), int(r.width), "") for r in test_df.itertuples(index=False)}
    test_ds = SegDataset(test_ids, test_meta, paths["test_images"], None, train_aug=False,
                         size=args.img_size, seed=args.seed)
    test_loader = make_loader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)

    cache_root = outputs / "test_cache"
    for arch, w in weights.items():
        for k in folds:
            ckpt_path = outputs / f"{arch}_fold{k}" / "best.pt"
            tta_dir = cache_root / arch / f"fold{k}"
            if args.reuse_test_cache and tta_dir.exists() and len(list(tta_dir.glob("*.npy"))) == len(test_ids):
                print(f"[submit] reusing {tta_dir}")
                continue
            model, ckpt = load_trained_model(arch, ckpt_path, device,
                                                 aux_cls_head=bool(args.aux_cls_head))
            print(f"[submit] TTA {arch} fold{k} (mode={args.infer_mode}, "
                  f"best_epoch={ckpt.get('best_epoch')}, best_score={ckpt.get('best_score')}) "
                  f"-> {tta_dir}")
            scales = [int(x) for x in str(args.infer_scales).split(",") if str(x).strip()]
            if args.infer_mode == "sliding_window":
                if int(args.tile_size) % 32 != 0:
                    raise ValueError("--tile_size must be a multiple of 32")
                predict_tta_sliding_to_dir(model, test_ids, paths, test_meta, device, tta_dir,
                                           tile_size=args.tile_size,
                                           overlap=args.tile_overlap,
                                           batch_size=args.batch_size)
            elif scales != [int(args.img_size)]:
                if any(s % 32 != 0 for s in scales):
                    raise ValueError("--infer_scales values must be multiples of 32")
                predict_tta_multiscale_to_dir(model, test_ids, paths, test_meta, device, tta_dir,
                                              scales=scales, batch_size=args.batch_size)
            else:
                predict_tta_to_dir(model, test_loader, device, tta_dir)
            del model
            torch.cuda.empty_cache()

    fused_dir = cache_root / "fused"
    fused_dir.mkdir(parents=True, exist_ok=True)
    print("[submit] fusing architecture/fold predictions ...")
    for rid in test_ids:
        acc = None
        for arch, w in weights.items():
            fold_probs = [np.load(cache_root / arch / f"fold{k}" / f"{rid}.npy").astype(np.float32)
                          for k in folds]
            mean_fold = np.mean(np.stack(fold_probs, axis=0), axis=0)
            term = w * mean_fold
            acc = term if acc is None else acc + term
        np.save(fused_dir / f"{rid}.npy", acc.astype(np.float16))

    rows = []
    pred_fracs, nonempty = [], 0
    for rid in test_ids:
        p = np.load(fused_dir / f"{rid}.npy").astype(np.float32)
        pred = apply_postproc(p, mode=cfg["mode"], threshold=cfg["threshold"],
                              t_high=cfg["t_high"], t_low=cfg["t_low"],
                              min_area=cfg["min_area"], fill_holes=bool(cfg.get("fill_holes", False)))
        oh, ow = test_meta[rid][0], test_meta[rid][1]
        if pred.shape != (oh, ow):
            raise RuntimeError(f"prediction shape {pred.shape} != {(oh, ow)} for {rid}")
        rows.append({"ID": rid, "Predicted": rle_encode(pred)})
        pred_fracs.append(float(pred.sum()) / float(oh * ow))
        nonempty += int(pred.any())

    sub_path = Path(args.output) if args.output else outputs / "submission.csv"
    if not sub_path.is_absolute():
        sub_path = D.PROJECT_ROOT / sub_path
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["ID", "Predicted"]).to_csv(sub_path, index=False)
    print(f"[submit] wrote {sub_path}")

    report = verify_submission(sub_path, test_df, pred_area_frac=float(np.mean(pred_fracs)),
                               nonempty_rate=nonempty / max(1, len(test_ids)), oof=cfg.get("oof", {}))
    if not args.keep_test_cache:
        shutil.rmtree(cache_root, ignore_errors=True)
        print(f"[submit] removed transient cache {cache_root}")
    return report


def verify_submission(sub_path: Path, test_df: pd.DataFrame, pred_area_frac: float,
                      nonempty_rate: float, oof: Dict[str, object]) -> Dict[str, object]:
    df = pd.read_csv(sub_path, dtype={"ID": str, "Predicted": str}, keep_default_na=False)
    if list(df.columns) != ["ID", "Predicted"]:
        raise AssertionError(f"bad columns: {list(df.columns)}")
    if len(df) != len(test_df):
        raise AssertionError(f"submission has {len(df)} rows, expected {len(test_df)}")
    expected_ids = [str(x) for x in test_df["ID"].tolist()]
    if [str(x) for x in df["ID"].tolist()] != expected_ids:
        raise AssertionError("submission IDs/order do not match test.csv")
    if df["Predicted"].str.contains("nan", case=False, na=False).any():
        raise AssertionError("submission contains NaN-like predictions")
    hw = {str(r.ID): (int(r.height), int(r.width)) for r in test_df.itertuples(index=False)}
    decoded_nonempty = 0
    decoded_fracs = []
    for r in df.itertuples(index=False):
        h, w = hw[str(r.ID)]
        mask = rle_decode(r.Predicted, (h, w))
        if mask.shape != (h, w):
            raise AssertionError(f"decoded shape {mask.shape} != {(h, w)} for {r.ID}")
        decoded_nonempty += int(mask.any())
        decoded_fracs.append(float(mask.sum()) / float(h * w))
    report = {
        "rows": int(len(df)),
        "decoded_ok": int(len(df)),
        "nonempty_rate": float(decoded_nonempty / max(1, len(df))),
        "mean_pred_area_frac": float(np.mean(decoded_fracs)) if decoded_fracs else 0.0,
        "oof_nonempty_rate": oof.get("nonempty_rate"),
        "oof_mean_pred_area_frac": oof.get("mean_pred_area_frac"),
        "submission": str(sub_path),
    }
    print(f"[verify] rows={report['rows']} decoded_ok={report['decoded_ok']} "
          f"nonempty_rate={report['nonempty_rate']:.4f} "
          f"mean_pred_area_frac={report['mean_pred_area_frac']:.5f}")
    if report["oof_nonempty_rate"] is not None:
        print(f"[verify] OOF reference: nonempty_rate={report['oof_nonempty_rate']:.4f} "
              f"mean_pred_area_frac={report['oof_mean_pred_area_frac']:.5f}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OOF post-processing search + test submission")
    ap.add_argument("--mode", choices=["search", "submit", "both"], default="both")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--archs", default=",".join(DEFAULT_ARCHS))
    ap.add_argument("--folds", default="", help="comma separated folds; empty = all common folds")
    ap.add_argument("--data_dir", "--data-dir", dest="data_dir", default=None)
    ap.add_argument("--split_csv", "--split-csv", dest="split_csv", default=None)
    ap.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=4)
    ap.add_argument("--num_workers", "--num-workers", dest="num_workers", type=int, default=4)
    ap.add_argument("--img_size", "--img-size", dest="img_size", type=int, default=D.IMG_SIZE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fusion_step", "--fusion-step", dest="fusion_step", type=float, default=0.05)
    ap.add_argument("--fusion_max_per_fold", "--fusion-max-per-fold", dest="fusion_max_per_fold",
                    type=int, default=250)
    ap.add_argument("--postproc_max_per_fold", "--postproc-max-per-fold",
                    dest="postproc_max_per_fold", type=int, default=0)
    ap.add_argument("--allow_partial_oof", "--allow-partial-oof", dest="allow_partial_oof",
                    action="store_true", help="debug: use only images with all OOF files")
    ap.add_argument("--reuse_test_cache", "--reuse-test-cache", dest="reuse_test_cache",
                    action="store_true")
    ap.add_argument("--keep_test_cache", "--keep-test-cache", dest="keep_test_cache",
                    action="store_true", help="keep outputs/test_cache after submission")
    ap.add_argument("--test_limit", "--test-limit", dest="test_limit", type=int, default=0,
                    help="debug: only run N test images")
    ap.add_argument("--output", default=None,
                    help="submission CSV path (default outputs/submission.csv)")
    ap.add_argument("--infer_mode", "--infer-mode", dest="infer_mode",
                    choices=["full", "sliding_window"], default="full")
    ap.add_argument("--tile_size", "--tile-size", dest="tile_size", type=int, default=768)
    ap.add_argument("--tile_overlap", "--tile-overlap", dest="tile_overlap", type=float, default=0.25)
    ap.add_argument("--infer_scales", "--infer-scales", dest="infer_scales", default="768",
                    help="comma-separated full-image inference scales, e.g. 768,1024 (default 768)")
    ap.add_argument("--aux_cls_head", "--aux-cls-head", dest="aux_cls_head", action="store_true",
                    help="load an aux-cls-head checkpoint (default off)")
    args = ap.parse_args(argv)
    args.archs = [a.strip() for a in str(args.archs).split(",") if a.strip()]
    args.folds = [int(x) for x in str(args.folds).split(",") if x.strip()]
    out = Path(args.outputs)
    args.outputs = str(out if out.is_absolute() else D.PROJECT_ROOT / out)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.mode in ("search", "both"):
        run_search(args)
    if args.mode in ("submit", "both"):
        run_submit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
