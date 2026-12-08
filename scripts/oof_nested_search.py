"""2-fold nested OOF post-processing search (anti-overfitting gate).

Independent of infer_and_submit.py; CPU only (no torch.cuda, no GPU work).

Definition
----------
P_ens = w_convnext * P_convnext + (1 - w_convnext) * P_segformer
w_convnext in {0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0}

Families
--------
single          : prob > threshold
hysteresis      : double threshold + min_area
hysteresis_fill : hysteresis + scipy binary_fill_holes

Nested protocol
---------------
Direction A: search theta_0 on Fold 0, lock it, score Fold 1 -> S(0->1)
Direction B: search theta_1 on Fold 1, lock it, score Fold 0 -> S(1->0)
S_in      = mean of the two in-fold fit scores
S_nested  = mean of the two cross-fold scores
A complex family is enabled only if its nested gain vs the next simpler family
is >= +0.002 AND positive in BOTH directions; otherwise fall back.
If S_in - S_nested > 0.004 or theta jumps across folds, the gate falls back to
single-threshold and raises the regularization flag.

Outputs an inference-ready JSON with the locked final parameters.

Usage
-----
python scripts/oof_nested_search.py --outputs outputs --folds 0,1 ^
  --out_json outputs/oof_nested_decision.json

CPU-only logic check (synthetic tiny data):
python scripts/oof_nested_search.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics_and_loss import (  # noqa: E402
    apply_hysteresis,
    compute_image_metrics,
    precompute_low_components,
    rle_decode,
)

W_GRID = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
SINGLE_THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
T_LOWS = [0.20, 0.25, 0.30, 0.35, 0.40]
T_HIGHS = [0.40, 0.45, 0.50, 0.55, 0.60]
MIN_AREAS = [0, 32, 64, 128, 256]
FAMILIES = ("single", "hysteresis", "hysteresis_fill")


# ---------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------
class DiskOOFProvider:
    """Loads outputs/{arch}_fold{k}/oof/{id}.npy (legacy layout supported)."""

    def __init__(self, root: Path, archs: Sequence[str], folds: Sequence[int]):
        self.root = Path(root)
        self.archs = list(archs)
        self.dir_map: Dict[Tuple[str, int], Path] = {}
        for arch in self.archs:
            for k in folds:
                candidates = [self.root / f"{arch}_fold{k}" / "oof",
                              self.root / "oof" / arch / f"fold{k}"]
                for d in candidates:
                    if d.is_dir() and len(list(d.glob("*.npy"))) > 0:
                        self.dir_map[(arch, k)] = d
                        break
                else:
                    raise FileNotFoundError(
                        f"OOF dir missing for {arch} fold {k}; tried {candidates}")

    def ids(self, fold: int) -> List[str]:
        sets = []
        for arch in self.archs:
            sets.append({p.stem for p in self.dir_map[(arch, fold)].glob("*.npy")})
        common = set.intersection(*sets)
        return sorted(common)

    def load(self, arch: str, fold: int, rid: str) -> np.ndarray:
        return np.load(self.dir_map[(arch, fold)] / f"{rid}.npy").astype(np.float32)


class DictOOFProvider:
    """In-memory provider used by --self-test."""

    def __init__(self, data: Dict[str, Dict[int, Dict[str, np.ndarray]]]):
        self.data = data

    def ids(self, fold: int) -> List[str]:
        sets = [set(v[fold].keys()) for v in self.data.values()]
        return sorted(set.intersection(*sets))

    def load(self, arch: str, fold: int, rid: str) -> np.ndarray:
        return self.data[arch][fold][rid].astype(np.float32)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate_oof(provider, split: pd.DataFrame, meta, archs, folds,
                 max_per_fold: int = 0, verbose: bool = True,
                 allow_partial: bool = False) -> None:
    for k in folds:
        ids = provider.ids(k)
        expected = set(split.loc[split["fold"] == k, "ID"].astype(str))
        if set(ids) != expected:
            if not allow_partial:
                missing = sorted(expected - set(ids))
                extra = sorted(set(ids) - expected)
                raise AssertionError(
                    f"fold {k}: OOF ID set mismatch (missing={len(missing)}, extra={len(extra)})")
            print(f"[validate] WARNING fold {k}: partial OOF ({len(set(ids))}/{len(expected)} IDs)")
        if max_per_fold > 0:
            ids = ids[:max_per_fold]
        checked = 0
        for rid in ids:
            h, w, _ann = meta[rid]
            for arch in archs:
                p = provider.load(arch, k, rid)
                if p.shape != (h, w):
                    raise AssertionError(
                        f"{arch} fold {k} {rid}: prob shape {p.shape} != original {(h, w)}")
                if not np.isfinite(p).all():
                    raise AssertionError(f"{arch} fold {k} {rid}: NaN/Inf in probabilities")
                if float(p.min()) < -1e-6 or float(p.max()) > 1.0 + 1e-6:
                    raise AssertionError(
                        f"{arch} fold {k} {rid}: probability outside [0,1]: "
                        f"[{p.min()}, {p.max()}]")
                checked += 1
        if verbose:
            print(f"[validate] fold {k}: {len(ids)} IDs x {len(archs)} arch OK "
                  f"({checked} arrays checked)")


# ---------------------------------------------------------------------------
# search primitives
# ---------------------------------------------------------------------------
def _fuse(provider, archs: Sequence[str], fold: int, rid: str, w_conv: float) -> np.ndarray:
    conv, seg = archs
    pc = provider.load(conv, fold, rid)
    ps = provider.load(seg, fold, rid)
    return w_conv * pc + (1.0 - w_conv) * ps


def _metrics(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float]:
    m = compute_image_metrics(pred, gt)
    return float(m["iou"]), float(m["recall"]), float(m["official_score"])


def _fit_image(prob: np.ndarray, gt: np.ndarray, single_thresholds: Sequence[float],
               t_lows: Sequence[float], t_highs: Sequence[float],
               min_areas: Sequence[float]) -> Tuple[Dict[Tuple, np.ndarray], np.ndarray]:
    """Return candidate sums for single and hysteresis (analytic via precompute)."""
    gsum = float(gt.sum())
    single_sums = np.zeros((len(single_thresholds), 3), dtype=np.float64)
    for i, t in enumerate(single_thresholds):
        iou, rec, score = _metrics(prob > float(t), gt)
        single_sums[i] = (iou, rec, score)

    hyst_sums: Dict[Tuple[int, int, int], np.ndarray] = {}
    for li, low in enumerate(t_lows):
        comp = precompute_low_components(prob, low)
        labels = comp["labels"]
        n = int(comp["n"])
        if n <= 1:
            for hi, high in enumerate(t_highs):
                if high <= low:
                    continue
                for ai, area in enumerate(min_areas):
                    iou, rec = (1.0, 1.0) if gsum == 0 else (0.0, 0.0)
                    hyst_sums[(li, hi, ai)] = np.array([iou, rec,
                                                        0.7 * iou + 0.3 * rec])
            continue
        areas = np.asarray(comp["areas"], dtype=np.float64)
        max_prob = np.asarray(comp["max_prob"], dtype=np.float32)
        inter = (np.bincount(labels[gt], minlength=n)[1:].astype(np.float64)
                 if gsum > 0 else np.zeros(n - 1, dtype=np.float64))
        for hi, high in enumerate(t_highs):
            if high <= low:
                continue
            high_ok = max_prob > float(high)
            for ai, area in enumerate(min_areas):
                keep = high_ok if area <= 0 else (high_ok & (areas >= area))
                pa = float(areas[keep].sum())
                it = float(inter[keep].sum())
                if gsum == 0:
                    iou, rec = (1.0, 1.0) if pa == 0 else (0.0, 1.0)
                else:
                    union = pa + gsum - it
                    iou = it / union if union > 0 else 0.0
                    rec = it / gsum
                hyst_sums[(li, hi, ai)] = np.array([iou, rec, 0.7 * iou + 0.3 * rec])
    return hyst_sums, single_sums


def _fit_fold(provider, archs, fold: int, ids: List[str], meta,
              w_conv: float, grids: Dict[str, Sequence]):
    single_thr = list(grids["single"])
    t_lows = list(grids["t_lows"])
    t_highs = list(grids["t_highs"])
    min_areas = list(grids["min_areas"])
    single_sums = np.zeros((len(single_thr), 3), dtype=np.float64)
    hyst_sums: Dict[Tuple[int, int, int], np.ndarray] = {}
    n = 0
    t0 = time.time()
    for rid in ids:
        prob = _fuse(provider, archs, fold, rid, w_conv)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        hs, ss = _fit_image(prob, gt, single_thr, t_lows, t_highs, min_areas)
        single_sums += ss
        for key, val in hs.items():
            hyst_sums[key] = hyst_sums.get(key, np.zeros(3)) + val
        n += 1
        if n % 100 == 0:
            print(f"    [fit fold {fold} w={w_conv:.1f}] {n}/{len(ids)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    single_idx = int(np.argmax(single_sums[:, 2]))
    single_cfg = {"family": "single", "threshold": float(single_thr[single_idx]),
                  "fit_iou": float(single_sums[single_idx, 0] / n),
                  "fit_recall": float(single_sums[single_idx, 1] / n),
                  "fit_score": float(single_sums[single_idx, 2] / n)}
    best_hyst = max(hyst_sums.items(), key=lambda kv: kv[1][2])
    (li, hi, ai), hsum = best_hyst
    hyst_cfg = {"family": "hysteresis",
                "t_low": float(t_lows[li]), "t_high": float(t_highs[hi]),
                "min_area": int(min_areas[ai]), "fill_holes": False,
                "fit_iou": float(hsum[0] / n), "fit_recall": float(hsum[1] / n),
                "fit_score": float(hsum[2] / n)}
    return single_cfg, hyst_cfg


def _eval_fold(provider, archs, fold: int, ids: List[str], meta,
               w_conv: float, cfg: Dict[str, object]) -> Dict[str, float]:
    ious, recs = [], []
    for rid in ids:
        prob = _fuse(provider, archs, fold, rid, w_conv)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        if cfg["family"] == "single":
            pred = prob > float(cfg["threshold"])
        else:
            pred = apply_hysteresis(prob, t_high=float(cfg["t_high"]),
                                    t_low=float(cfg["t_low"]),
                                    min_area=int(cfg["min_area"]),
                                    fill_holes=bool(cfg.get("fill_holes", False)))
        m = compute_image_metrics(pred, gt)
        ious.append(m["iou"])
        recs.append(m["recall"])
    n = len(ious)
    return {"n": n, "mean_iou": float(np.mean(ious)), "mean_recall": float(np.mean(recs)),
            "official_score": 0.7 * float(np.mean(ious)) + 0.3 * float(np.mean(recs))}


# ---------------------------------------------------------------------------
# one nested direction
# ---------------------------------------------------------------------------
def _search_w_fast(provider, archs, fold: int, ids: Sequence[str], meta,
                   threshold: float = 0.40) -> Tuple[float, Dict[float, Dict[str, float]]]:
    """Fast fusion-weight search at a fixed threshold (one pass over the fit fold)."""
    conv, seg = archs
    sums = {float(w): np.zeros(3, dtype=np.float64) for w in W_GRID}
    n = 0
    for rid in ids:
        pc = provider.load(conv, fold, rid)
        ps = provider.load(seg, fold, rid)
        h, w, ann = meta[rid]
        gt = rle_decode(ann, (h, w)).astype(bool)
        for w in W_GRID:
            pred = (w * pc + (1.0 - w) * ps) > threshold
            iou, rec, score = _metrics(pred, gt)
            sums[float(w)] += np.array([iou, rec, score])
        n += 1
    table = {w: {"mean_iou": float(v[0] / n), "mean_recall": float(v[1] / n),
                 "official_score": float(v[2] / n)} for w, v in sums.items()}
    best_w = max(table.keys(), key=lambda k: table[k]["official_score"])
    print(f"[w-search fold {fold}] best w_convnext={best_w:.1f} "
          f"score={table[best_w]['official_score']:.5f}", flush=True)
    return float(best_w), table


def run_direction(provider, archs, fit_fold: int, eval_fold: int, meta,
                  grids: Dict[str, Sequence], verbose: bool = True,
                  w_lock_first: bool = False) -> Dict[str, object]:
    fit_ids = provider.ids(fit_fold)
    eval_ids = provider.ids(eval_fold)
    w_search = None
    if w_lock_first:
        locked_w, w_search = _search_w_fast(provider, archs, fit_fold, fit_ids, meta)
        w_list = [locked_w]
    else:
        w_list = list(W_GRID)
    rows = {}
    for w in w_list:
        if verbose:
            print(f"[direction {fit_fold}->{eval_fold}] w_convnext={w:.1f}", flush=True)
        single_fit, hyst_fit = _fit_fold(provider, archs, fit_fold, fit_ids, meta, w, grids)
        single_cross = _eval_fold(provider, archs, eval_fold, eval_ids, meta, w, single_fit)
        hyst_cross = _eval_fold(provider, archs, eval_fold, eval_ids, meta, w, hyst_fit)
        rows[w] = {"single": {"fit": single_fit, "cross": single_cross},
                   "hysteresis": {"fit": hyst_fit, "cross": hyst_cross}}

    best = {}
    for family in ("single", "hysteresis"):
        best_w = max(rows.keys(),
                     key=lambda w: rows[w][family]["cross"]["official_score"])
        best[family] = {"w_convnext": best_w, **rows[best_w][family]}

    # fill_holes refinement of the winning hysteresis configuration
    hyst_w = best["hysteresis"]["w_convnext"]
    hyst_fit = dict(best["hysteresis"]["fit"])
    hyst_fit["fill_holes"] = True
    fill_fit = _eval_fold(provider, archs, fit_fold, fit_ids, meta, hyst_w, hyst_fit)
    fill_fit["family"] = "hysteresis_fill"
    for key in ("t_low", "t_high", "min_area"):
        fill_fit[key] = hyst_fit[key]
    fill_cross = _eval_fold(provider, archs, eval_fold, eval_ids, meta, hyst_w, hyst_fit)
    best["hysteresis_fill"] = {"w_convnext": hyst_w, "fit": fill_fit,
                               "cross": fill_cross}
    return {"fit_fold": fit_fold, "eval_fold": eval_fold,
            "n_fit": len(fit_ids), "n_eval": len(eval_ids),
            "families": best, "all_w": {float(k): v for k, v in rows.items()},
            "w_lock_first": bool(w_lock_first), "w_search": w_search}


# ---------------------------------------------------------------------------
# nested gate + final calibration
# ---------------------------------------------------------------------------
def _family_scores(dA, dB, family):
    fit_scores = [dA["families"][family]["fit"].get("fit_score",
                                                    dA["families"][family]["fit"].get("official_score", 0.0)),
                  dB["families"][family]["fit"].get("fit_score",
                                                    dB["families"][family]["fit"].get("official_score", 0.0))]
    cross_scores = [dA["families"][family]["cross"]["official_score"],
                    dB["families"][family]["cross"]["official_score"]]
    return {
        "fit_mean": float(np.mean(fit_scores)),
        "nested_mean": float(np.mean(cross_scores)),
        "direction_scores": cross_scores,
        "fit_scores": fit_scores,
    }


def choose_family(dA, dB, verbose=True) -> Dict[str, object]:
    fam = {f: _family_scores(dA, dB, f) for f in FAMILIES}
    single = fam["single"]["nested_mean"]
    decisions = {}
    # gate hysteresis vs single
    hyst_gain = fam["hysteresis"]["nested_mean"] - single
    hyst_each = [fam["hysteresis"]["direction_scores"][i] - fam["single"]["direction_scores"][i]
                 for i in range(2)]
    hyst_ok = hyst_gain >= 0.002 and all(g > 0 for g in hyst_each)
    decisions["hysteresis"] = {"enabled": bool(hyst_ok), "nested_gain": float(hyst_gain),
                               "direction_gains": [float(g) for g in hyst_each]}
    chosen = "hysteresis" if hyst_ok else "single"

    fill_gain = fam["hysteresis_fill"]["nested_mean"] - fam["hysteresis"]["nested_mean"]
    fill_each = [fam["hysteresis_fill"]["direction_scores"][i] - fam["hysteresis"]["direction_scores"][i]
                 for i in range(2)]
    fill_ok = fill_gain >= 0.002 and all(g > 0 for g in fill_each)
    decisions["hysteresis_fill"] = {"enabled": bool(fill_ok and hyst_ok),
                                    "nested_gain": float(fill_gain),
                                    "direction_gains": [float(g) for g in fill_each],
                                    "parent": "hysteresis"}
    if hyst_ok and fill_ok:
        chosen = "hysteresis_fill"

    # overfit / parameter-jump gate
    gap = fam[chosen]["fit_mean"] - fam[chosen]["nested_mean"]
    params_a = dA["families"][chosen]["fit"]
    params_b = dB["families"][chosen]["fit"]
    jumps = {}
    if chosen != "single":
        jumps = {"t_high": abs(float(params_a["t_high"]) - float(params_b["t_high"])),
                 "min_area": abs(int(params_a["min_area"]) - int(params_b["min_area"]))}
    regularize = bool(gap > 0.004 or (jumps.get("t_high", 0) > 0.10) or
                      (jumps.get("min_area", 0) > 256))
    if regularize:
        if verbose:
            print(f"[gate] overfit/jump detected (gap={gap:.5f}, jumps={jumps}); "
                  f"falling back to single-threshold")
        chosen = "single"
    if verbose:
        print("[gate] nested family comparison:")
        for f in FAMILIES:
            print(f"  {f:15s} fit={fam[f]['fit_mean']:.5f} nested={fam[f]['nested_mean']:.5f} "
                  f"dirs={[round(x, 5) for x in fam[f]['direction_scores']]}")
        print(f"[gate] chosen family={chosen} (gap={gap:.5f}, regularize={regularize})")
    return {"family": chosen, "scores": fam, "decisions": decisions,
            "overfit_gap": float(gap), "param_jumps": jumps,
            "regularization_triggered": bool(regularize)}


def final_calibrate(provider, archs, folds, meta, gate: Dict[str, object],
                    dA: Dict[str, object], dB: Dict[str, object],
                    grids: Dict[str, Sequence], verbose=True) -> Dict[str, object]:
    family = gate["family"]
    # use the w that won across both directions within the chosen family
    cand = [dA["families"][family]["w_convnext"], dB["families"][family]["w_convnext"]]
    w = float(cand[0] if dA["families"][family]["cross"]["official_score"] >=
              dB["families"][family]["cross"]["official_score"] else cand[1])
    ids = []
    for k in folds:
        ids.extend(provider.ids(k))
    if family == "single":
        thresholds = [float(t) for t in grids["single"]]
        sums = np.zeros((len(thresholds), 3), dtype=np.float64)
        n = 0
        for k in folds:
            for rid in provider.ids(k):
                prob = _fuse(provider, archs, k, rid, w)
                h, ww, ann = meta[rid]
                gt = rle_decode(ann, (h, ww)).astype(bool)
                for i, t in enumerate(thresholds):
                    m = compute_image_metrics(prob > t, gt)
                    sums[i] += np.array([m["iou"], m["recall"], m["official_score"]])
                n += 1
        idx = int(np.argmax(sums[:, 2]))
        params = {"family": "single", "threshold": thresholds[idx],
                  "fit_score": float(sums[idx, 2] / n),
                  "mean_iou": float(sums[idx, 0] / n),
                  "mean_recall": float(sums[idx, 1] / n)}
    else:
        # search hysteresis on the combined 2-fold OOF (one pass per t_low)
        t_lows = list(grids["t_lows"]); t_highs = list(grids["t_highs"])
        min_areas = list(grids["min_areas"])
        sums: Dict[Tuple[int, int, int], np.ndarray] = {}
        n = 0
        for k in folds:
            for rid in provider.ids(k):
                prob = _fuse(provider, archs, k, rid, w)
                h, ww, ann = meta[rid]
                gt = rle_decode(ann, (h, ww)).astype(bool)
                hs, _ = _fit_image(prob, gt, [0.5], t_lows, t_highs, min_areas)
                for key, val in hs.items():
                    sums[key] = sums.get(key, np.zeros(3)) + val
                n += 1
        (li, hi, ai), s = max(sums.items(), key=lambda kv: kv[1][2])
        params = {"family": "hysteresis", "t_low": float(t_lows[li]),
                  "t_high": float(t_highs[hi]), "min_area": int(min_areas[ai]),
                  "fill_holes": family == "hysteresis_fill",
                  "fit_score": float(s[2] / n),
                  "mean_iou": float(s[0] / n), "mean_recall": float(s[1] / n)}
    # neighborhood check against the two direction-specific fits
    neigh = {}
    for name, d in (("A", dA), ("B", dB)):
        p = d["families"][family]["fit"]
        if family == "single":
            ok = abs(float(params["threshold"]) - float(p["threshold"])) <= 0.15
            neigh[name] = {"ok": bool(ok), "theta": p["threshold"]}
        else:
            ok = (abs(float(params["t_high"]) - float(p["t_high"])) <= 0.05 and
                  abs(int(params["min_area"]) - int(p["min_area"])) <= 128)
            neigh[name] = {"ok": bool(ok), "t_high": p["t_high"],
                           "min_area": p["min_area"]}
    neighborhood_ok = all(v["ok"] for v in neigh.values())
    if not neighborhood_ok:
        # fall back to the direction-specific fit with the better nested score
        pick = "A" if dA["families"][family]["cross"]["official_score"] >= \
                      dB["families"][family]["cross"]["official_score"] else "B"
        src = dA if pick == "A" else dB
        p = dict(src["families"][family]["fit"])
        p["w_convnext"] = w
        params = p
    params["w_convnext"] = w
    return {"family": family, "params": params, "neighborhood": neigh,
            "neighborhood_ok": bool(neighborhood_ok)}


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def run_nested(provider, split: pd.DataFrame, meta, archs, folds,
               grids: Dict[str, Sequence], out_json: Optional[Path] = None,
               verbose: bool = True, allow_partial: bool = False,
               w_lock_first: bool = False) -> Dict[str, object]:
    if len(folds) != 2:
        raise ValueError("nested protocol requires exactly two folds")
    validate_oof(provider, split, meta, archs, folds, verbose=verbose,
                 allow_partial=allow_partial)
    print(f"[nested] architecture order: convnext={archs[0]}, segformer={archs[1]}")
    dA = run_direction(provider, archs, folds[0], folds[1], meta, grids,
                       verbose=verbose, w_lock_first=w_lock_first)
    dB = run_direction(provider, archs, folds[1], folds[0], meta, grids,
                       verbose=verbose, w_lock_first=w_lock_first)
    gate = choose_family(dA, dB, verbose=verbose)
    final = final_calibrate(provider, archs, folds, meta, gate, dA, dB, grids, verbose=verbose)
    result = {
        "archs": list(archs),
        "folds": list(folds),
        "weight_definition": "P_ens = w_convnext*P_convnext + (1-w_convnext)*P_segformer",
        "w_grid": W_GRID,
        "direction_A": dA,
        "direction_B": dB,
        "gate": gate,
        "final": final,
        "recommended": {
            "family": final["family"],
            "w_convnext": final["params"]["w_convnext"],
            "postproc": {k: v for k, v in final["params"].items()
                         if k not in ("family", "fit_score", "mean_iou", "mean_recall")},
            "fit_score_2000": final["params"].get("fit_score"),
            "neighborhood_ok": final["neighborhood_ok"],
        },
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[nested] wrote {out_json}")
    return result


# ---------------------------------------------------------------------------
# synthetic self test (CPU only)
# ---------------------------------------------------------------------------
def _self_test() -> int:
    rng = np.random.default_rng(0)
    h, w = 48, 64
    folds = [0, 1]
    ids = {0: [f"f0_{i}" for i in range(6)], 1: [f"f1_{i}" for i in range(6)]}
    meta = {}
    split_rows = []
    data = {arch: {0: {}, 1: {}} for arch in ("convnext_base", "segformer_b4")}
    for k in folds:
        for rid in ids[k]:
            gt = (rng.random((h, w)) < 0.15).astype(np.uint8)
            meta[rid] = (h, w, "")
            split_rows.append({"ID": rid, "fold": k, "area_frac": float(gt.mean())})
            for arch, quality in (("convnext_base", 0.0), ("segformer_b4", 0.05)):
                p = np.clip(gt.astype(np.float32) * (0.80 + quality) +
                            rng.random((h, w)).astype(np.float32) * 0.25, 0.0, 1.0)
                data[arch][k][rid] = p.astype(np.float32)
    # GT needs RLE strings for meta; generate via repository RLE
    from metrics_and_loss import rle_encode
    split = pd.DataFrame(split_rows)
    for k in folds:
        for rid in ids[k]:
            # recover the GT used to build probabilities: rebuild deterministically
            pass
    # rebuild deterministically with stored masks
    gt_store = {}
    data = {arch: {0: {}, 1: {}} for arch in ("convnext_base", "segformer_b4")}
    meta = {}
    split_rows = []
    for k in folds:
        for rid in ids[k]:
            gt = (rng.random((h, w)) < 0.15).astype(np.uint8)
            gt_store[rid] = gt
            meta[rid] = (h, w, rle_encode(gt))
            split_rows.append({"ID": rid, "fold": k, "area_frac": float(gt.mean())})
            for arch, quality in (("convnext_base", 0.0), ("segformer_b4", 0.05)):
                p = np.clip(gt.astype(np.float32) * (0.80 + quality) +
                            rng.random((h, w)).astype(np.float32) * 0.25, 0.0, 1.0)
                data[arch][k][rid] = p.astype(np.float32)
    split = pd.DataFrame(split_rows)
    provider = DictOOFProvider(data)
    grids = {"single": [0.30, 0.40, 0.50],
             "t_lows": [0.20, 0.30],
             "t_highs": [0.40, 0.50],
             "min_areas": [0, 16]}
    with tempfile.TemporaryDirectory() as tmp:
        out = run_nested(provider, split, meta,
                         ("convnext_base", "segformer_b4"), folds, grids,
                         out_json=Path(tmp) / "decision.json", verbose=False)
        for key in ("direction_A", "direction_B", "gate", "final", "recommended"):
            assert key in out, f"missing key {key}"
        json.loads((Path(tmp) / "decision.json").read_text(encoding="utf-8"))
    print("[self-test] nested search logic OK (synthetic 12 images, CPU only)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="2-fold nested OOF post-processing search")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--archs", default="convnext_base,segformer_b4")
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--split_csv", default="splits/folds.csv")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out_json", default="outputs/oof_nested_decision.json")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--allow-partial", action="store_true",
                    help="debug only: allow incomplete OOF folds")
    ap.add_argument("--w-lock-first", action="store_true",
                    help="fast optional mode: lock fusion weight at thr=0.40 before postproc search")
    args = ap.parse_args(argv)
    args.archs = [a.strip() for a in str(args.archs).split(",") if a.strip()]
    args.folds = [int(x) for x in str(args.folds).split(",") if x.strip()]
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return _self_test()
    from dataset import load_train_meta, meta_lookup
    split = pd.read_csv(args.split_csv, dtype={"ID": str})
    split["ID"] = split["ID"].astype(str)
    df = load_train_meta(args.data_dir)
    meta = meta_lookup(df)
    provider = DiskOOFProvider(Path(args.outputs), args.archs, args.folds)
    grids = {"single": SINGLE_THRESHOLDS, "t_lows": T_LOWS,
             "t_highs": T_HIGHS, "min_areas": MIN_AREAS}
    run_nested(provider, split, meta, args.archs, args.folds, grids,
               out_json=Path(args.out_json), allow_partial=args.allow_partial,
               w_lock_first=args.w_lock_first)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
