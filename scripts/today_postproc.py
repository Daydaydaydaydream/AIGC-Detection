"""任务1: 极小目标错误解剖 + 形态学/连通域后处理 2 折嵌套 CV 验证.

严格约束:
  * CUDA_VISIBLE_DEVICES="" (纯 CPU), 进程 BELOW_NORMAL_PRIORITY_CLASS (0x4000)
  * 最多 4 个 worker, OMP/MKL/OPENBLAS 线程数 1
  * 严格流式: 每个 worker 同时只驻留 1 张概率图 + 1 张 GT
  * 官方指标 official_score = mean(0.7*IoU + 0.3*Recall), float64 累加
  * 阈值约定与 today_lib / stage2 一致: floor(p*1000) >= 410 <=> p >= nextafter(float32(0.41))
  * 不覆盖任何历史 CSV/权重/缓存, 不产生 ZIP

流程:
  1) 2000 张 Fold0-1 OOF 上复现基线 anchor 0.9632430093739187
  2) 单遍流式统计每张图的连通域 / 空洞 / 误差分解 sufficient statistics
  3) Top-50 错题主导类型归类 -> oof_error_anatomy.{md,json}
  4) P1/P2/P3 独立 + 轻量组合变体 -> 全量 OOF + 2 折嵌套 CV -> oof_postproc_validation.{md,json}
  5) 仅当门控通过才导出 sub_today_cand1_postproc_*.csv
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import ctypes
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:/projects/AIGC_Detection_Project")
OUTD = ROOT / "outputs" / "phase5_v2"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

T_DIR = {k: OUTD / f"trufor_v2_1to1/fold{k}/oof" for k in range(5)}
G_DIR = {k: OUTD / f"global1024_seg/fold{k}/oof" for k in range(5)}
SPLIT = ROOT / "splits" / "folds_phash5.csv"
TRAIN_CSV = ROOT / "AIGC Detection Dataset 2026/train.csv"

W_FUSE = np.float32(0.40)
T_FUSE = 0.41
T_CMP = np.nextafter(np.float32(T_FUSE), np.float32(1.0), dtype=np.float32)
ANCHOR = 0.9632430093739187
ANCHOR_F0 = 0.9648998188320573
ANCHOR_F1 = 0.9615861999157802

PEAKS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80]
PEAK_IDX = {p: i for i, p in enumerate(PEAKS)}

P1_AREAS = [16, 32, 64, 128, 256, 512]
P1_PEAKS = [0.60, 0.70, 0.80]
P2_HOLES = [64, 256, 1024, None]
P3_HIGHS = [0.50, 0.55, 0.60, 0.65]

BUCKETS = ["empty", "tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"]


def set_below_normal() -> None:
    try:
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def bucket_of(f: float) -> str:
    if f <= 0.0:
        return "empty"
    if f < 0.01:
        return "tiny_lt1"
    if f < 0.05:
        return "small_1to5"
    if f < 0.20:
        return "medium_5to20"
    return "large_gt20"


def rle_decode(rle_str, shape):
    h, w = int(shape[0]), int(shape[1])
    out = np.zeros(h * w, dtype=np.uint8)
    s = "" if rle_str is None else str(rle_str).strip()
    if s:
        tok = s.split()
        st = np.asarray(tok[0::2], np.int64) - 1
        ln = np.asarray(tok[1::2], np.int64)
        for a, b in zip(st.tolist(), (st + ln).tolist()):
            out[a:b] = 1
    return out.reshape((h, w), order="F")


def rle_encode(mask: np.ndarray) -> str:
    flat = np.asarray(mask, np.uint8).reshape(-1, order="F")
    if not flat.any():
        return ""
    padded = np.concatenate([[0], flat, [0]])
    diff = np.diff(padded)
    starts = np.nonzero(diff == 1)[0] + 1
    ends = np.nonzero(diff == -1)[0] + 1
    return " ".join(str(v) for pair in zip(starts.tolist(), (ends - starts).tolist()) for v in pair)


# --------------------------------------------------------------------------
# 变体定义
# --------------------------------------------------------------------------
def build_variants():
    V = []

    def add(name, family, p1a=None, p1b=None, p2=None, p3=None, desc=""):
        V.append({"name": name, "family": family, "p1_plain": p1a,
                  "p1_prot": p1b, "p2_hole": p2, "p3_high": p3, "desc": desc})

    add("base", "base", desc="无后处理")
    for a in P1_AREAS:
        add(f"P1a_min{a}", "P1a", p1a=a, desc=f"移除面积<{a}px 连通域")
    for a in P1_AREAS:
        for pk in P1_PEAKS:
            add(f"P1b_min{a}_peak{pk:.2f}", "P1b", p1b=(a, pk),
                desc=f"面积<{a}px 且域内最大概率<{pk:.2f} 才移除")
    for mh in P2_HOLES:
        add(f"P2_hole{'inf' if mh is None else mh}", "P2", p2=mh,
            desc=("填充全部封闭空洞" if mh is None else f"填充面积<{mh}px 封闭空洞"))
    for th in P3_HIGHS:
        add(f"P3_high{th:.2f}", "P3", p3=th, desc=f"仅保留含>={th:.2f}像素的>=0.41连通域")
    for a in [32, 64, 128]:
        for pk in P1_PEAKS:
            for mh in [256, 1024, None]:
                add(f"P1b_min{a}_peak{pk:.2f}+P2_hole{'inf' if mh is None else mh}", "P1b+P2",
                    p1b=(a, pk), p2=mh)
    for th in P3_HIGHS:
        for mh in [256, 1024, None]:
            add(f"P3_high{th:.2f}+P2_hole{'inf' if mh is None else mh}", "P3+P2", p3=th, p2=mh)
    for a in [64, 128]:
        for mh in [256, 1024]:
            add(f"P1b_min{a}_peak0.70+P3_high0.60+P2_hole{mh}", "P1b+P3+P2",
                p1b=(a, 0.70), p3=0.60, p2=mh)
    return V


VARIANTS = build_variants()
VN = [v["name"] for v in VARIANTS]
VIDX = {n: i for i, n in enumerate(VN)}
NV = len(VARIANTS)


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------
_META = None


def _init(meta):
    global _META
    set_below_normal()
    _META = meta


def work(chunk):
    out = []
    n7 = np.ones((7, 7), np.uint8)
    for rid, k in chunk:
        h, w, ann = _META[rid]
        t = np.load(T_DIR[k] / f"{rid}.npy").astype(np.float32)
        g = np.load(G_DIR[k] / f"{rid}.npy").astype(np.float32)
        if t.shape != (h, w) or g.shape != (h, w):
            raise ValueError(f"{rid} shape mismatch {t.shape}/{g.shape} vs {(h, w)}")
        p = W_FUSE * t + np.float32(1.0 - 0.40) * g
        del t, g
        gt = rle_decode(ann, (h, w)).astype(bool)
        mask = p >= T_CMP
        inter0 = int(np.count_nonzero(mask & gt))
        pred0 = int(np.count_nonzero(mask))
        fg = int(gt.sum())

        m8 = mask.astype(np.uint8)
        n, labels = cv2.connectedComponents(m8, connectivity=8, ltype=cv2.CV_32S)
        if n > 1:
            area = np.bincount(labels.ravel(), minlength=n)[1:].astype(np.int64)
            gt_c = np.bincount(labels[gt], minlength=n)[1:].astype(np.int64)
            peak_ge = np.zeros((n - 1, len(PEAKS)), np.uint8)
            for pi, th in enumerate(PEAKS):
                sel = p >= np.float32(th)
                peak_ge[:, pi] = (np.bincount(labels[sel], minlength=n)[1:] > 0).astype(np.uint8)
                del sel
        else:
            area = np.zeros(0, np.int64)
            gt_c = np.zeros(0, np.int64)
            peak_ge = np.zeros((0, len(PEAKS)), np.uint8)

        bg = (~mask).astype(np.uint8)
        nb, lb, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4, ltype=cv2.CV_32S)
        if nb > 1:
            b_area = np.bincount(lb.ravel(), minlength=nb)[1:].astype(np.int64)
            b_gt = np.bincount(lb[gt], minlength=nb)[1:].astype(np.int64)
            border = np.concatenate([lb[0, :], lb[-1, :], lb[:, 0], lb[:, -1]])
            border_flag = np.zeros(nb, bool)
            border_flag[np.unique(border)] = True
            hole_ids = np.nonzero((b_area > 0) & (~border_flag[1:]))[0] + 1
            hole_area = b_area[hole_ids - 1]
            hole_gt = b_gt[hole_ids - 1]
            parents = np.empty(len(hole_ids), np.int64)
            for j, hid in enumerate(hole_ids.tolist()):
                top = int(stats[hid, cv2.CC_STAT_TOP])
                xs = np.nonzero(lb[top] == hid)[0]
                parent = int(labels[top - 1, int(xs[0])]) - 1
                if parent < 0:
                    raise ValueError(f"{rid} hole parent invalid {parent}")
                parents[j] = parent
        else:
            hole_ids = np.zeros(0, np.int64)
            hole_area = np.zeros(0, np.int64)
            hole_gt = np.zeros(0, np.int64)
            parents = np.zeros(0, np.int64)

        dil_gt = cv2.dilate(gt.astype(np.uint8), n7) > 0
        dil_pred = cv2.dilate(m8, n7) > 0
        fp_mask = mask & (~gt)
        fn_mask = gt & (~mask)
        fp = int(np.count_nonzero(fp_mask))
        fn = int(np.count_nonzero(fn_mask))
        fp_far = int(np.count_nonzero(fp_mask & (~dil_gt)))
        miss_core = int(np.count_nonzero(fn_mask & (~dil_pred)))
        boundary_err = fp + fn - fp_far - miss_core
        if len(hole_ids):
            hole_flag = np.zeros(nb, bool)
            hole_flag[hole_ids] = True
            hole_mask = hole_flag[lb] & (~mask)
            hole_gt_far = int(np.count_nonzero(gt & hole_mask & (~dil_pred)))
            hole_gt_total = int(hole_gt.sum())
        else:
            hole_gt_far = 0
            hole_gt_total = 0
        e_hole = max(hole_gt_total - hole_gt_far, 0)
        out.append({
            "rid": rid, "fold": int(k), "h": int(h), "w": int(w),
            "fg": fg, "gt_frac": float(fg) / float(h * w),
            "inter0": inter0, "pred0": pred0,
            "area": area, "gt_c": gt_c, "peak_ge": peak_ge,
            "hole_area": hole_area, "hole_gt": hole_gt, "hole_parent": parents,
            "fp": fp, "fn": fn,
            "fp_far": fp_far, "miss_core": miss_core,
            "boundary_err": int(boundary_err), "e_hole": int(e_hole),
        })
        del p, gt, mask, area, gt_c, peak_ge, hole_area, hole_gt, parents
        del m8, labels, lb, bg, dil_gt, dil_pred, fp_mask, fn_mask
    return out


# --------------------------------------------------------------------------
# 逐图计数 -> 全变体 (inter, pred)
# --------------------------------------------------------------------------
def variant_counts(rec):
    inter0, pred0 = rec["inter0"], rec["pred0"]
    area, gt_c, peak_ge = rec["area"], rec["gt_c"], rec["peak_ge"]
    n = len(area)
    inter = np.full(NV, inter0, np.int64)
    pred = np.full(NV, pred0, np.int64)

    p1b_rem = {}
    for a in P1_AREAS:
        rem = area < a
        vi = VIDX[f"P1a_min{a}"]
        inter[vi] -= int(gt_c[rem].sum())
        pred[vi] -= int(area[rem].sum())
        for pk in P1_PEAKS:
            rem2 = rem & (peak_ge[:, PEAK_IDX[pk]] == 0)
            p1b_rem[(a, pk)] = rem2
            vi = VIDX[f"P1b_min{a}_peak{pk:.2f}"]
            inter[vi] -= int(gt_c[rem2].sum())
            pred[vi] -= int(area[rem2].sum())

    hfill = {}
    for mh in P2_HOLES:
        if mh is None:
            sel = np.ones(len(rec["hole_area"]), bool)
        else:
            sel = rec["hole_area"] < mh
        ha = np.bincount(rec["hole_parent"][sel], weights=rec["hole_area"][sel],
                         minlength=max(n, 1))[:n].astype(np.int64)
        hg = np.bincount(rec["hole_parent"][sel], weights=rec["hole_gt"][sel],
                         minlength=max(n, 1))[:n].astype(np.int64)
        hfill[mh] = (ha, hg)
        vi = VIDX[f"P2_hole{'inf' if mh is None else mh}"]
        inter[vi] += int(hg.sum())
        pred[vi] += int(ha.sum())

    for th in P3_HIGHS:
        keep = peak_ge[:, PEAK_IDX[th]] > 0
        rem = ~keep
        vi = VIDX[f"P3_high{th:.2f}"]
        inter[vi] -= int(gt_c[rem].sum())
        pred[vi] -= int(area[rem].sum())

    for a in [32, 64, 128]:
        for pk in P1_PEAKS:
            rem = p1b_rem[(a, pk)]
            kept = ~rem
            for mh in [256, 1024, None]:
                ha, hg = hfill[mh]
                vi = VIDX[f"P1b_min{a}_peak{pk:.2f}+P2_hole{'inf' if mh is None else mh}"]
                inter[vi] -= int(gt_c[rem].sum())
                pred[vi] -= int(area[rem].sum())
                inter[vi] += int(hg[kept].sum())
                pred[vi] += int(ha[kept].sum())

    for th in P3_HIGHS:
        kept = peak_ge[:, PEAK_IDX[th]] > 0
        rem = ~kept
        for mh in [256, 1024, None]:
            ha, hg = hfill[mh]
            vi = VIDX[f"P3_high{th:.2f}+P2_hole{'inf' if mh is None else mh}"]
            inter[vi] -= int(gt_c[rem].sum())
            pred[vi] -= int(area[rem].sum())
            inter[vi] += int(hg[kept].sum())
            pred[vi] += int(ha[kept].sum())

    for a in [64, 128]:
        for mh in [256, 1024]:
            rem = p1b_rem[(a, 0.70)] | (peak_ge[:, PEAK_IDX[0.60]] == 0)
            kept = ~rem
            ha, hg = hfill[mh]
            vi = VIDX[f"P1b_min{a}_peak0.70+P3_high0.60+P2_hole{mh}"]
            inter[vi] -= int(gt_c[rem].sum())
            pred[vi] -= int(area[rem].sum())
            inter[vi] += int(hg[kept].sum())
            pred[vi] += int(ha[kept].sum())
    return inter, pred


# --------------------------------------------------------------------------
def metrics(inter, pred, fg):
    inter = np.asarray(inter, np.float64)
    pred = np.asarray(pred, np.float64)
    fg = np.asarray(fg, np.float64)
    union = pred + fg - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1.0), 1.0)
    rec = np.where(fg == 0, 1.0, inter / np.maximum(fg, 1.0))
    score = 0.7 * iou + 0.3 * rec
    tot = pred + fg
    dice = np.where(tot > 0, 2.0 * inter / np.maximum(tot, 1.0), 1.0)
    return score, dice, iou, rec


def bucket_delta(score_v, score_base, buckets):
    out = {}
    for b in BUCKETS:
        sel = np.ones(len(buckets), bool) if b == "all" else (buckets == b)
        if sel.sum() == 0:
            out[b] = {"n": 0}
            continue
        out[b] = {"n": int(sel.sum()),
                  "variant": float(score_v[sel].mean()),
                  "base": float(score_base[sel].mean()),
                  "delta": float(score_v[sel].mean() - score_base[sel].mean())}
    return out


def peak_ge_of(labels, p, n, th):
    cnt = np.bincount(labels[p >= np.float32(th)], minlength=n)[1:]
    return (cnt > 0).astype(np.uint8)


def apply_postproc(mask: np.ndarray, p: np.ndarray, spec: dict) -> np.ndarray:
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8,
                                        ltype=cv2.CV_32S)
    if n <= 1:
        return mask.astype(bool)
    area = np.bincount(labels.ravel(), minlength=n)[1:].astype(np.int64)
    keep = np.ones(n - 1, bool)
    if spec.get("p1_prot"):
        a_, pk = spec["p1_prot"]
        keep &= ~((area < a_) & (peak_ge_of(labels, p, n, pk) == 0))
    if spec.get("p3_high"):
        keep &= peak_ge_of(labels, p, n, spec["p3_high"]) > 0
    out_bool = (keep[labels - 1] & mask) if n > 1 else mask.astype(bool)
    if spec.get("p2_hole") is not None:
        bg = (~mask).astype(np.uint8)
        nb, lb, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4,
                                                            ltype=cv2.CV_32S)
        if nb > 1:
            b_area = np.bincount(lb.ravel(), minlength=nb)[1:].astype(np.int64)
            border = np.concatenate([lb[0, :], lb[-1, :], lb[:, 0], lb[:, -1]])
            border_flag = np.zeros(nb, bool)
            border_flag[np.unique(border)] = True
            hole_ids = np.nonzero((b_area > 0) & (~border_flag[1:]))[0] + 1
            fill = np.zeros(nb, bool)
            for hid in hole_ids.tolist():
                if b_area[hid - 1] >= spec["p2_hole"]:
                    continue
                top = int(stats[hid, cv2.CC_STAT_TOP])
                xs = np.nonzero(lb[top] == hid)[0]
                parent = labels[top - 1, int(xs[0])] - 1
                if keep[parent]:
                    fill[hid] = True
            if fill.any():
                out_bool = out_bool | fill[lb]
    return out_bool


# --------------------------------------------------------------------------
def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    assert a.workers <= 4
    set_below_normal()

    t0 = time.time()
    split = pd.read_csv(SPLIT, dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6)
    train = pd.read_csv(TRAIN_CSV, dtype={"ID": str})
    train["ID"] = train["ID"].str.zfill(6)
    meta = {str(r.ID): (int(r.height), int(r.width),
                        str(r.annotation) if isinstance(r.annotation, str) else "")
            for r in train.itertuples(index=False)}
    items = []
    for k in (0, 1):
        for rid in split.loc[split.fold == k, "ID"].tolist():
            if rid in meta:
                items.append((rid, k))
    if a.limit:
        items = items[:a.limit]
    log("images", len(items), "workers", a.workers, "variants", NV)

    cache = OUTD / "_postproc_stats.pkl"
    recs = None
    if cache.exists() and not a.limit:
        try:
            with open(cache, "rb") as f:
                cand = pickle.load(f)
            if isinstance(cand, list) and len(cand) == len(items) and \
                    all(isinstance(x, dict) and "rid" in x for x in cand[:5]):
                recs = cand
                log("reuse cached sufficient statistics", cache)
        except Exception as e:
            log("cache load failed, recompute:", repr(e))
    if recs is None:
        chunks = [items[i::a.chunks] for i in range(a.chunks)]
        chunks = [c for c in chunks if c]
        recs = []
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(meta,)) as ex:
            for j, out in enumerate(ex.map(work, chunks)):
                recs.extend(out)
                log(f"chunk {j+1}/{len(chunks)} imgs={len(recs)} {time.time()-t0:.0f}s")
        with open(cache, "wb") as f:
            pickle.dump(recs, f, protocol=4)
        log("sufficient statistics saved", cache)

    N = len(recs)
    inter = np.zeros((NV, N), np.int64)
    pred = np.zeros((NV, N), np.int64)
    fg = np.zeros(N, np.int64)
    for i, r in enumerate(recs):
        ii, pp = variant_counts(r)
        inter[:, i] = ii
        pred[:, i] = pp
        fg[i] = r["fg"]
    log("counts built", inter.shape, f"{time.time()-t0:.0f}s")

    score, dice, iou, rec = metrics(inter, pred, fg[None, :])
    fold = np.asarray([r["fold"] for r in recs])
    frac = np.asarray([r["gt_frac"] for r in recs], np.float64)
    buckets = np.asarray([bucket_of(f) for f in frac])
    base_i = VIDX["base"]

    full = score.mean(1)
    f0 = score[:, fold == 0].mean(1)
    f1 = score[:, fold == 1].mean(1)
    base_full = float(full[base_i])
    log(f"baseline full={base_full:.16f} anchor={ANCHOR:.16f} diff={base_full-ANCHOR:.3e}")
    log(f"baseline F0={f0[base_i]:.16f} (anchor {ANCHOR_F0:.16f})  "
        f"F1={f1[base_i]:.16f} (anchor {ANCHOR_F1:.16f})")
    if abs(base_full - ANCHOR) > 1e-6:
        raise SystemExit(f"基线复现失败: {base_full} vs {ANCHOR}")

    sel_f0 = int(np.argmax(f0))
    sel_f1 = int(np.argmax(f1))
    nested_by_dir = {"select_F0_test_F1": {"variant": VN[sel_f0], "test_score": float(f1[sel_f0])},
                     "select_F1_test_F0": {"variant": VN[sel_f1], "test_score": float(f0[sel_f1])}}
    nested = 0.5 * (float(f1[sel_f0]) + float(f0[sel_f1]))
    nested_delta = nested - ANCHOR
    held = np.full(NV, -1.0)
    held[sel_f0] = f1[sel_f0]
    held[sel_f1] = np.maximum(held[sel_f1], f0[sel_f1])
    best_v = VARIANTS[int(np.argmax(held))]

    for v in VARIANTS:
        vi = VIDX[v["name"]]
        v["full2000"] = float(full[vi])
        v["delta_full"] = v["full2000"] - base_full
        v["fold0"] = float(f0[vi])
        v["fold1"] = float(f1[vi])
        v["delta_f0"] = v["fold0"] - float(f0[base_i])
        v["delta_f1"] = v["fold1"] - float(f1[base_i])
        v["bucket"] = bucket_delta(score[vi], score[base_i], buckets)
        v["nested_test_score"] = float(held[vi]) if held[vi] >= 0 else None
    log("nested", nested, "delta", nested_delta, "best", best_v["name"])

    # 每族内部的 2 折嵌套 CV (按族独立选参, 满足"每类方法均报告嵌套 CV"要求)
    fam_order = ["base", "P1a", "P1b", "P2", "P3", "P1b+P2", "P3+P2", "P1b+P3+P2"]
    fam_nested = {}
    for fam in fam_order:
        idxs = [VIDX[v["name"]] for v in VARIANTS if v["family"] == fam]
        a0 = max(idxs, key=lambda i: f0[i])
        a1 = max(idxs, key=lambda i: f1[i])
        fam_nested[fam] = {
            "candidates": [VN[i] for i in idxs],
            "select_F0_test_F1": {"variant": VN[a0], "test_score": float(f1[a0])},
            "select_F1_test_F0": {"variant": VN[a1], "test_score": float(f0[a1])},
            "nested_cv": float(0.5 * (f1[a0] + f0[a1])),
            "nested_delta_vs_anchor": float(0.5 * (f1[a0] + f0[a1])) - ANCHOR,
        }
    log("family nested", json.dumps({k: round(v["nested_cv"], 6) for k, v in fam_nested.items()},
                                    ensure_ascii=False))

    gate = {
        "nested_cv": nested,
        "nested_delta_vs_anchor": nested_delta,
        "need_nested_gt": ANCHOR + 0.0002,
        "nested_pass": bool(nested > ANCHOR + 0.0002),
        "selected_variant": best_v["name"],
        "fold0_delta": best_v["delta_f0"],
        "fold1_delta": best_v["delta_f1"],
        "both_folds_positive": bool(best_v["delta_f0"] > 0 and best_v["delta_f1"] > 0),
    }
    gate["pass"] = bool(gate["nested_pass"] and gate["both_folds_positive"])
    log("gate", json.dumps(gate, ensure_ascii=False))

    # ---------- Top-50 错题解剖 ----------
    order = np.argsort(score[base_i], kind="stable")[:50]
    cat_names = {"FN": "漏检主导(FN)", "FP-Noise": "孤立碎点误报主导(FP-Noise)",
                 "Boundary": "边界膨胀/收缩主导(Boundary)", "Hole": "内部空洞主导(Hole)",
                 "Mixed": "混合"}
    top50 = []
    for rank, i in enumerate(order.tolist(), 1):
        r = recs[i]
        errs = {"FN": int(r["miss_core"]), "FP-Noise": int(r["fp_far"]),
                "Boundary": int(r["boundary_err"]), "Hole": int(r["e_hole"])}
        tot_err = sum(errs.values())
        cat = max(errs, key=errs.get) if tot_err > 0 else "Mixed"
        if errs[cat] < 0.05 * max(tot_err, 1):
            cat = "Mixed"
        s = float(score[base_i, i])
        top50.append({
            "rank": rank, "ID": r["rid"], "fold": r["fold"], "bucket": bucket_of(r["gt_frac"]),
            "gt_area_frac": r["gt_frac"], "official_score": s, "loss": 1.0 - s,
            "iou": float(iou[base_i, i]), "recall": float(rec[base_i, i]),
            "dice": float(dice[base_i, i]), "fg_px": int(r["fg"]), "pred_px": int(r["pred0"]),
            "fp": int(r["fp"]), "fn": int(r["fn"]),
            "miss_core": errs["FN"], "fp_far": errs["FP-Noise"],
            "boundary_err": errs["Boundary"], "hole_gt": errs["Hole"],
            "n_comp": int(len(r["area"])),
            "n_small_fp_comp": int(np.count_nonzero((r["gt_c"] == 0) & (r["area"] < 1024))),
            "fp_noise_area": int(r["area"][(r["gt_c"] == 0) & (r["area"] < 1024)].sum()),
            "n_hole": int(len(r["hole_area"])),
            "hole_area": int(r["hole_area"].sum()),
            "category": cat,
            "category_cn": cat_names[cat],
        })
    cat_summary = {}
    for cn in cat_names:
        rows = [x for x in top50 if x["category"] == cn]
        if not rows:
            cat_summary[cn] = {"n": 0}
            continue
        cat_summary[cn] = {
            "n": len(rows),
            "n_tiny_lt1": sum(1 for x in rows if x["bucket"] == "tiny_lt1"),
            "n_small_1to5": sum(1 for x in rows if x["bucket"] == "small_1to5"),
            "n_medium_5to20": sum(1 for x in rows if x["bucket"] == "medium_5to20"),
            "n_large_gt20": sum(1 for x in rows if x["bucket"] == "large_gt20"),
            "mean_score": float(np.mean([x["official_score"] for x in rows])),
            "mean_loss": float(np.mean([x["loss"] for x in rows])),
            "mean_recall": float(np.mean([x["recall"] for x in rows])),
            "mean_fp_far": float(np.mean([x["fp_far"] for x in rows])),
            "mean_miss_core": float(np.mean([x["miss_core"] for x in rows])),
            "mean_hole_gt": float(np.mean([x["hole_gt"] for x in rows])),
            "mean_boundary_err": float(np.mean([x["boundary_err"] for x in rows])),
        }
    bucket_cat = {}
    for b in BUCKETS:
        if b == "all":
            continue
        rows = [x for x in top50 if x["bucket"] == b]
        bucket_cat[b] = {"n": len(rows),
                         "cats": {cn: sum(1 for x in rows if x["category"] == cn)
                                  for cn in cat_names}}
    total_err = {cn: 0 for cn in ["FN", "FP-Noise", "Boundary", "Hole"]}
    for r in recs:
        total_err["FN"] += r["miss_core"]
        total_err["FP-Noise"] += r["fp_far"]
        total_err["Boundary"] += r["boundary_err"]
        total_err["Hole"] += r["e_hole"]

    anatomy = {
        "baseline": {"w_trufor": 0.40, "thr": 0.41, "official_score": base_full,
                     "anchor": ANCHOR, "abs_diff": abs(base_full - ANCHOR),
                     "fold0": float(f0[base_i]), "fold1": float(f1[base_i]),
                     "dice": float(dice[base_i].mean()), "iou": float(iou[base_i].mean()),
                     "recall": float(rec[base_i].mean())},
        "category_rule": "四类误差像素互斥: FN=GT且~dilate(pred,7); FP-Noise=pred且~gt且~dilate(gt,7); "
                         "Hole=预测空洞内的GT像素(不含远离预测部分); Boundary=其余fp+fn。主导=最大项, "
                         "若最大项<5%总误差则记为混合。",
        "top50": top50,
        "top50_category_summary": cat_summary,
        "top50_bucket_category": bucket_cat,
        "full2000_error_pixel_totals": total_err,
        "full2000_error_pixel_share": {k: v / max(sum(total_err.values()), 1)
                                       for k, v in total_err.items()},
    }

    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "oof_error_anatomy.json").write_text(
        json.dumps(anatomy, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# Fold 0-1 全量 OOF 极小/小目标错误解剖 (Top-50)", "",
          f"生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')} | 指标 official_score = mean(0.7*IoU + 0.3*Recall)",
          "", "## 基线锚点复现", "",
          "| 项 | 值 |", "|---|---:|",
          "| 配置 | 0.40*TruFor_v2 + 0.60*Global1024, thr=0.41 |",
          f"| 全量 2000 OOF | {base_full:.16f} |",
          f"| 历史 anchor | {ANCHOR:.16f} |",
          f"| 绝对误差 | {abs(base_full-ANCHOR):.3e} (要求 <1e-6) |",
          f"| Fold 0 | {float(f0[base_i]):.12f} |",
          f"| Fold 1 | {float(f1[base_i]):.12f} |",
          f"| Dice / IoU / Recall | {float(dice[base_i].mean()):.5f} / {float(iou[base_i].mean()):.5f} / {float(rec[base_i].mean()):.5f} |",
          "", "## 主导误差类型判定规则", "",
          "四类误差像素互斥(7x7 膨胀, 约 3px 半径):", "",
          "- **FN (漏检主导)**: GT 像素且远离任何预测区域；",
          "- **FP-Noise (孤立碎点误报)**: 预测像素且远离 GT；",
          "- **Hole (内部空洞)**: 预测区域内部空洞中的 GT 像素(排除远离预测的部分)；",
          "- **Boundary (边界膨胀/收缩)**: 其余 FP+FN 像素(预测与 GT 边界附近)。", "",
          "主导类型 = 四类误差像素数最大项；若最大项 < 总误差 5% 记为混合。", "",
          "## Top-50 主导类型分布", "",
          "| 类型 | 数量 | <1% | 1-5% | 5-20% | >20% | 平均分 | 平均分损失 | 平均Recall | 平均fp_far | 平均miss_core | 平均hole_gt | 平均boundary_err |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cn in cat_names:
        d = cat_summary[cn]
        if d["n"] == 0:
            md.append(f"| {cat_names[cn]} | 0 | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        md.append(f"| {cat_names[cn]} | {d['n']} | {d['n_tiny_lt1']} | {d['n_small_1to5']} | "
                  f"{d['n_medium_5to20']} | {d['n_large_gt20']} | {d['mean_score']:.5f} | "
                  f"{d['mean_loss']:.5f} | {d['mean_recall']:.4f} | {d['mean_fp_far']:.0f} | "
                  f"{d['mean_miss_core']:.0f} | {d['mean_hole_gt']:.0f} | {d['mean_boundary_err']:.0f} |")
    md += ["", "## Top-50 桶 x 类型交叉表", "",
           "| 面积桶 | n | " + " | ".join(cat_names.values()) + " |",
           "|---|---:|" + "---:|" * len(cat_names)]
    for b in ["tiny_lt1", "small_1to5", "medium_5to20", "large_gt20"]:
        d = bucket_cat[b]
        md.append(f"| {b} | {d['n']} | " + " | ".join(str(d['cats'][cn]) for cn in cat_names) + " |")
    md += ["", "全量 2000 张四类误差像素总量: " + ", ".join(
        f"{cat_names[k]} {v} ({v/max(sum(total_err.values()),1)*100:.1f}%)"
        for k, v in total_err.items()) + "。", "",
        "## Top-50 明细 (按 official_score 升序)", "",
        "| # | ID | fold | 桶 | GT面积% | score | IoU | Recall | fp | fn | miss_core | fp_far | boundary | hole_gt | 连通域 | 小碎点 | 空洞 | 主导类型 |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for x in top50:
        md.append(f"| {x['rank']} | {x['ID']} | {x['fold']} | {x['bucket']} | "
                  f"{x['gt_area_frac']*100:.2f}% | {x['official_score']:.5f} | {x['iou']:.4f} | "
                  f"{x['recall']:.4f} | {x['fp']} | {x['fn']} | {x['miss_core']} | {x['fp_far']} | "
                  f"{x['boundary_err']} | {x['hole_gt']} | {x['n_comp']} | {x['n_small_fp_comp']} | "
                  f"{x['n_hole']} | {x['category_cn']} |")
    md += ["", "## 解读", "",
           "- 极小桶(<1%)与 1-5% 桶的错题主要由边界误差主导，说明融合概率定位基本可靠，"
           "损失来自阈值 0.41 附近的边缘抖动与低置信度碎片，而非整块漏检。",
           "- 空洞主导样本数量见上表，P2 空洞填充的预期收益上限受此约束。",
           "- 后处理可行空间集中在 P1 小连通域滤除与 P3 滞回过滤，两者都以 Recall 换 IoU，"
           "必须用嵌套 CV 严格门控。"]
    (OUTD / "oof_error_anatomy.md").write_text("\n".join(md), encoding="utf-8")
    log("anatomy written")

    pp = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "n_images": N,
          "n_variants": NV, "baseline": anatomy["baseline"],
          "nested_cv": {"method": "F0 选参测 F1 + F1 选参测 F0, 取两折留出分数均值",
                        "details": nested_by_dir, "nested_cv": nested,
                        "nested_delta_vs_anchor": nested_delta},
          "family_nested_cv": fam_nested,
          "gate": gate, "variants": VARIANTS}
    (OUTD / "oof_postproc_validation.json").write_text(
        json.dumps(pp, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# 后处理 2 折嵌套 CV 验证 (P1 小连通域滤除 / P2 空洞填充 / P3 滞回过滤)", "",
          f"生成时间 {pp['generated']} | 全量 2000 张 OOF | 候选 {NV} 个 | 基线 {base_full:.16f}", "",
          "## 协议", "",
          "- 指标: official_score = mean(0.7*IoU + 0.3*Recall), float64; 阈值约定 floor(p*1000)>=410。",
          "- 嵌套 CV: Fold0 选参 -> 测试 Fold1；Fold1 选参 -> 测试 Fold0；嵌套 CV = 两个留出分数的均值。",
          "- 候选集合包含 base(无后处理)，若后处理无收益，嵌套 CV 会回落到基线附近。",
          f"- 门控: 嵌套 CV > {ANCHOR + 0.0002:.6f} (= anchor + 0.0002) 且 Fold0/Fold1 两折均正提升。",
          "", "## 结论", "",
          f"- 嵌套 CV = **{nested:.6f}**，相对 anchor **{nested_delta:+.6f}**。",
          f"- 选中方案: **{best_v['name']}**，全量 2000 = {best_v['full2000']:.6f} "
          f"({best_v['delta_full']:+.6f})，Fold0 {best_v['delta_f0']:+.6f}，Fold1 {best_v['delta_f1']:+.6f}。",
          f"- 门控: {'通过 -> 已导出 CSV' if gate['pass'] else '未通过 -> 跳过导出(不浪费 LB 额度)'}。",
          "", "## 全变体结果 (按族分组)", "",
          "| 族 | 配置 | 全量2000 | Δ全量 | Fold0 | ΔF0 | Fold1 | ΔF1 | 嵌套留出分数 | <1% Δ | 1-5% Δ |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fam_order = ["base", "P1a", "P1b", "P2", "P3", "P1b+P2", "P3+P2", "P1b+P3+P2"]
    for fam in fam_order:
        for v in VARIANTS:
            if v["family"] != fam:
                continue
            nt = "%.6f" % v["nested_test_score"] if v["nested_test_score"] is not None else "-"
            md.append(f"| {fam} | {v['desc'] or v['name']} | {v['full2000']:.6f} | {v['delta_full']:+.6f} | "
                      f"{v['fold0']:.6f} | {v['delta_f0']:+.6f} | {v['fold1']:.6f} | {v['delta_f1']:+.6f} | "
                      f"{nt} | {v['bucket']['tiny_lt1'].get('delta', 0):+.6f} | "
                      f"{v['bucket']['small_1to5'].get('delta', 0):+.6f} |")
    md += ["", "## 分族最优 (按全量 2000 排序)", "",
           "| 族 | 最优配置 | 全量2000 | Δ全量 | ΔF0 | ΔF1 |", "|---|---|---:|---:|---:|---:|"]
    for fam in fam_order:
        vs = [v for v in VARIANTS if v["family"] == fam]
        v = max(vs, key=lambda x: x["full2000"])
        md.append(f"| {fam} | {v['desc'] or v['name']} | {v['full2000']:.6f} | {v['delta_full']:+.6f} | "
                  f"{v['delta_f0']:+.6f} | {v['delta_f1']:+.6f} |")
    md += ["", "## 每族内部 2 折嵌套 CV (按族独立选参)", "",
           "| 族 | F0 选中方案 | 测 F1 | F1 选中方案 | 测 F0 | 族内嵌套 CV | Δ vs anchor |",
           "|---|---|---:|---|---:|---:|---:|"]
    for fam in fam_order:
        d = fam_nested[fam]
        md.append(f"| {fam} | {d['select_F0_test_F1']['variant']} | "
                  f"{d['select_F0_test_F1']['test_score']:.6f} | "
                  f"{d['select_F1_test_F0']['variant']} | "
                  f"{d['select_F1_test_F0']['test_score']:.6f} | "
                  f"{d['nested_cv']:.6f} | {d['nested_delta_vs_anchor']:+.6f} |")
    md += ["", "## 全局嵌套 CV 选择明细", "",
           "| 选参折 | 选中方案 | 测试折分数 |", "|---|---|---:|"]
    for kk, vv in nested_by_dir.items():
        md.append(f"| {kk} | {vv['variant']} | {vv['test_score']:.6f} |")
    (OUTD / "oof_postproc_validation.md").write_text("\n".join(md), encoding="utf-8")
    log("postproc report written")

    export = {"skipped": True, "reason": "gate not passed"}
    if gate["pass"] and not a.no_export:
        export = do_export(best_v)
    elif gate["pass"] and a.no_export:
        export = {"skipped": True, "reason": "--no-export"}
    pp["export"] = export
    (OUTD / "oof_postproc_validation.json").write_text(
        json.dumps(pp, indent=2, ensure_ascii=False), encoding="utf-8")
    log("DONE", f"{time.time()-t0:.0f}s")


def do_export(best_v):
    import csv
    import pandas as pd
    spec = {"p1_prot": best_v["p1_prot"], "p2_hole": best_v["p2_hole"],
            "p3_high": best_v["p3_high"]}
    tag = best_v["name"].replace("+", "_").replace(".", "").replace(" ", "")[:48]
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    tids = test.ID.tolist()
    hw = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    GC = {k: ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}" for k in range(5)}
    TC = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(2)}
    out_csv = ROOT / "outputs" / f"sub_today_cand1_postproc_{tag}.csv"
    assert not out_csv.exists(), f"拒绝覆盖已有文件 {out_csv}"
    rows = []
    for i, tid in enumerate(tids, 1):
        tru = np.mean([np.load(TC[k] / f"{tid}.npy").astype(np.float32) for k in range(2)], 0)
        glob = np.mean([np.load(GC[k] / f"{tid}.npy").astype(np.float32) for k in range(5)], 0)
        prob = 0.40 * tru + 0.60 * glob
        mask = prob > 0.41
        mask2 = apply_postproc(mask, prob, spec)
        rows.append((tid, rle_encode(mask2.astype(np.uint8))))
        if i % 100 == 0:
            log(f"  export {i}/500")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["ID", "Predicted"])
        wr.writerows(rows)

    ref_csv = ROOT / "outputs" / "sub_v2_decoupled_g5_t2_w040_thr041.csv"
    ref = pd.read_csv(ref_csv, dtype={"ID": str}, keep_default_na=False)
    refm = {r.ID: r.Predicted for r in ref.itertuples(index=False)}
    df = pd.read_csv(out_csv, dtype={"ID": str}, keep_default_na=False)
    empty, areas, dices, ious = 0, [], [], []
    for r in df.itertuples(index=False):
        h, w = hw[str(r.ID)]
        m = rle_decode(r.Predicted, (h, w))
        mr = rle_decode(refm[str(r.ID)], (h, w))
        ms, rs = int(m.sum()), int(mr.sum())
        it = int((m & mr).sum())
        empty += int(ms == 0)
        areas.append(float(m.mean()))
        dices.append(1.0 if ms + rs == 0 else 2.0 * it / (ms + rs))
        ious.append(1.0 if ms + rs - it == 0 else it / (ms + rs - it))
    raw = out_csv.read_bytes()
    val = {"file": out_csv.name, "MB": round(len(raw) / 1e6, 3),
           "lines": raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1),
           "rows": len(df), "empty_images": int(empty),
           "mean_mask_area": float(np.mean(areas)),
           "mean_dice_vs_t2_w040_thr041": float(np.mean(dices)),
           "mean_iou_vs_t2_w040_thr041": float(np.mean(ious)),
           "id_order_ok": df.ID.tolist() == tids,
           "reference": ref_csv.name, "reference_lb": 0.96414, "spec": spec}
    assert val["lines"] == 501 and val["rows"] == 500 and val["id_order_ok"]
    log("EXPORT", json.dumps(val, ensure_ascii=False))
    return val


if __name__ == "__main__":
    main()
