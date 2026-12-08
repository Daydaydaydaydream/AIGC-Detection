# -*- coding: utf-8 -*-
"""Stage 4 消融速测：EMA 权重 / 8-view D4 TTA / overlap 0.50（Fold 0，可扩展到 5 折）。

本脚本是"明天 5 折训练全部完成后的可一键运行探针"，今天只允许
py_compile 与 --dry-run / --list-ablations，严禁真实 GPU 推理。

设计要点
--------
1) 复用现有推理实现，不另写模型：
   * 模型容器与推理入口：models/iml_pretrained.py 的 TruForIML + TruForIML.predict_native
     （内部就是 inference/sliding_window.py 的 Gaussian 滑窗融合）。
   * TTA 包装逻辑复制自 scripts/infer_trufor_v2_fold.py 的 tta()（4-view:
     none/hflip/rot180/vflip，overlap=0.33, tile=640, batch=2），并扩展到 8 个 D4 视角。
     8-view 的"正变换 -> 预测 -> 逆变换"顺序与 scripts/infer_global1024_v2.py 中已验证的
     torch 版 (rot90 k + flip 再逆 flip + rot90 -k) 完全一致，这里用 numpy 实现并在
     --dry-run 中用"代数 roundtrip + 恒等预测端到端"两项自检验证逆变换正确性。
   * 指标定义复用 metrics_and_loss.rle_decode 与官方 official_score 口径
     (0.7*IoU + 0.3*Recall)，但按本任务要求改为 float64 + 1001-bin 流式直方图累计，
     不使用 cv2.calcHist（规避 8-bit 直方图上限/溢出问题）。
   * 融合口径与 scripts/stage3_fold_pipeline.py 完全一致：0.40*TruFor + 0.60*Global1024，
     阈值 thr=0.41。

2) 三组消融（默认 base_weight=ema，可 --base-weight model/mix 复跑）：
   A 权重：ck["model"] / ck["ema"] / 两者 50-50 概率平均（均为 4-view, overlap 0.33）
   B TTA ：8-view D4 TTA vs 4-view（overlap 0.33, base 权重）
   C 重叠：overlap 0.50 vs 0.33（4-view, base 权重）

3) 每张图只跑一次各"唯一前向组件"，然后在内存里组合各消融变体；概率图默认不落盘
   （--save-prob none；开启时只写 outputs/phase5_v2/_stage4_probe/cache/ 下）。
   流式统计（每图 1001-bin 直方图 -> 逐图指标求和）用 checkpoint.npz 断点续跑，
   不会覆盖任何历史目录。

4) 输出：outputs/phase5_v2/stage4_probe_ema_tta_f0_report.json / .md（新文件），
   临时缓存与 dry-run 计划只写 outputs/phase5_v2/_stage4_probe/。

安全约束
--------
* 脚本默认 --device auto：若外部显式设置 CUDA_VISIBLE_DEVICES='' 则走 CPU；
  --dry-run / --list-ablations 强制 CPU 且不 import torch（更不触碰 torch.cuda）。
* 真实运行前必须确认训练已结束；脚本启动时进程优先级设为 BELOW_NORMAL(0x4000)，
  OMP/MKL/OPENBLAS_NUM_THREADS=1，并打印设备信息供审计。
* 今天（后台训练 fold2 期间）只运行 py_compile 与 --dry-run，不启动任何推理。
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
import datetime
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 只依赖 numpy/cv2 的滑窗实现（不 import torch），dry-run 自检也用它。
from inference.sliding_window import sliding_window_predict, _tile_starts  # noqa: E402

# ---------------------------------------------------------------------------
# 常量与路径（全部只读路径 + 只允许新建的 _stage4_probe / report 文件）
# ---------------------------------------------------------------------------
SPLIT_CSV = ROOT / "splits" / "folds_phash5.csv"
DATA_DIR = ROOT / "AIGC Detection Dataset 2026"
TRAIN_CSV = DATA_DIR / "train.csv"
TRUFOR_DIR = ROOT / "outputs" / "phase5_v2" / "trufor_v2_1to1"
GLOBAL_DIR = ROOT / "outputs" / "phase5_v2" / "global1024_seg"
PROBE_DIR = ROOT / "outputs" / "phase5_v2" / "_stage4_probe"
REPORT_JSON = ROOT / "outputs" / "phase5_v2" / "stage4_probe_ema_tta_f0_report.json"
REPORT_MD = ROOT / "outputs" / "phase5_v2" / "stage4_probe_ema_tta_f0_report.md"

NBINS = 1001            # 0.001 分辨率，bin j = [j/1000, (j+1)/1000)
BIN_SCALE = 1000.0
W_FUSE = 0.40
T_FUSE = 0.41
W_GLOBAL = 1.0 - W_FUSE
FUSE_IDX = int(round(T_FUSE * BIN_SCALE))       # 410 -> 从 bin410 起算
TILE_DEFAULT = 640
TTA_BATCH_DEFAULT = 2

# 4-view 与 scripts/infer_trufor_v2_fold.py 的 TTA 顺序/语义一致：
# none / hflip / rot180 / vflip
VIEWS_4 = ((0, False), (0, True), (2, False), (2, True))
VIEW_NAMES_4 = ("none", "hflip", "rot180", "vflip")

BUCKET_LABELS = ("empty", "lt1", "1to5", "5to20", "gt20", "all")
BUCKET_ALL_IDX = BUCKET_LABELS.index("all")

TAGS = ("fused", "trufor")
N_METRICS = 5  # score_sum, dice_sum, iou_sum, recall_sum, pred_sum

# 耗时标定：来自历史 OOF 落盘时间跨度（只读实测，见 audit 文档）
CALIB_4V_SECONDS = {
    "fold0": 2850.0,   # outputs/phase5_v2/trufor_v2_1to1/fold0/oof 首末文件 mtime 跨度
    "fold1": 5174.6,   # fold1 同法（当次可能受其他任务干扰，作为悲观上界）
}
CALIB_BASIS = ("4-view/overlap0.33/tile640 单折 OOF 全量推理耗时由 OOF .npy 首末 mtime "
               "跨度实测：fold0=2850.0s, fold1=5174.6s；用于 dry-run 的单 tile-view 吞吐估算。")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _set_low_priority():
    """Windows: BELOW_NORMAL_PRIORITY_CLASS = 0x4000。"""
    try:
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass


def _set_thread_env():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return out


# ---------------------------------------------------------------------------
# D4 TTA（4-view 与现有脚本语义一致；8-view 为完整二面体群）
# ---------------------------------------------------------------------------
def d4_views(n_views):
    if n_views == 4:
        return list(VIEWS_4)
    if n_views == 8:
        return [(k, flip) for k in range(4) for flip in (False, True)]
    raise ValueError("n_views 只能是 4 或 8，收到 %r" % (n_views,))


def apply_d4_view(rgb, k, flip):
    """正变换：先 rot90(k) 再可选水平翻转。"""
    out = np.rot90(rgb, k) if k else rgb
    if flip:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def invert_d4_view(prob, k, flip):
    """逆变换：先逆水平翻转，再 rot90(-k)。"""
    out = prob[:, ::-1] if flip else prob
    if k:
        out = np.rot90(out, -k)
    return np.ascontiguousarray(out)


def tta_d4(predict_native, rgb, tile_size, overlap, n_views, batch_size=TTA_BATCH_DEFAULT):
    """4/8-view TTA：每视角 1:1 滑窗预测 -> 逆变换回原朝向 -> 概率平均。

    复用 TruForIML.predict_native（即 inference.sliding_window.sliding_window_predict），
    4-view 时逐视角操作与平均方式与 scripts/infer_trufor_v2_fold.py 的 tta() 一致。
    """
    preds = []
    for k, flip in d4_views(n_views):
        img = apply_d4_view(rgb, k, flip)
        p = predict_native(img, tile_size=tile_size, overlap=overlap,
                           batch_size=batch_size)
        preds.append(invert_d4_view(np.asarray(p, dtype=np.float32), k, flip))
    return np.mean(preds, axis=0).astype(np.float32)


def self_test_d4(verbose=True):
    """不读图、不加载模型的 D4 变换正确性自检。

    1) 8 个 D4 视角的 apply -> invert 必须是恒等；
    2) 4-view 子集必须与 scripts/infer_trufor_v2_fold.py 中手写的
       none/hflip/rot180/vflip 操作逐元素一致；
    3) 用"恒等预测"（tile 预测值 = 该 tile 第 0 通道/255）走完整 tta_d4
       (含 Gaussian 滑窗融合) 后，4/8-view 结果都应等于原图第 0 通道/255。
       该测试同时验证每个视角的逆变换朝向与滑窗拼接的一致性。
    """
    report = {"ok": True, "checks": []}
    rng = np.random.default_rng(20261208)

    max_rt = 0.0
    for k in range(4):
        for flip in (False, True):
            x = rng.random((37, 53), dtype=np.float32)
            y = invert_d4_view(apply_d4_view(x, k, flip), k, flip)
            max_rt = max(max_rt, float(np.abs(y - x).max()))
    ok1 = max_rt == 0.0
    report["checks"].append({"name": "d4_roundtrip_all_8_views",
                             "max_abs_diff": max_rt, "ok": ok1})
    report["ok"] &= ok1

    x = rng.random((41, 67, 3), dtype=np.float32)
    manual = {
        "none": x,
        "hflip": x[:, ::-1],
        "rot180": x[::-1, ::-1],
        "vflip": x[::-1, :],
    }
    diffs = {}
    for idx, (k, flip) in enumerate(VIEWS_4):
        name = VIEW_NAMES_4[idx]
        diffs[name] = float(np.abs(
            apply_d4_view(x, k, flip).astype(np.float64) - manual[name]).max())
    ok2 = max(diffs.values()) == 0.0
    report["checks"].append({"name": "4view_matches_legacy_ops",
                             "per_view_max_abs_diff": diffs, "ok": ok2})
    report["ok"] &= ok2

    img = rng.integers(0, 256, size=(301, 437, 3), dtype=np.uint8)

    def fake_predict(image, tile_size, overlap, batch_size):
        def tile_fn(tiles):
            return tiles[..., 0].astype(np.float32) / 255.0
        return sliding_window_predict(tile_fn, image, tile_size=tile_size,
                                      overlap=overlap, batch_size=batch_size)

    expected = img[..., 0].astype(np.float32) / 255.0
    e2e = {}
    for nv in (4, 8):
        out = tta_d4(fake_predict, img, tile_size=128, overlap=0.33,
                     n_views=nv, batch_size=4)
        e2e["%dview" % nv] = float(np.abs(out - expected).max())
    ok3 = max(e2e.values()) < 1e-5
    report["checks"].append({"name": "identity_predict_sliding_window_tta",
                             "max_abs_diff": e2e, "ok": ok3})
    report["ok"] &= ok3

    if verbose:
        print("[D4 自检] ok=%s" % report["ok"])
        for c in report["checks"]:
            print("   - %-40s ok=%-5s %s" % (
                c["name"], c["ok"],
                {k: v for k, v in c.items() if k not in ("name", "ok")}))
    return report


# ---------------------------------------------------------------------------
# 流式直方图与指标
# ---------------------------------------------------------------------------
def row_hist(prob, gt_bool):
    """float64 概率 -> 1001-bin 前景/背景直方图（int64）。"""
    p = np.asarray(prob, dtype=np.float64)
    idx = np.clip((p * BIN_SCALE).astype(np.int64), 0, NBINS - 1)
    F = np.bincount(idx[gt_bool], minlength=NBINS).astype(np.int64)
    B = np.bincount(idx[~gt_bool], minlength=NBINS).astype(np.int64)
    return F, B


def metric_from_hist(F, B, fg, idx=FUSE_IDX):
    """由单图直方图在阈值 idx 处算官方指标（0.7*IoU+0.3*Recall）。"""
    inter = float(F[idx:].sum())
    pred = inter + float(B[idx:].sum())
    fg = float(fg)
    union = pred + fg - inter
    iou = inter / union if union > 0 else 1.0
    rec = inter / fg if fg > 0 else 1.0
    score = 0.7 * iou + 0.3 * rec
    both = pred + fg
    dice = 2.0 * inter / both if both > 0 else 1.0
    return score, dice, iou, rec, pred


def exact_metric(pred_bool, gt_bool):
    """精确逐像素指标（仅用于校验直方图量化误差，不参与主结果）。"""
    inter = float(np.count_nonzero(pred_bool & gt_bool))
    pred = float(np.count_nonzero(pred_bool))
    fg = float(np.count_nonzero(gt_bool))
    union = pred + fg - inter
    iou = inter / union if union > 0 else 1.0
    rec = inter / fg if fg > 0 else 1.0
    score = 0.7 * iou + 0.3 * rec
    both = pred + fg
    dice = 2.0 * inter / both if both > 0 else 1.0
    return score, dice, iou, rec, pred


def bucket_index(frac):
    if frac <= 0.0:
        return BUCKET_LABELS.index("empty")
    if frac < 0.01:
        return BUCKET_LABELS.index("lt1")
    if frac < 0.05:
        return BUCKET_LABELS.index("1to5")
    if frac < 0.20:
        return BUCKET_LABELS.index("5to20")
    return BUCKET_LABELS.index("gt20")


# ---------------------------------------------------------------------------
# 元数据 / 路径 / 计划
# ---------------------------------------------------------------------------
def load_split_ids():
    import pandas as pd
    split = pd.read_csv(SPLIT_CSV, dtype={"ID": str})
    split["ID"] = split["ID"].str.zfill(6)
    return split


def load_meta_dims():
    """只读 train.csv 的 ID/height/width（不读图、不需要 annotation）。"""
    import pandas as pd
    df = pd.read_csv(TRAIN_CSV, usecols=["ID", "height", "width"], dtype={"ID": str})
    df["ID"] = df["ID"].str.zfill(6)
    return {str(r.ID): (int(r.height), int(r.width)) for r in df.itertuples(index=False)}


def count_tiles(h, w, tile, overlap):
    stride = max(1, int(round(tile * (1.0 - overlap))))
    return len(_tile_starts(h, tile, stride)) * len(_tile_starts(w, tile, stride))


def fold_tile_totals(fold, dims, tile, split=None):
    split = split if split is not None else load_split_ids()
    ids = split.loc[split.fold == fold, "ID"].tolist()
    t33 = sum(count_tiles(dims[i][0], dims[i][1], tile, 0.33) for i in ids)
    t50 = sum(count_tiles(dims[i][0], dims[i][1], tile, 0.50) for i in ids)
    return len(ids), t33, t50


def component_name(weight, views, overlap):
    return "%s_%dv_ov%02d" % (weight, views, int(round(overlap * 100)))


def component_specs(base_weight):
    """返回唯一前向组件列表 [(weight, views, overlap), ...]（按计算顺序）。"""
    specs = [("model", 4, 0.33), ("ema", 4, 0.33)]
    if base_weight == "ema":
        specs += [("ema", 8, 0.33), ("ema", 4, 0.50)]
    elif base_weight == "model":
        specs += [("model", 8, 0.33), ("model", 4, 0.50)]
    elif base_weight == "mix":
        specs += [("model", 8, 0.33), ("ema", 8, 0.33),
                  ("model", 4, 0.50), ("ema", 4, 0.50)]
    else:
        raise ValueError("base_weight 只能是 ema/model/mix")
    seen, out = set(), []
    for s in specs:
        key = component_name(*s)
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def build_variants(base_weight):
    """构造三组消融及其变体；recipe = ("single", comp) 或 ("mix", c1, c2)。"""
    cname = component_name
    mixed_4v = ("mix", cname("model", 4, 0.33), cname("ema", 4, 0.33))
    if base_weight == "mix":
        base4 = ("mix", cname("model", 4, 0.33), cname("ema", 4, 0.33))
        base8 = ("mix", cname("model", 8, 0.33), cname("ema", 8, 0.33))
        base50 = ("mix", cname("model", 4, 0.50), cname("ema", 4, 0.50))
    else:
        base4 = ("single", cname(base_weight, 4, 0.33))
        base8 = ("single", cname(base_weight, 8, 0.33))
        base50 = ("single", cname(base_weight, 4, 0.50))
    ablations = [
        {"group": "A_weight", "title": "A 权重消融（4-view, overlap 0.33）",
         "baseline": "A1_model", "variants": []},
        {"group": "B_tta", "title": "B TTA 消融（base 权重, overlap 0.33）",
         "baseline": "B1_4view", "variants": []},
        {"group": "C_overlap", "title": "C overlap 消融（base 权重, 4-view）",
         "baseline": "C1_ov33", "variants": []},
    ]
    ablations[0]["variants"] = [
        {"id": "A1_model", "label": "ck['model'] 原始权重",
         "recipe": ("single", cname("model", 4, 0.33))},
        {"id": "A2_ema", "label": "ck['ema'] EMA 权重",
         "recipe": ("single", cname("ema", 4, 0.33))},
        {"id": "A3_mix", "label": "model/ema 50-50 概率平均",
         "recipe": mixed_4v},
    ]
    ablations[1]["variants"] = [
        {"id": "B1_4view", "label": "4-view TTA", "recipe": base4},
        {"id": "B2_8view", "label": "8-view D4 TTA", "recipe": base8},
    ]
    ablations[2]["variants"] = [
        {"id": "C1_ov33", "label": "overlap 0.33", "recipe": base4},
        {"id": "C2_ov50", "label": "overlap 0.50", "recipe": base50},
    ]
    return ablations


def recipe_components(recipe):
    return list(recipe[1:])


def all_variant_ids(ablations):
    out = []
    for ab in ablations:
        for v in ab["variants"]:
            if v["id"] not in out:
                out.append(v["id"])
    return out


# ---------------------------------------------------------------------------
# 运行时设备/环境
# ---------------------------------------------------------------------------
def configure_runtime(device, dry):
    """在 import torch 之前设置环境与优先级。返回实际 device 字符串。"""
    _set_thread_env()
    _set_low_priority()
    if dry or device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    envv = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if device == "auto":
        if envv is not None and envv.strip() == "":
            return "cpu"
        return "cuda"
    if device == "cuda":
        # 真实运行日（训练结束后）显式启用 GPU；GPU 号由 STAGE4_CUDA_ID 控制
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("STAGE4_CUDA_ID", "0")
        return "cuda"
    raise ValueError("device 只能是 auto/cuda/cpu")


def probe_paths(fold):
    base = PROBE_DIR / ("fold%d" % fold)
    return {
        "probe_dir": base,
        "checkpoint": base / "checkpoint.npz",
        "run_state": base / "run_state.json",
        "manifest": base / "run_manifest.json",
        "cache": base / "cache",
    }


def report_paths(fold):
    if fold == 0:
        return REPORT_JSON, REPORT_MD
    return (ROOT / "outputs" / "phase5_v2" / ("stage4_probe_ema_tta_fold%d_report.json" % fold),
            ROOT / "outputs" / "phase5_v2" / ("stage4_probe_ema_tta_fold%d_report.md" % fold))


# ---------------------------------------------------------------------------
# dry-run 计划
# ---------------------------------------------------------------------------
def estimate_from_calibration(comps, fold_tiles, fold0_tiles, calib_seconds):
    """根据历史 4-view 单折耗时与 tile 数推算每个组件耗时。"""
    t_per_tile_view = calib_seconds / max(1.0, fold0_tiles * 4.0)
    out = {}
    for w, views, ov in comps:
        tiles = fold_tiles[("ov50" if ov >= 0.4 else "ov33")]
        out[component_name(w, views, ov)] = float(tiles * views * t_per_tile_view)
    return out


def dry_run(args):
    print("=" * 78)
    print("Stage4 EMA/TTA 探针 —— DRY RUN（不加载 torch.cuda、不读图片、不推理）")
    print("时间:", now_str())
    print("脚本:", SCRIPT_PATH)
    print("Python:", sys.version.split()[0], "|", sys.executable)
    print("=" * 78)

    dims = load_meta_dims()
    split = load_split_ids()
    fold = args.fold
    ids = split.loc[split.fold == fold, "ID"].tolist()
    ckpt = TRUFOR_DIR / ("fold%d" % fold) / "best.pt"
    repl_json, repl_md = report_paths(fold)
    tile = int(args.tile or TILE_DEFAULT)   # dry-run 不读 ckpt，按 pipeline 固定 tile=640 估算

    checks = []

    def chk(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print("  [%s] %-46s %s" % ("OK" if ok else "FAIL", name, detail))

    print("[1] 路径与配置校验")
    chk("ROOT", ROOT.exists(), str(ROOT))
    chk("split_csv", SPLIT_CSV.exists(), str(SPLIT_CSV))
    chk("train_csv", TRAIN_CSV.exists(), str(TRAIN_CSV))
    chk("fold_ids", len(ids) == 1000, "fold%d n=%d" % (fold, len(ids)))
    if ckpt.exists():
        chk("trufor_best_pt", ckpt.stat().st_size > 500 * 1024 * 1024,
            "%s (%.2f GB)" % (ckpt, ckpt.stat().st_size / 1024.0 ** 3))
    else:
        chk("trufor_best_pt", False, str(ckpt))
    goof = GLOBAL_DIR / ("fold%d" % fold) / "oof"
    chk("global_oof_dir", goof.exists(), str(goof))
    gcount = len(list(goof.glob("*.npy"))) if goof.exists() else 0
    chk("global_oof_files", gcount == len(ids), "%d/%d" % (gcount, len(ids)))
    train_img_dir = DATA_DIR / "train" / "images"
    chk("train_images_dir", train_img_dir.exists(), str(train_img_dir))
    chk("inference_module", (ROOT / "inference" / "sliding_window.py").exists(), "")
    chk("model_module", (ROOT / "models" / "iml_pretrained.py").exists(), "")
    chk("metrics_module", (ROOT / "metrics_and_loss.py").exists(), "")
    chk("probe_dir_parent", PROBE_DIR.parent.exists(), str(PROBE_DIR.parent))
    chk("report_dir_parent", repl_json.parent.exists(), str(repl_json.parent))
    if repl_json.exists() or repl_md.exists():
        print("  [WARN] 报告文件已存在，真实运行会覆盖为新结果（仅限本任务新文件）")

    print("[2] 权重文件格式（只检查文件存在/大小；soft-load 实证结论见 audit 文档）")
    print("  best.pt 顶层字段（audit 已 CPU soft-load 验证）："
          "model/ema/best_score/best_epoch/crop_size/patch_train")
    print("  ema 为普通 state_dict，952 个张量、key 顺序与 ck['model'] 完全一致，可 strict load。")

    print("[3] D4 8-view 逆变换自检（numpy，仅随机数组，不读图）")
    st = self_test_d4(verbose=True)
    chk("d4_self_test", st["ok"], "3 项检查")

    print("[4] 消融与前向组件计划")
    comps = component_specs(args.base_weight)
    ablations = build_variants(args.base_weight)
    print("  唯一前向组件 (%d):" % len(comps))
    for c in comps:
        print("    - %s" % component_name(*c))
    for ab in ablations:
        print("  %s: %s" % (ab["group"], ab["title"]))
        for v in ab["variants"]:
            print("    - %-10s %-28s recipe=%s" % (v["id"], v["label"], v["recipe"]))

    print("[5] 耗时估算（历史 4-view OOF 实测标定）")
    t33 = sum(count_tiles(dims[i][0], dims[i][1], tile, 0.33) for i in ids)
    t50 = sum(count_tiles(dims[i][0], dims[i][1], tile, 0.50) for i in ids)
    fold_tiles = {"ov33": t33, "ov50": t50}
    print("  fold%d: n=%d, tiles(ov33)=%d, tiles(ov50)=%d, ratio=%.3f" % (
        fold, len(ids), t33, t50, t50 / max(1, t33)))
    fold0_n, fold0_t33, fold0_t50 = fold_tile_totals(0, dims, tile, split)
    est_low = estimate_from_calibration(comps, fold_tiles, fold0_t33, CALIB_4V_SECONDS["fold0"])
    est_high = estimate_from_calibration(comps, fold_tiles, fold0_t33, CALIB_4V_SECONDS["fold1"])
    total_low = sum(est_low.values())
    total_high = sum(est_high.values())
    print("  组件预估耗时（乐观=fold0 标定 / 悲观=fold1 标定）:")
    for c in comps:
        nm = component_name(*c)
        print("    - %-18s %7.0f s (%.2f h) ~ %7.0f s (%.2f h)" % (
            nm, est_low[nm], est_low[nm] / 3600.0, est_high[nm], est_high[nm] / 3600.0))
    print("  fold%d 探针总耗时: %.2f h ~ %.2f h" % (fold, total_low / 3600.0, total_high / 3600.0))

    five = {"per_fold_seconds": {}, "per_fold_hours": {}}
    five_low = 0.0
    five_high = 0.0
    for k in range(5):
        nk, tk33, tk50 = fold_tile_totals(k, dims, tile, split)
        tk = {"ov33": tk33, "ov50": tk50}
        lo = estimate_from_calibration(comps, tk, fold0_t33, CALIB_4V_SECONDS["fold0"])
        hi = estimate_from_calibration(comps, tk, fold0_t33, CALIB_4V_SECONDS["fold1"])
        five_low += sum(lo.values())
        five_high += sum(hi.values())
        five["per_fold_seconds"][str(k)] = float(sum(lo.values()))
        five["per_fold_hours"][str(k)] = round(sum(lo.values()) / 3600.0, 2)
    five["total_seconds_low"] = float(five_low)
    five["total_seconds_high"] = float(five_high)
    five["total_hours_low"] = round(five_low / 3600.0, 2)
    five["total_hours_high"] = round(five_high / 3600.0, 2)
    print("  5 折扩展（每折重复同样 %d 个组件）: %.2f h ~ %.2f h" % (
        len(comps), five_low / 3600.0, five_high / 3600.0))
    print("  说明: 乐观基线按 fold0 实测；fold1 当次 OOF 落盘跨度明显更长"
          "（可能受并行任务干扰），作为上界。")

    plan = {
        "mode": "dry_run",
        "generated_at": now_str(),
        "script": str(SCRIPT_PATH),
        "python": sys.version.split()[0],
        "root": str(ROOT),
        "fold": fold,
        "base_weight": args.base_weight,
        "tile": tile,
        "tta_batch": args.tta_batch,
        "n_images": len(ids),
        "fusion": {"trufor_weight": W_FUSE, "global_weight": W_GLOBAL,
                   "threshold": T_FUSE, "hist_bins": NBINS,
                   "hist_resolution": 1.0 / BIN_SCALE},
        "validation": checks,
        "d4_self_test": st,
        "components": [component_name(*c) for c in comps],
        "component_specs": [list(c) for c in comps],
        "ablations": ablations,
        "tile_totals": {"fold": fold, "ov33": t33, "ov50": t50,
                        "fold0_ov33": fold0_t33, "fold0_ov50": fold0_t50},
        "timing_estimate": {
            "calibration_basis": CALIB_BASIS,
            "calibration_seconds": CALIB_4V_SECONDS,
            "component_seconds_low": est_low,
            "component_seconds_high": est_high,
            "fold_total_seconds_low": float(total_low),
            "fold_total_seconds_high": float(total_high),
            "fold_total_hours_low": round(total_low / 3600.0, 2),
            "fold_total_hours_high": round(total_high / 3600.0, 2),
            "five_fold": five,
        },
        "commands": {
            "py_compile": "python -m py_compile scripts/stage4_probe_ema_tta_f0.py",
            "list_ablations": "python scripts/stage4_probe_ema_tta_f0.py --list-ablations",
            "dry_run": "python scripts/stage4_probe_ema_tta_f0.py --dry-run",
            "real_run_tomorrow": ("python scripts/stage4_probe_ema_tta_f0.py --fold 0 "
                                  "--device cuda --base-weight ema"),
        },
        "notes": [
            "dry-run 不加载 torch.cuda、不读图片、不推理。",
            "今天（fold2 后台训练期间）只执行 py_compile 与 dry-run。",
            "真实运行前必须确认训练结束；脚本会设 BELOW_NORMAL 优先级与单线程 BLAS。",
            "概率图默认不落盘；如 --save-prob 打开，只写 _stage4_probe/cache/。",
        ],
    }
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = PROBE_DIR / "dry_run_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2,
                                    default=_json_default), encoding="utf-8")
    print("[plan] 计划已写入", plan_path)
    ok_all = all(c["ok"] for c in checks) and st["ok"]
    print("=" * 78)
    print("DRY RUN 结果:", "PASS" if ok_all else "FAIL")
    print("=" * 78)
    return plan if ok_all else None


def list_ablations(args):
    comps = component_specs(args.base_weight)
    ablations = build_variants(args.base_weight)
    print("=" * 78)
    print("Stage4 消融清单（fold=%d, base_weight=%s）" % (args.fold, args.base_weight))
    print("=" * 78)
    for ab in ablations:
        print("")
        print("%s  %s" % (ab["group"], ab["title"]))
        print("  baseline: %s" % ab["baseline"])
        for v in ab["variants"]:
            print("  - %-10s %-30s recipe=%s" % (v["id"], v["label"], v["recipe"]))
    print("")
    print("唯一前向组件（每张图只算一次，变体在内存中组合）:")
    for c in comps:
        print("  - %-18s weight=%-5s views=%d overlap=%.2f" % (
            component_name(*c), c[0], c[1], c[2]))
    print("")
    print("指标: fused = %.2f*TruFor + %.2f*Global1024 @ thr=%.2f；"
          "official_score = mean(0.7*IoU + 0.3*Recall)，%d-bin float64 流式直方图。"
          % (W_FUSE, W_GLOBAL, T_FUSE, NBINS))
    print("=" * 78)


# ---------------------------------------------------------------------------
# 真实运行
# ---------------------------------------------------------------------------
def _import_real_deps():
    import torch
    import cv2
    import dataset as D
    from metrics_and_loss import rle_decode
    from models.iml_pretrained import TruForIML
    torch.set_num_threads(1)
    return torch, cv2, D, rle_decode, TruForIML


def _new_acc(n_variants):
    nb = len(BUCKET_LABELS)
    return {
        "stats": np.zeros((len(TAGS), n_variants, nb, N_METRICS), dtype=np.float64),
        "counts": np.zeros((len(TAGS), n_variants, nb), dtype=np.int64),
        "fg": np.zeros((len(TAGS), n_variants, nb), dtype=np.float64),
    }


def _acc_add(acc, tag, vi, b, fg, met):
    score, dice, iou, rec, pred = met
    ti = TAGS.index(tag)
    acc["stats"][ti, vi, b, 0] += score
    acc["stats"][ti, vi, b, 1] += dice
    acc["stats"][ti, vi, b, 2] += iou
    acc["stats"][ti, vi, b, 3] += rec
    acc["stats"][ti, vi, b, 4] += pred
    acc["counts"][ti, vi, b] += 1
    acc["fg"][ti, vi, b] += fg


def _save_checkpoint(paths, acc, processed_ids, comp_times, comp_tiles, elapsed_total, cfg_hash):
    paths["probe_dir"].mkdir(parents=True, exist_ok=True)
    np.savez(paths["checkpoint"],
             processed_ids=np.asarray(processed_ids, dtype="U8"),
             stats=acc["stats"], counts=acc["counts"], fg=acc["fg"])
    state = {
        "config_hash": cfg_hash,
        "processed": len(processed_ids),
        "elapsed_total_seconds": float(elapsed_total),
        "component_seconds": {k: float(sum(v)) for k, v in comp_times.items()},
        "component_images": {k: len(v) for k, v in comp_times.items()},
        "component_tiles": {k: int(v) for k, v in comp_tiles.items()},
        "component_per_image_seconds": {k: [float(x) for x in v] for k, v in comp_times.items()},
        "updated_at": now_str(),
    }
    paths["run_state"].write_text(json.dumps(state, ensure_ascii=False, indent=2),
                                  encoding="utf-8")


def _load_checkpoint(paths, cfg_hash):
    if not (paths["checkpoint"].exists() and paths["run_state"].exists()):
        return None
    state = json.loads(paths["run_state"].read_text(encoding="utf-8"))
    if state.get("config_hash") != cfg_hash:
        raise SystemExit(
            "[ABORT] 已有 checkpoint 配置与本次不一致（%s vs %s）。"
            "请换 --fold，或加 --fresh 从头开始；历史目录不会被改动。"
            % (state.get("config_hash"), cfg_hash))
    z = np.load(paths["checkpoint"], allow_pickle=False)
    acc = {"stats": z["stats"], "counts": z["counts"], "fg": z["fg"]}
    ids = [str(x) for x in z["processed_ids"]]
    return acc, ids, state


def run_real(args):
    device = configure_runtime(args.device, dry=False)
    torch, cv2, D, rle_decode, TruForIML = _import_real_deps()
    print("=" * 78)
    print("Stage4 EMA/TTA 探针 —— REAL RUN")
    print("时间:", now_str(), "| device:", device, "| fold:", args.fold)
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("[WARN] 当前为 CPU 推理，速度会非常慢；真实运行请确认训练结束后用 --device cuda")
    print("=" * 78)

    dims = load_meta_dims()
    split = load_split_ids()
    fold = args.fold
    ids = split.loc[split.fold == fold, "ID"].tolist()
    if args.limit:
        ids = ids[:args.limit]
    meta = D.meta_lookup(D.load_train_meta())
    paths_ = D.dataset_paths()

    ckpt_path = TRUFOR_DIR / ("fold%d" % fold) / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    print("[ckpt] CPU 读取:", ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model" not in ck or "ema" not in ck:
        raise KeyError("best.pt 缺少 model/ema 字段: %s" % list(ck.keys()))
    tile = int(args.tile or ck.get("crop_size", TILE_DEFAULT) or TILE_DEFAULT)
    ck_crop = int(ck.get("crop_size", -1))
    print("[ckpt] best_epoch=%s best_score=%s crop_size=%s -> tile=%d" % (
        ck.get("best_epoch"), ck.get("best_score"), ck_crop, tile))
    if ck_crop > 0 and tile != ck_crop:
        print("[WARN] tile=%d 与 ckpt crop_size=%d 不一致（显式 --tile 优先）" % (tile, ck_crop))

    comps = component_specs(args.base_weight)
    comp_map = {component_name(*c): c for c in comps}
    ablations = build_variants(args.base_weight)
    variant_ids = all_variant_ids(ablations)
    variant_recipes = {}
    for ab in ablations:
        for v in ab["variants"]:
            variant_recipes[v["id"]] = v["recipe"]
    needed = []
    for vid in variant_ids:
        for c in recipe_components(variant_recipes[vid]):
            if c not in needed:
                needed.append(c)
    weights_needed = sorted({c.split("_")[0] for c in needed})
    assert set(needed) <= set(comp_map), (needed, list(comp_map))
    print("[plan] 组件:", needed)
    print("[plan] 变体:", variant_ids)
    print("[plan] 权重实例:", weights_needed)

    models = {}
    for w in weights_needed:
        print("[model] 构建 %s 权重实例 ..." % w)
        m = TruForIML(device=device)
        m.load_state_dict(ck[w], strict=True)
        m.eval()
        models[w] = m
    del ck
    import gc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    cfg = {
        "fold": fold, "ids": [ids[0], ids[-1]], "n": len(ids), "limit": args.limit,
        "base_weight": args.base_weight, "tile": tile, "tta_batch": args.tta_batch,
        "components": needed, "variants": variant_ids,
        "W_FUSE": W_FUSE, "T_FUSE": T_FUSE, "NBINS": NBINS,
        "save_prob": args.save_prob, "exact_check_images": args.exact_check_images,
    }
    cfg_hash = hashlib.md5(json.dumps(cfg, sort_keys=True,
                                      ensure_ascii=False).encode()).hexdigest()
    ppaths = probe_paths(fold)
    ppaths["probe_dir"].mkdir(parents=True, exist_ok=True)

    acc, done_ids, old_state = None, [], {}
    if not args.fresh:
        loaded = _load_checkpoint(ppaths, cfg_hash)
        if loaded is not None:
            acc, done_ids, old_state = loaded
            print("[resume] 已恢复 %d/%d 张" % (len(done_ids), len(ids)))
    if acc is None:
        acc = _new_acc(len(variant_ids))
        done_ids = []
        old_state = {}
    done_set = set(done_ids)
    todo = [rid for rid in ids if rid not in done_set]
    comp_times = {c: list(old_state.get("component_per_image_seconds", {}).get(c, []))
                  for c in needed}
    comp_tiles = {c: int(old_state.get("component_tiles", {}).get(c, 0)) for c in needed}
    elapsed_total = float(old_state.get("elapsed_total_seconds", 0.0))

    st = self_test_d4(verbose=True)
    if not st["ok"]:
        raise SystemExit("[ABORT] D4 自检失败，停止推理")

    exact_stats = {"checked": 0, "max_abs_score_diff": 0.0, "max_abs_iou_diff": 0.0}
    if args.save_prob in ("trufor", "all"):
        for c in needed:
            (ppaths["cache"] / "components" / c).mkdir(parents=True, exist_ok=True)
    if args.save_prob in ("fused", "all"):
        for vid in variant_ids:
            (ppaths["cache"] / "fused" / vid).mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    n = len(todo)
    print("[run] 待处理 %d 张（总计 %d，已完成 %d）" % (n, len(ids), len(done_ids)))
    for i, rid in enumerate(todo, 1):
        t_img0 = time.perf_counter()
        h, w, ann = meta[rid]
        img_path = paths_["train_images"] / (rid + ".webp")
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = rle_decode(ann, (h, w)).astype(bool)
        gpath = GLOBAL_DIR / ("fold%d" % fold) / "oof" / (rid + ".npy")
        g = np.load(gpath).astype(np.float64)
        if g.shape != (h, w):
            raise ValueError("Global1024 OOF shape %s != gt %s for %s" % (g.shape, (h, w), rid))
        maps = {}
        for c in needed:
            weight, views, ov = comp_map[c]
            t0 = time.perf_counter()
            maps[c] = tta_d4(models[weight].predict_native, rgb, tile, ov, views,
                             batch_size=args.tta_batch)
            dt = time.perf_counter() - t0
            comp_times[c].append(dt)
            comp_tiles[c] += count_tiles(h, w, tile, ov)
            if args.save_prob in ("trufor", "all"):
                np.save(ppaths["cache"] / "components" / c / (rid + ".npy"),
                        maps[c].astype(np.float16))
        fg_i = int(gt.sum())
        frac = float(gt.mean())
        bi = bucket_index(frac)
        exact_done = exact_stats["checked"] < args.exact_check_images
        for vi, vid in enumerate(variant_ids):
            recipe = variant_recipes[vid]
            if recipe[0] == "single":
                p_t = maps[recipe[1]]
            else:
                p_t = (maps[recipe[1]] + maps[recipe[2]]) * np.float32(0.5)
            p_t64 = p_t.astype(np.float64)
            p_f = W_FUSE * p_t64 + W_GLOBAL * g
            if args.save_prob in ("fused", "all"):
                np.save(ppaths["cache"] / "fused" / vid / (rid + ".npy"),
                        p_f.astype(np.float16))
            F, B = row_hist(p_f, gt)
            F2, B2 = row_hist(p_t64, gt)
            met_f = metric_from_hist(F, B, fg_i)
            met_t = metric_from_hist(F2, B2, fg_i)
            _acc_add(acc, "fused", vi, BUCKET_ALL_IDX, fg_i, met_f)
            _acc_add(acc, "trufor", vi, BUCKET_ALL_IDX, fg_i, met_t)
            _acc_add(acc, "fused", vi, bi, fg_i, met_f)
            _acc_add(acc, "trufor", vi, bi, fg_i, met_t)
            if exact_done and vi == 0:
                em = exact_metric(p_f > T_FUSE, gt)
                exact_stats["checked"] += 1
                exact_stats["max_abs_score_diff"] = max(
                    exact_stats["max_abs_score_diff"], abs(em[0] - met_f[0]))
                exact_stats["max_abs_iou_diff"] = max(
                    exact_stats["max_abs_iou_diff"], abs(em[2] - met_f[2]))
        done_ids.append(rid)
        elapsed_total += time.time() - t_img0
        if i % 10 == 0 or i == n:
            per_img = (time.time() - t_start) / max(1, i)
            eta = per_img * (n - i)
            print("[%4d/%4d] rid=%s elapsed=%.0fs eta=%.0fs (%.2fh)" % (
                i, n, rid, time.time() - t_start, eta, eta / 3600.0), flush=True)
        if i % args.checkpoint_every == 0:
            _save_checkpoint(ppaths, acc, done_ids, comp_times, comp_tiles,
                             elapsed_total, cfg_hash)
            print("[ckpt] saved at %d" % len(done_ids), flush=True)

    _save_checkpoint(ppaths, acc, done_ids, comp_times, comp_tiles, elapsed_total, cfg_hash)
    runtime_seconds = time.time() - t_start
    print("[done] %d 张，运行 %.1fs" % (len(todo), runtime_seconds))

    report = build_report(args, fold, ids, dims, tile, comps, ablations, variant_ids,
                          acc, comp_times, comp_tiles, elapsed_total, runtime_seconds,
                          st, exact_stats, device, ckpt_path, cfg_hash)
    write_reports(report, fold)
    return report


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def _acc_result(acc, tag, vi):
    ti = TAGS.index(tag)
    out = {}
    for bi, b in enumerate(BUCKET_LABELS):
        n = int(acc["counts"][ti, vi, bi])
        if n == 0:
            continue
        s = acc["stats"][ti, vi, bi]
        out[b] = {
            "n": n,
            "official_score": float(s[0] / n),
            "dice": float(s[1] / n),
            "iou": float(s[2] / n),
            "recall": float(s[3] / n),
            "pred_pixels_mean": float(s[4] / n),
            "gt_pixels_mean": float(acc["fg"][ti, vi, bi] / n),
        }
    return out


def _timing_report(comps, comp_map, comp_times, comp_tiles, dims, tile, split,
                   elapsed_total, runtime_seconds):
    per_comp = {}
    t_per_tile_view = {}
    for c in list(comp_map.keys()):
        weight, views, ov = comp_map[c]
        times = comp_times.get(c, [])
        total = float(sum(times))
        tiles = int(comp_tiles.get(c, 0))
        ttv = (total / max(1.0, tiles * views)) if tiles > 0 else None
        t_per_tile_view[c] = ttv
        per_comp[c] = {
            "n_images": len(times),
            "total_seconds": total,
            "seconds_per_image": (total / len(times)) if times else None,
            "tiles_processed": tiles,
            "seconds_per_tile_view": ttv,
        }
    fold_tiles = {}
    five = {"per_fold_seconds": {}, "per_fold_hours": {}}
    total_5 = 0.0
    for k in range(5):
        nk, t33, t50 = fold_tile_totals(k, dims, tile, split)
        fold_tiles[str(k)] = {"n": nk, "tiles_ov33": t33, "tiles_ov50": t50}
        sec = 0.0
        for c in list(comp_map.keys()):
            weight, views, ov = comp_map[c]
            ttv = t_per_tile_view.get(c)
            if not ttv:
                continue
            tiles = t50 if ov >= 0.4 else t33
            sec += tiles * views * ttv
        five["per_fold_seconds"][str(k)] = float(sec)
        five["per_fold_hours"][str(k)] = round(sec / 3600.0, 2)
        total_5 += sec
    five["total_seconds"] = float(total_5)
    five["total_hours"] = round(total_5 / 3600.0, 2)
    return {
        "runtime_seconds_this_run": float(runtime_seconds),
        "elapsed_total_seconds_including_previous": float(elapsed_total),
        "components": per_comp,
        "fold_tiles": fold_tiles,
        "five_fold_probe": five,
        "basis": ("按本次实测的每个组件 seconds/tile/view 线性外推；"
                  "fold 间按各自 tile 数缩放（同一 tile 吞吐假设）。"),
    }


def build_report(args, fold, ids, dims, tile, comps, ablations, variant_ids,
                 acc, comp_times, comp_tiles, elapsed_total, runtime_seconds,
                 d4_st, exact_stats, device, ckpt_path, cfg_hash):
    comp_map = {component_name(*c): c for c in comps}
    split = load_split_ids()
    results = {vid: {"fused": _acc_result(acc, "fused", vi),
                     "trufor": _acc_result(acc, "trufor", vi)}
               for vi, vid in enumerate(variant_ids)}
    ablations_out = []
    for ab in ablations:
        base_vid = ab["baseline"]
        base_score = results[base_vid]["fused"]["all"]["official_score"]
        rows = []
        for v in ab["variants"]:
            vid = v["id"]
            fr = results[vid]["fused"]
            tr = results[vid]["trufor"]
            bucket_delta = {}
            for b in ("lt1", "1to5", "5to20", "gt20"):
                if b in fr and b in results[base_vid]["fused"]:
                    bucket_delta[b] = float(fr[b]["official_score"]
                                            - results[base_vid]["fused"][b]["official_score"])
            rows.append({
                "variant": vid,
                "label": v["label"],
                "recipe": list(v["recipe"]),
                "fused_official_score": float(fr["all"]["official_score"]),
                "delta_vs_baseline": float(fr["all"]["official_score"] - base_score),
                "fused_dice": float(fr["all"]["dice"]),
                "fused_iou": float(fr["all"]["iou"]),
                "fused_recall": float(fr["all"]["recall"]),
                "trufor_only_score": float(tr["all"]["official_score"]),
                "bucket_lt1_score": float(fr.get("lt1", {}).get("official_score", float("nan"))),
                "bucket_1to5_score": float(fr.get("1to5", {}).get("official_score", float("nan"))),
                "bucket_delta": bucket_delta,
                "buckets": fr,
            })
        ablations_out.append({
            "group": ab["group"], "title": ab["title"],
            "baseline": base_vid, "baseline_score": float(base_score),
            "variants": rows,
        })
    timing = _timing_report(comps, comp_map, comp_times, comp_tiles, dims, tile,
                            split, elapsed_total, runtime_seconds)
    report = {
        "stage": 4,
        "probe": "ema_tta_overlap",
        "generated_at": now_str(),
        "script": str(SCRIPT_PATH),
        "fold": fold,
        "n_images": len(ids),
        "limit": args.limit,
        "config": {
            "base_weight": args.base_weight,
            "device": device,
            "tile": tile,
            "tta_batch": args.tta_batch,
            "components": comps,
            "variants": variant_ids,
            "fusion": {"trufor_weight": W_FUSE, "global_weight": W_GLOBAL,
                       "threshold": T_FUSE},
            "hist": {"bins": NBINS, "resolution": 1.0 / BIN_SCALE, "dtype": "float64",
                     "note": "np.bincount 流式；未使用 cv2.calcHist"},
            "global1024_oof": str(GLOBAL_DIR / ("fold%d" % fold) / "oof"),
            "trufor_ckpt": str(ckpt_path),
            "config_hash": cfg_hash,
        },
        "checks": {
            "d4_self_test": d4_st,
            "hist_vs_exact": exact_stats,
        },
        "ablations": ablations_out,
        "timing": timing,
        "cache": {
            "probe_dir": str(probe_paths(fold)["probe_dir"]),
            "checkpoint": str(probe_paths(fold)["checkpoint"]),
            "save_prob": args.save_prob,
        },
        "notes": [
            "主指标为融合概率（0.40*TruFor + 0.60*Global1024）在 thr=0.41 的 official_score。",
            "直方图量化 0.001，阈值 0.41 对应 bin410（边界误差 <=0.001）；"
            "hist_vs_exact 字段给出抽样图片的精确逐像素校验差值。",
            "A 组为权重消融；B/C 组默认 base_weight=%s"
            "（若 A 组显示 raw model 更好，可用 --base-weight model 复跑 B/C）。" % args.base_weight,
            "所有临时文件只写 _stage4_probe/，不覆盖任何历史 CSV/权重/缓存/目录。",
        ],
    }
    return report


def _fmt_score(x):
    try:
        if x != x:
            return "-"
        return "%.5f" % float(x)
    except Exception:
        return "-"


def write_reports(report, fold):
    rj, rm = report_paths(fold)
    rj.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
                  encoding="utf-8")
    lines = []
    lines += ["# Stage 4 EMA / 8-view TTA / overlap 探针（Fold %d）" % fold, ""]
    lines += ["生成时间：%s" % report["generated_at"],
              "脚本：%s" % report["script"],
              "设备：%s；tile=%d；base_weight=%s" % (
                  report["config"]["device"], report["config"]["tile"],
                  report["config"]["base_weight"]),
              "图片数：%d%s" % (report["n_images"],
                             "（--limit）" if report["limit"] else ""), ""]
    lines += ["## 口径", "",
              "- TruFor 概率与 outputs/phase5_v2/global1024_seg/fold%d/oof 的 Global1024 概率融合："
              % fold,
              "  p = 0.40 * p_trufor + 0.60 * p_global，评估阈值 thr = 0.41。",
              "- official_score = mean(0.7*IoU + 0.3*Recall)（逐图计算后取均值）。",
              "- 概率精度 float64，1001-bin 流式直方图（np.bincount），阈值 bin = 410。",
              "- 面积桶：lt1 = GT 面积占比 <1%，1to5 = [1%,5%)，另附 5to20/gt20/all。",
              ""]
    lines += ["## 三组消融结果（融合官方分）", ""]
    for ab in report["ablations"]:
        lines += ["### %s  %s" % (ab["group"], ab["title"]), "",
                  "baseline = %s，score = %s" % (ab["baseline"],
                                                  _fmt_score(ab["baseline_score"])), ""]
        rows = []
        for v in ab["variants"]:
            bd = v["bucket_delta"]
            rows.append([
                v["variant"], v["label"],
                _fmt_score(v["fused_official_score"]),
                "%+.5f" % v["delta_vs_baseline"],
                _fmt_score(v["fused_dice"]), _fmt_score(v["fused_iou"]),
                _fmt_score(v["fused_recall"]),
                _fmt_score(v["bucket_lt1_score"]), _fmt_score(v["bucket_1to5_score"]),
                ("%+.5f" % bd["lt1"]) if "lt1" in bd else "-",
                ("%+.5f" % bd["1to5"]) if "1to5" in bd else "-",
            ])
        lines += md_table(["variant", "说明", "fused score", "Δ vs base", "Dice", "IoU",
                           "Recall", "<1% score", "1-5% score", "Δ<1%", "Δ1-5%"], rows)
        lines += ["",
                  "（A 组 baseline 为 raw model；B/C 组 baseline 为 base_weight 的 "
                  "4-view/ov33 组合。TruFor-only 分数见 JSON。）", ""]
    lines += ["## 逐图耗时与 5 折扩展估算", ""]
    t = report["timing"]
    rows = []
    for c, d in t["components"].items():
        rows.append([c, d["n_images"],
                     "%.0f" % d["total_seconds"],
                     ("%.3f" % d["seconds_per_image"]) if d["seconds_per_image"] else "-",
                     ("%.6f" % d["seconds_per_tile_view"]) if d["seconds_per_tile_view"] else "-"])
    lines += md_table(["组件", "n", "总秒", "秒/图", "秒/(tile·view)"], rows)
    lines += ["", "本次实测总耗时约 %.1f 分钟；扩展到 5 折（每折重复同样的组件）预计：%.2f 小时。"
              % (t["runtime_seconds_this_run"] / 60.0,
                 t["five_fold_probe"]["total_hours"]), "",
              "| fold | 预计小时 |", "|---|---:|"]
    for k, v in t["five_fold_probe"]["per_fold_hours"].items():
        lines.append("| %s | %.2f |" % (k, v))
    lines += ["", "估算方法：%s" % t["basis"], ""]
    lines += ["## 校验", "",
              "- D4 8-view 逆变换自检：%s（8 视角 roundtrip、4-view 旧实现一致性、"
              "恒等预测端到端）。" % ("PASS" if report["checks"]["d4_self_test"]["ok"] else "FAIL"),
              "- 直方图 vs 精确逐像素抽样校验：checked=%d，max|Δscore|=%.6f，max|ΔIoU|=%.6f。"
              % (report["checks"]["hist_vs_exact"]["checked"],
                 report["checks"]["hist_vs_exact"]["max_abs_score_diff"],
                 report["checks"]["hist_vs_exact"]["max_abs_iou_diff"]), ""]
    lines += ["## 缓存与复现", "",
              "- checkpoint：%s" % report["cache"]["checkpoint"],
              "- 概率图缓存：save_prob=%s（默认不落盘，落盘目录 %s）"
              % (report["cache"]["save_prob"], report["cache"]["probe_dir"]),
              "- 重跑命令：python scripts/stage4_probe_ema_tta_f0.py --fold %d --device cuda "
              "--base-weight %s" % (fold, report["config"]["base_weight"]), ""]
    lines += ["## 备注", ""] + ["- %s" % x for x in report["notes"]]
    rm.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[report] JSON:", rj)
    print("[report] MD  :", rm)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(
        description="Stage4 EMA / 8-view D4 TTA / overlap 消融探针（Fold 0，可扩展 5 折）")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base-weight", choices=["ema", "model", "mix"], default="ema",
                    help="B/C 消融使用的基准权重（A 组固定三种全测）")
    ap.add_argument("--tile", type=int, default=0, help="0=使用 ckpt crop_size（640）")
    ap.add_argument("--tta-batch", type=int, default=TTA_BATCH_DEFAULT)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto: 若 CUDA_VISIBLE_DEVICES 显式为 '' 则 CPU；否则 GPU")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（冒烟用，0=全部）")
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--save-prob", choices=["none", "trufor", "fused", "all"], default="none",
                    help="概率图缓存（只写 _stage4_probe/）；默认不落盘")
    ap.add_argument("--exact-check-images", type=int, default=32,
                    help="抽样做精确逐像素指标校验的图片数（0=关闭）")
    ap.add_argument("--fresh", action="store_true", help="忽略已有 checkpoint 从头开始")
    ap.add_argument("--dry-run", action="store_true",
                    help="只校验路径/配置、打印计划、D4 自检；不加载 torch.cuda、不读图、不推理")
    ap.add_argument("--list-ablations", action="store_true", help="打印消融清单后退出")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.list_ablations:
        list_ablations(args)
        return 0
    if args.dry_run:
        plan = dry_run(args)
        return 0 if plan is not None else 1
    run_real(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
