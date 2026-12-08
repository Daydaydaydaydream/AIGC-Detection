"""Stage 3 傍晚自动接续守护 (detached watcher).

等待当前 Fold 2 入口进程 (PID 32536) 退出且 stage3_fold2_report.json 落盘, 然后:
  A. Fold 2 健康门控 (报告存在 / TruFor 单模 OOF >= 0.88 / 融合增益 vs Global >= +0.003 /
     测试集缓存 500/500 / 与 Fold0/1 相关性 >= 0.85); 不通过 -> 写 evening_handoff_summary.md 并停止.
  B. 门控通过 -> 生成 3 折解耦融合提交 sub_v2_decoupled_g5_t3_w040_thr041.csv + 完整校验;
     写 evening_handoff_summary.md.
  C. 确认显存释放 -> 串行自动跑 Fold 3, 结束后 15s 再跑 Fold 4 (每折同样门控).
  D. Fold3/Fold4 都通过 -> 5 折全量 5000 张 OOF 网格搜索 + 导出 sub_v2_5fold_full_fusion.csv + 汇总报告.

用法:
  python scripts/stage3_autocontinue_watcher.py --dry-run     # 只做逻辑/路径校验
  python scripts/stage3_autocontinue_watcher.py --run         # 正式守护

约束: 不覆盖历史 CSV/权重/缓存; 不生成 ZIP; 不杀占用中的训练进程.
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
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(r"D:/projects/AIGC_Detection_Project")
OUTD = ROOT / "outputs" / "phase5_v2"
PY = sys.executable
LOG = OUTD / "stage3_autocontinue.log"
STATE = OUTD / "stage3_autocontinue_state.json"
HANDOFF = ROOT / "evening_handoff_summary.md"
G5_T2 = ROOT / "outputs" / "sub_v2_decoupled_g5_t2_w040_thr041.csv"
G5_T3 = ROOT / "outputs" / "sub_v2_decoupled_g5_t3_w040_thr041.csv"

FOLD2_PID = 32536
FOLD2_GATE = {"trufor_min": 0.88, "fusion_gain_vs_global_min": 0.003,
              "test_cache_expected": 500, "corr_min": 0.85}
FOLD_PIPELINE = "scripts/stage3_fold_pipeline.py"
FOLD_PIPELINE_PAT = "stage3_fold_pipeline.py"   # cmdline 子串(Windows 路径用反斜杠)
FINAL_FUSION = "scripts/stage3_final_fusion.py"
TRAIN_TAG = "train_iml_native.py"
POLL_S = 60
CORR_KEYS_CHECK_ALL = True


def set_below_normal() -> None:
    try:
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def log(*a) -> None:
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def save_state(**kw) -> None:
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        STATE.write_text(json.dumps(kw, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def psutil_mod():
    try:
        import psutil  # noqa: F401
        return psutil
    except Exception:
        return None


def proc_alive(pid: int, pattern: str | None = None) -> bool:
    ps = psutil_mod()
    if ps is None:
        return False
    try:
        p = ps.Process(pid)
        if not p.is_running():
            return False
    except Exception:
        return False
    if pattern is None:
        return True
    try:
        cmd = " ".join(p.cmdline())
    except Exception:
        cmd = ""
    if not cmd:
        # 无法读取命令行(权限限制): 若同名 python 进程存在则保守视为存活
        try:
            name = (p.name() or "").lower()
        except Exception:
            name = ""
        return "python" in name
    return pattern in cmd


def any_train_running() -> tuple[bool, list]:
    ps = psutil_mod()
    if ps is None:
        return False, []
    found = []
    for p in ps.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
        except Exception:
            continue
        if ("stage3_fold_pipeline.py" in cmd or TRAIN_TAG in cmd) and "autocontinue" not in cmd:
            found.append({"pid": p.info["pid"], "cmd": cmd[:200]})
    return bool(found), found


def gpu_mem_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            return None
        vals = [float(x.strip()) for x in out.stdout.splitlines() if x.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def table_count(d: Path, pattern: str = "*.npy") -> int:
    try:
        return len(list(d.glob(pattern)))
    except Exception:
        return 0


# --------------------------------------------------------------------------
# 健康门控
# --------------------------------------------------------------------------
def gate_from_report(rep: dict, expect_fold: int, report_path: str = "", verbose: bool = True) -> dict:
    res = {"report": report_path, "fold": expect_fold, "pass": False, "reasons": [], "details": {}}
    if "error" in rep:
        res["reasons"].append(f"报告带错误: {rep['error']}")
        return res
    tf = rep.get("oof_single_trufor") or {}
    tscore = tf.get("official_score")
    gain = rep.get("fusion_gain_vs_global")
    corrs = rep.get("test_prob_corr_vs_folds01") or {}
    test_dir = ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{expect_fold}"
    n_test = table_count(test_dir)
    n_oof = table_count(OUTD / f"trufor_v2_1to1/fold{expect_fold}/oof")
    fus = rep.get("oof_fusion_w040_thr041") or {}
    res["details"] = {"trufor_single_oof": tscore, "fusion_gain_vs_global": gain,
                      "test_cache_files": n_test, "oof_files": n_oof,
                      "corr": corrs, "best_epoch": rep.get("best_epoch"),
                      "val_subset": rep.get("val_subset_score"),
                      "fusion_score": fus.get("official_score"),
                      "fusion_gain_vs_trufor": rep.get("fusion_gain_vs_trufor"),
                      "buckets": fus.get("buckets"),
                      "bucket_gain_vs_trufor": rep.get("bucket_gain_vs_trufor"),
                      "bucket_gain_vs_global": rep.get("bucket_gain_vs_global")}
    if tscore is None or float(tscore) < FOLD2_GATE["trufor_min"]:
        res["reasons"].append(f"TruFor 单模 OOF {tscore} < {FOLD2_GATE['trufor_min']}")
    if gain is None or float(gain) < FOLD2_GATE["fusion_gain_vs_global_min"]:
        res["reasons"].append(f"融合增益 vs Global {gain} < +{FOLD2_GATE['fusion_gain_vs_global_min']}")
    if n_test != FOLD2_GATE["test_cache_expected"]:
        res["reasons"].append(f"测试集概率图 {n_test}/500 不完整")
    if n_oof != 1000:
        res["reasons"].append(f"OOF 概率图 {n_oof}/1000 不完整")
    if not corrs:
        res["reasons"].append("缺少与 Fold0/1 的相关性")
    else:
        bad = {k: v for k, v in corrs.items() if float(v) < FOLD2_GATE["corr_min"]}
        if bad:
            res["reasons"].append(f"与 Fold0/1 相关性 < {FOLD2_GATE['corr_min']}: {bad}")
    res["pass"] = not res["reasons"]
    if verbose:
        log("GATE fold", expect_fold, "PASS" if res["pass"] else "FAIL",
            json.dumps(res["details"], ensure_ascii=False))
        for r in res["reasons"]:
            log("  reason:", r)
    return res


def check_fold_report(path: Path, expect_fold: int, verbose: bool = True) -> dict:
    if not path.exists():
        return {"report": str(path), "fold": expect_fold, "pass": False,
                "reasons": ["报告文件不存在"], "details": {}}
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"report": str(path), "fold": expect_fold, "pass": False,
                "reasons": [f"报告 JSON 解析失败: {e!r}"], "details": {}}
    return gate_from_report(rep, expect_fold, str(path), verbose)


# --------------------------------------------------------------------------
# 3 折解耦融合导出 + 校验
# --------------------------------------------------------------------------
def rle_encode(mask: np.ndarray) -> str:
    flat = np.asarray(mask, np.uint8).reshape(-1, order="F")
    if not flat.any():
        return ""
    padded = np.concatenate([[0], flat, [0]])
    diff = np.diff(padded)
    starts = np.nonzero(diff == 1)[0] + 1
    ends = np.nonzero(diff == -1)[0] + 1
    return " ".join(str(v) for pair in zip(starts.tolist(), (ends - starts).tolist()) for v in pair)


def rle_decode(rle_str, h: int, w: int) -> np.ndarray:
    out = np.zeros(h * w, np.uint8)
    s = "" if rle_str is None else str(rle_str).strip()
    if s:
        tok = s.split()
        st = np.asarray(tok[0::2], np.int64) - 1
        ln = np.asarray(tok[1::2], np.int64)
        for a, b in zip(st.tolist(), (st + ln).tolist()):
            out[a:b] = 1
    return out.reshape((h, w), order="F")


def build_g5_t3() -> dict:
    import csv
    import pandas as pd
    global G5_T3
    assert not G5_T3.exists(), f"拒绝覆盖已有文件 {G5_T3}"
    test = pd.read_csv(ROOT / "AIGC Detection Dataset 2026/test.csv", dtype={"ID": str})
    test["ID"] = test["ID"].str.zfill(6)
    tids = test.ID.tolist()
    hw = {str(r.ID): (int(r.height), int(r.width)) for r in test.itertuples(index=False)}
    GC = {k: ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}" for k in range(5)}
    TC = {k: ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}" for k in range(3)}
    for d in list(GC.values()) + list(TC.values()):
        assert table_count(d) == 500, f"{d} 不完整"
    log("build g5_t3: 0.40*mean(TruFor F0-F2) + 0.60*mean(Global F0-F4), thr=0.41")
    rows = []
    for i, tid in enumerate(tids, 1):
        tru = np.mean([np.load(TC[k] / f"{tid}.npy").astype(np.float32) for k in range(3)], 0)
        glob = np.mean([np.load(GC[k] / f"{tid}.npy").astype(np.float32) for k in range(5)], 0)
        prob = 0.40 * tru + 0.60 * glob
        rows.append((tid, rle_encode((prob > 0.41).astype(np.uint8))))
        if i % 100 == 0:
            log(f"  g5_t3 csv {i}/500")
    with open(G5_T3, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["ID", "Predicted"])
        wr.writerows(rows)

    ref = pd.read_csv(G5_T2, dtype={"ID": str}, keep_default_na=False)
    refm = {r.ID: r.Predicted for r in ref.itertuples(index=False)}
    df = pd.read_csv(G5_T3, dtype={"ID": str}, keep_default_na=False)
    empty, areas, dices, ious = 0, [], [], []
    for r in df.itertuples(index=False):
        h, w = hw[str(r.ID)]
        m = rle_decode(r.Predicted, h, w)
        mr = rle_decode(refm[str(r.ID)], h, w)
        ms, rs = int(m.sum()), int(mr.sum())
        it = int((m & mr).sum())
        empty += int(ms == 0)
        areas.append(float(m.mean()))
        dices.append(1.0 if ms + rs == 0 else 2.0 * it / (ms + rs))
        ious.append(1.0 if ms + rs - it == 0 else it / (ms + rs - it))
    raw = G5_T3.read_bytes()
    val = {"file": G5_T3.name, "MB": round(len(raw) / 1e6, 3),
           "lines": raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1),
           "rows": len(df), "empty_images": int(empty),
           "mean_mask_area": float(np.mean(areas)),
           "mean_dice_vs_g5_t2": float(np.mean(dices)),
           "mean_iou_vs_g5_t2": float(np.mean(ious)),
           "id_order_ok": df.ID.tolist() == tids,
           "reference": G5_T2.name, "reference_lb": 0.96414,
           "weights": {"trufor_folds": [0, 1, 2], "global_folds": [0, 1, 2, 3, 4],
                       "w_trufor": 0.40, "threshold": 0.41}}
    assert val["lines"] == 501 and val["rows"] == 500 and val["id_order_ok"], val
    log("G5_T3 VALIDATION", json.dumps(val, ensure_ascii=False))
    return val


def write_handoff(foldreports: dict, g5_val: dict | None, final: dict | None = None,
                  failure: str | None = None) -> None:
    lines = ["# 傍晚自动接续交接单 (Stage 3 TruFor v2 5 折)", "",
             f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    if failure:
        lines += ["## 结论: 已停止 (健康门控未通过, 未强行续跑)", "",
                  f"- 原因: **{failure}**", ""]
    else:
        lines += ["## 结论: Fold 2 健康门控通过, 已自动接续", ""]
    lines += ["## Fold 2 指标", "",
              "| 项 | 值 |", "|---|---:|"]
    r2 = foldreports.get(2) or {}
    d = r2.get("details") or {}
    lines += [f"| best_epoch | {d.get('best_epoch')} |",
              f"| val_subset | {d.get('val_subset')} |",
              f"| TruFor 单模 OOF | {d.get('trufor_single_oof')} |",
              f"| 融合 (0.40/0.41) OOF | {d.get('fusion_score')} |",
              f"| 增益 vs Global 单折 | {d.get('fusion_gain_vs_global')} |",
              f"| 测试集概率图 | {d.get('test_cache_files')}/500 |",
              f"| 与 Fold0/1 相关性 | {json.dumps(d.get('corr'), ensure_ascii=False)} |", ""]
    if d.get("buckets"):
        lines += ["### Fold 2 分桶与增幅 (极小/小目标重点看 tiny_lt1 与 small_1to5)", "",
                  "| bucket | n | official_score | Δvs TruFor | Δvs Global |",
                  "|---|---:|---:|---:|---:|"]
        bt = d["buckets"] or {}
        g_t = d.get("bucket_gain_vs_trufor") or {}
        g_g = d.get("bucket_gain_vs_global") or {}
        for b in ["tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"]:
            if b not in bt or not bt[b].get("n"):
                continue
            lines.append(f"| {b} | {bt[b].get('n')} | {bt[b].get('official_score'):.5f} | "
                         f"{g_t.get(b, 0.0):+.5f} | {g_g.get(b, 0.0):+.5f} |")
        lines.append("")
    if g5_val:
        lines += ["## 3 折解耦融合提交 (今晚可直接提交)", "",
                  f"- 文件: [outputs/{g5_val['file']}](outputs/{g5_val['file']})",
                  "- 融合规则: 0.40 * mean(TruFor F0-F2) + 0.60 * mean(Global F0-F4), thr=0.41", "",
                  "| 校验项 | 值 |", "|---|---|"]
        for k, v in g5_val.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
    lines += ["## 自动接续状态", "",
              "| 折 | 报告 | 门控 | TruFor OOF | 融合增益 vs Global |",
              "|---|---|---|---:|---:|"]
    for k in (2, 3, 4):
        r = foldreports.get(k)
        if not r:
            lines.append(f"| {k} | 未运行 | - | - | - |")
            continue
        d = r.get("details") or {}
        lines.append(f"| {k} | {'存在' if not r.get('reasons') or r.get('pass') else '异常'} | "
                     f"{'PASS' if r.get('pass') else 'FAIL'} | {d.get('trufor_single_oof')} | "
                     f"{d.get('fusion_gain_vs_global')} |")
    lines.append("")
    if final:
        lines += ["## 5 折全量结果", "",
                  "| 项 | 值 |", "|---|---|"]
        for k, v in final.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
    lines += ["## 日志", "", f"- 守护日志: [outputs/phase5_v2/stage3_autocontinue.log](outputs/phase5_v2/stage3_autocontinue.log)", ""]
    HANDOFF.write_text("\n".join(lines), encoding="utf-8")
    log("handoff written", HANDOFF)


# --------------------------------------------------------------------------
# 运行编排
# --------------------------------------------------------------------------
def run_child(cmd: list, logfile: Path) -> int:
    log("RUN:", " ".join(str(c) for c in cmd), "->", logfile.name)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "a", encoding="utf-8", errors="replace") as f:
        f.write("\n=== " + time.strftime("%Y-%m-%d %H:%M:%S") + " CMD: " +
                " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        rc = subprocess.call([str(c) for c in cmd], cwd=str(ROOT),
                             stdout=f, stderr=subprocess.STDOUT)
    log("child rc =", rc)
    return rc


def wait_gpu_free(timeout_s: int = 1800) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        mem = gpu_mem_used_mib()
        busy, procs = any_train_running()
        if (mem is not None and mem < 2000) and not busy:
            log(f"GPU free: used={mem} MiB, no training process")
            return True
        log(f"wait GPU: used={mem} MiB, training_procs={len(procs)}")
        time.sleep(30)
    log("WARN: GPU free wait timed out")
    return False


def wait_for_fold2_exit(timeout_s: int = 12 * 3600) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        alive = proc_alive(FOLD2_PID, FOLD_PIPELINE_PAT)
        report = OUTD / "stage3_fold2_report.json"
        if not alive and report.exists():
            log("fold2 entry process exited and report present")
            return True
        if not alive and not report.exists():
            log("fold2 entry process exited but report missing; waiting 2 more probes")
            for _ in range(2):
                time.sleep(30)
                if report.exists():
                    return True
            log("fold2 report never appeared")
            return False
        log(f"fold2 still running (pid {FOLD2_PID}), next poll in {POLL_S}s")
        time.sleep(POLL_S)
    log("fold2 wait timed out")
    return False


def run_fold(k: int) -> dict:
    run_child([PY, FOLD_PIPELINE, "--fold", str(k)],
              OUTD / f"stage3_fold{k}_autocontinue.log")
    return check_fold_report(OUTD / f"stage3_fold{k}_report.json", k)


def run_final() -> dict | None:
    rc = run_child([PY, FINAL_FUSION],
                   OUTD / "stage3_final_fusion_autocontinue.log")
    if rc != 0:
        log("FINAL 5-fold fusion failed rc=", rc)
        return None
    csvp = ROOT / "outputs" / "sub_v2_5fold_full_fusion.csv"
    js = OUTD / "5fold_full_fusion_summary.json"
    mdp = OUTD / "summary_5fold_full.md"
    out = {"csv": str(csvp), "csv_exists": csvp.exists(),
           "json": str(js), "json_exists": js.exists(),
           "md": str(mdp), "md_exists": mdp.exists()}
    if js.exists():
        try:
            rep = json.loads(js.read_text(encoding="utf-8"))
            fin = rep.get("final") or {}
            out.update({"w_trufor": fin.get("w_trufor"),
                        "threshold": fin.get("threshold"),
                        "oof_full5000": fin.get("official_score"),
                        "csv_validation": rep.get("csv"),
                        "threshold_policy": rep.get("threshold_policy")})
        except Exception as e:
            out["parse_error"] = repr(e)
    log("FINAL RESULT", json.dumps(out, ensure_ascii=False))
    return out


def main_run() -> int:
    set_below_normal()
    OUTD.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("=" * 70)
    log("watcher start, pid", os.getpid(), "fold2 target pid", FOLD2_PID)
    save_state(phase="wait_fold2", watcher_pid=os.getpid())
    folds = {}
    try:
        if not wait_for_fold2_exit():
            write_handoff({}, None, failure="等待 Fold 2 结束/报告落盘失败或超时")
            save_state(phase="failed_wait_fold2")
            return 1
        r2 = check_fold_report(OUTD / "stage3_fold2_report.json", 2)
        folds[2] = r2
        if not r2["pass"]:
            write_handoff(folds, None, failure="Fold 2 健康门控未通过: " + "; ".join(r2["reasons"]))
            save_state(phase="failed_gate_fold2")
            return 1
        # 写 handoff 前先尝试导出 g5_t3
        g5 = None
        try:
            g5 = build_g5_t3()
        except Exception as e:
            log("g5_t3 export failed:", repr(e))
            write_handoff(folds, None, failure=f"g5_t3 导出失败: {e!r}(Fold2 门控本身已通过)")
            save_state(phase="failed_g5t3")
            return 1
        write_handoff(folds, g5)
        save_state(phase="fold2_passed", g5_t3=G5_T3.name)
        # 等显存释放后串行跑 fold3 / fold4
        wait_gpu_free()
        for k in (3, 4):
            if k == 4:
                time.sleep(15)
            save_state(phase=f"running_fold{k}", child=k)
            r = run_fold(k)
            folds[k] = r
            if not r["pass"]:
                write_handoff(folds, g5, failure=f"Fold {k} 健康门控未通过: " + "; ".join(r["reasons"]))
                save_state(phase=f"failed_gate_fold{k}")
                return 1
            wait_gpu_free()
        # 5 折全量
        save_state(phase="final_5fold")
        final = run_final()
        if final is None:
            write_handoff(folds, g5, failure="5 折全量网格搜索失败")
            save_state(phase="failed_final")
            return 1
        write_handoff(folds, g5, final=final)
        save_state(phase="done", final=final)
        log("ALL DONE")
        return 0
    except Exception:
        log("WATCHER EXCEPTION\n" + traceback.format_exc())
        save_state(phase="exception")
        return 2


# --------------------------------------------------------------------------
# dry-run
# --------------------------------------------------------------------------
def main_dry() -> int:
    set_below_normal()
    ok = True
    print("=" * 78)
    print("DRY-RUN 逻辑校验 (不等待, 不写任何 CSV / 不启动训练)")
    print("=" * 78)
    checks = []

    def chk(name, cond, detail=""):
        nonlocal ok
        checks.append((name, bool(cond), detail))
        if not cond:
            ok = False

    chk("scripts/stage3_fold_pipeline.py 存在", (ROOT / FOLD_PIPELINE).exists())
    chk("scripts/stage3_final_fusion.py 存在", (ROOT / FINAL_FUSION).exists())
    chk("守护脚本自身可执行", Path(__file__).exists(), str(Path(__file__).name))
    chk("g5_t2 参考 CSV 存在", G5_T2.exists(), str(G5_T2.name))
    chk("g5_t3 目标不存在(不覆盖)", not G5_T3.exists(), str(G5_T3.name))
    chk("5fold 目标不存在(不覆盖)", not (ROOT / "outputs/sub_v2_5fold_full_fusion.csv").exists())
    chk("NVIDIA GPU 可查询", gpu_mem_used_mib() is not None, f"used={gpu_mem_used_mib()} MiB")
    chk("fold2 入口 PID 存活", proc_alive(FOLD2_PID, FOLD_PIPELINE_PAT),
        f"pid={FOLD2_PID}")
    chk("fold2 报告当前不存在(等待中)", not (OUTD / "stage3_fold2_report.json").exists())

    # 门控函数自检: 合成通过/不通过报告, 使用真实 fold0 缓存计数
    good = {"oof_single_trufor": {"official_score": 0.90}, "fusion_gain_vs_global": 0.004,
            "test_prob_corr_vs_folds01": {"trufor0~trufor1": 0.90},
            "best_epoch": 1, "val_subset_score": 0.90,
            "oof_fusion_w040_thr041": {"official_score": 0.95}}
    rg = gate_from_report(good, 0, "synthetic_pass", verbose=True)
    chk("门控函数: 合成达标报告 -> PASS", rg["pass"] is True)
    bad = json.loads(json.dumps(good))
    bad["fusion_gain_vs_global"] = 0.001
    bad["oof_single_trufor"]["official_score"] = 0.85
    rb = gate_from_report(bad, 0, "synthetic_fail", verbose=True)
    chk("门控函数: 合成不达标报告 -> FAIL", rb["pass"] is False,
        "; ".join(rb["reasons"]))
    chk("历史 fold0/1 报告不需要存在(仅 fold2+ 才落报告)", True)

    tc = {f"trufor{k}": table_count(ROOT / f"outputs/test_prob_cache/v2_trufor1to1_f{k}")
          for k in range(3)}
    gc = {f"global{k}": table_count(ROOT / f"outputs/test_prob_cache/v2_global1024_seg_f{k}")
          for k in range(5)}
    print("测试集缓存:", json.dumps({**tc, **gc}))
    chk("trufor f0/f1 测试缓存 500/500", tc["trufor0"] == 500 and tc["trufor1"] == 500)
    chk("global 5 折测试缓存 500/500", all(v == 500 for v in gc.values()))

    for name, c, d in checks:
        print(f"  [{'OK ' if c else 'FAIL'}] {name}" + (f"  ({d})" if d else ""))
    print("-" * 78)
    print("计划动作:")
    print("  1) 每 60s 轮询 PID", FOLD2_PID, "退出且 stage3_fold2_report.json 落盘")
    print("  2) Fold2 门控: TruFor OOF >= 0.88, 融合增益 vs Global >= +0.003,")
    print("     测试缓存 500/500, 与 Fold0/1 相关性 >= 0.85; 失败写 evening_handoff_summary.md 并停止")
    print("  3) 通过则导出 outputs/sub_v2_decoupled_g5_t3_w040_thr041.csv 并校验")
    print("  4) 等显存释放 -> fold3 -> (15s) -> fold4, 每折同门控")
    print("  5) fold3/fold4 都通过 -> scripts/stage3_final_fusion.py -> sub_v2_5fold_full_fusion.csv")
    print("  日志:", LOG)
    print("  状态:", STATE)
    print("=" * 78)
    print("DRY-RUN", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        sys.exit(main_dry())
    sys.exit(main_run())


if __name__ == "__main__":
    main()
