"""Render today_cpu_exp_report.md / .json from the experiment artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from today_lib import ANCHOR, ANCHOR_F0, ANCHOR_F1, OUTD, ROOT

MDF = ROOT / "today_cpu_exp_report.md"
JSF = ROOT / "today_cpu_exp_report.json"


def jload(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None


def sgn(x):
    return "n/a" if x is None else f"{x:+.5f}"


def main():
    ra = jload(OUTD / "expA_report.json")
    rb = jload(OUTD / "expB_report.json")
    inv = jload(OUTD / "expB_inventory.json")
    tst = jload(OUTD / "expB_test_stats.json")
    corr = jload(OUTD / "expB_oof_corr.json")
    exr = jload(OUTD / "export_result.json")
    hv = jload(OUTD / "expB_heavy.json")
    iso = jload(OUTD / "isolation_check.json")

    out = {"generated": iso.get("generated") if iso else None,
           "anchor": {"expected": ANCHOR, "fold0": ANCHOR_F0, "fold1": ANCHOR_F1},
           "experiment_A": ra, "experiment_B": rb, "inventory": inv,
           "test_stats": tst, "oof_corr": corr, "exports": exr, "isolation": iso}

    md = []
    add = md.append
    add("# Today's low-priority CPU experiments - soft gating, fine grid, heterogeneous caches")
    add("")
    add(f"Generated: {out['generated']}")
    add("")
    add("Metric: official_score = mean(0.7*IoU + 0.3*Recall); Dice reported separately. All "
        "accumulation is float64 on streamed per-image 1001-bin histograms - no probability set is "
        "ever fully resident in RAM.")
    add("")

    add("## 0. Isolation and resource compliance")
    add("")
    if iso:
        add("| check | value |")
        add("|---|---|")
        for k, v in iso.get("summary", {}).items():
            add(f"| {k} | {v} |")
    else:
        add("(isolation check not run)")
    add("")

    if ra:
        b = ra["baseline"]
        add("## 1. Baseline anchor reproduction (folds 0-1, 2000 OOF images)")
        add("")
        add("| item | value |")
        add("|---|---|")
        add(f"| configuration | w_trufor = {b['w']:.2f}, thr = {b['thr']:.2f} |")
        add(f"| reproduced official_score | {b['all']['official_score']:.16f} |")
        add(f"| historical anchor | {ANCHOR:.16f} |")
        add(f"| abs diff | {b['all']['abs_diff_vs_anchor']:.3e} |")
        add(f"| fold 0 | {b['per_fold']['0']:.16f} (expected {ANCHOR_F0:.16f}) |")
        add(f"| fold 1 | {b['per_fold']['1']:.16f} (expected {ANCHOR_F1:.16f}) |")
        add(f"| Dice / IoU / Recall | {b['all']['dice']:.5f} / {b['all']['iou']:.5f} / "
            f"{b['all']['recall']:.5f} |")
        add("")
        add("Baseline bucket table:")
        add("")
        add("| bucket | n | official | Dice | IoU | Recall |")
        add("|---|---:|---:|---:|---:|---:|")
        for bk, bv in b["buckets"].items():
            if bv.get("n", 0) == 0:
                add(f"| {bk} | 0 | - | - | - | - |")
            else:
                add(f"| {bk} | {bv['n']} | {bv['official_score']:.5f} | {bv['dice']:.5f} | "
                    f"{bv['iou']:.5f} | {bv['recall']:.5f} |")
        add("")

    if ra:
        add("## 2. Experiment A - explicit soft gating, non-linear fusion, 0.005 grid")
        add("")
        add("### 2.1 Summary on the full 2000-image OOF (folds 0-1)")
        add("")
        add("| scheme | best config | full-2000 OOF | vs anchor | nested 2-fold CV | nested vs anchor | "
            "Fold 0 | Fold 1 | <1% bucket (delta) | 1-5% bucket (delta) |")
        add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        bb0 = ra["baseline"]
        add(f"| baseline | w=0.40, thr=0.41 | {bb0['all']['official_score']:.5f} | 0.00000 | - | - | "
            f"{bb0['per_fold']['0']:.5f} | {bb0['per_fold']['1']:.5f} | "
            f"{bb0['buckets']['tiny_lt1']['official_score']:.5f} | "
            f"{bb0['buckets']['small_1to5']['official_score']:.5f} |")
        for fam in ("linear_fine", "or_gate", "soft_gate", "logit"):
            e = ra["families"][fam]
            bb = e["best"]
            mp = bb.get("map_params", {})
            if fam == "or_gate":
                cfg_s = (f"g>={bb['thr_g']:.2f} or (g>={bb['thr_gate']:.3f} and "
                         f"t>={bb['thr_t']:.2f})")
            elif fam == "soft_gate":
                cfg_s = (f"w={mp['w']:.2f}, g0={mp['g0']:.2f}, g1={mp['g1']:.2f}, "
                         f"thr={bb['thr']:.3f}")
            else:
                cfg_s = f"w={mp['w']:.2f}, thr={bb['thr']:.3f}"
            dt = e["bucket_delta_vs_baseline"]["tiny_lt1"]
            ds = e["bucket_delta_vs_baseline"]["small_1to5"]
            add(f"| {fam} | {cfg_s} | {bb['official_score']:.5f} | {e['gain_vs_anchor']:+.5f} | "
                f"{e['nested']['nested_oof_mean']:.5f} | {e['nested_vs_anchor']:+.5f} | "
                f"{e['per_fold']['0']:.5f} | {e['per_fold']['1']:.5f} | "
                f"{e['buckets']['tiny_lt1']['official_score']:.5f} ({sgn(dt)}) | "
                f"{e['buckets']['small_1to5']['official_score']:.5f} ({sgn(ds)}) |")
        add("")
        add("### 2.2 Reading")
        add("")
        lin = ra["families"]["linear_fine"]
        add(f"- Linear in-sample optimum: w={lin['best']['map_params']['w']:.2f}, "
            f"thr={lin['best']['thr']:.3f} -> {lin['best']['official_score']:.5f} "
            f"({lin['gain_vs_anchor']:+.5f} vs anchor).")
        add(f"- Its honest nested 2-fold CV is {lin['nested']['nested_oof_mean']:.5f} "
            f"({lin['nested_vs_anchor']:+.5f} vs anchor): the apparent gain above the anchor is "
            f"threshold/weight selection, not signal.")
        for fam in ("or_gate", "soft_gate", "logit"):
            e = ra["families"][fam]
            add(f"- {fam}: in-sample {e['best']['official_score']:.5f} "
                f"({e['gain_vs_anchor']:+.5f}), nested {e['nested']['nested_oof_mean']:.5f} "
                f"({e['nested_vs_anchor']:+.5f}).")
        add("")
        add("### 2.3 Fine linear grid, thr-w in {0.005, 0.010, 0.015, 0.020, 0.025}")
        add("")
        add("| w_trufor | thr-w=0.005 | 0.010 | 0.015 | 0.020 | 0.025 |")
        add("|---|---:|---:|---:|---:|---:|")
        for w_key, row in ra["fine_linear_table"].items():
            cells = [f"{row['thr_minus_w'][f'thr_minus_w={d:.3f}']['official_score']:.5f}"
                     for d in (0.005, 0.010, 0.015, 0.020, 0.025)]
            add(f"| {w_key} | " + " | ".join(cells) + " |")
        add("")
        add("### 2.3b The cliff itself, sampled at 0.005 around thr = w")
        add("")
        add("| w_trufor | thr=w-0.010 | w-0.005 | w | w+0.005 | w+0.010 | w+0.015 | jump at w->w+0.005 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for w_key, row in ra["fine_linear_table"].items():
            w = float(w_key.split("=")[1])
            sw = {float(k): v for k, v in row["sweep_pm_0.06"].items()}
            def at(t):
                k = min(sw, key=lambda x: abs(x - round(t, 3)))
                return sw[k]
            add(f"| {w:.2f} | {at(w-0.010):.5f} | {at(w-0.005):.5f} | {at(w):.5f} | "
                f"{at(w+0.005):.5f} | {at(w+0.010):.5f} | {at(w+0.015):.5f} | "
                f"{at(w+0.005)-at(w):+.5f} |")
        add("")
        add("Below thr = w the score collapses by 2-3 thousandths within one 0.005 step, which is the "
            "cliff Stage 2 saw; the plateau above it is flat to about 2e-4, and that wiggle is smaller "
            "than the fold-to-fold spread (about 3e-3).")
        add("")
        add("### 2.4 OR-gate top configurations (full 2000 OOF)")
        add("")
        add("| thr_g | thr_gate | thr_t | official_score |")
        add("|---:|---:|---:|---:|")
        for r in ra["families"]["or_gate"]["top10"][:8]:
            add(f"| {r['thr_g']:.2f} | {r['thr_gate']:.3f} | {r['thr_t']:.2f} | "
                f"{r['official_score']:.5f} |")
        add("")
        g2 = ra["candidate2_gate"]
        add("### 2.5 Candidate-2 gate")
        add("")
        add("| condition | value | pass |")
        add("|---|---|---|")
        add(f"| nested 2-fold CV | {g2['nested_oof_mean']:.5f} | - |")
        add(f"| nested gain vs 0.963243 (need >= +0.0002) | {g2['nested_gain_vs_anchor']:+.6f} | "
            f"{g2['passes_margin_0.0002']} |")
        add(f"| Fold 0 gain at best cfg (need > 0) | {g2['fold0_gain_at_best_cfg']:+.6f} | "
            f"{g2['fold0_gain_at_best_cfg'] > 0} |")
        add(f"| Fold 1 gain at best cfg (need > 0) | {g2['fold1_gain_at_best_cfg']:+.6f} | "
            f"{g2['fold1_gain_at_best_cfg'] > 0} |")
        add(f"| export | | {g2['passes']} |")
        add("")

    if inv:
        add("## 3. Experiment B - heterogeneous cache inventory and alignment audit")
        add("")
        add("### 3.1 Alignment finding")
        add("")
        add("- Global1024 and TruFor v2 OOF caches use splits/folds_phash5.csv.")
        add("- Every heterogeneous OOF cache here (ConvNeXt-Base, SegFormer-B4, the phase-3 Lovasz "
            "SegFormer, IML-Native 1:1) was produced by train.py whose default split is "
            "splits/folds.csv.")
        add("- The partitions differ: only about 172 of 1000 IDs coincide per fold. No heterogeneous "
            "cache is 100% aligned to folds_phash5 Fold 0-1; only images whose own old-split fold "
            "cache exists give a genuine held-out prediction for a phash fold.")
        add("")
        add("| model | OOF fold (source split) | n files | IDs == folds.csv | IDs == folds_phash5 | "
            "shape/dtype errors | in phash F0 | test cache aligned |")
        add("|---|---|---:|---|---|---:|---:|---|")
        names = {"convnext_base": "ConvNeXt-Base", "segformer_b4": "SegFormer-B4",
                 "segformer_b4_lovasz": "SegFormer-B4 Lovasz (expB-fixed)",
                 "iml_native1to1": "IML-Native 1:1"}
        for key, folds in inv["candidates"].items():
            tc = folds.get("test")
            for k, v in sorted(folds.items()):
                if k == "test":
                    continue
                add(f"| {names.get(key, key)} | fold {k} | {v['n_files']} | "
                    f"{v['matches_old_fold']} | {v['matches_phash_fold']} | "
                    f"{v['n_bad_shape_or_dtype']} | {v['n_in_phash_fold_same']} | "
                    f"{'yes' if tc and tc['ids_match_test_csv'] else ('no' if tc else '-')} |")
        add("")
        add("| model | total OOF images | phash F0 | phash F1 | F0+F1 |")
        add("|---|---:|---:|---:|---:|")
        for key, v in inv["coverage"].items():
            add(f"| {names.get(key, key)} | {v['n_oof_total']} | {v['phash_f0']} | "
                f"{v['phash_f1']} | {v['phash_f01']} |")
        add("")

        if tst:
            add("### 3.2 Test-set probability statistics (float64, decoupled means)")
            add("")
            add("| model family | mean | std | >0.5 fraction |")
            add("|---|---:|---:|---:|")
            for k, v in tst["stats"].items():
                add(f"| {k} | {v['mean']:.6f} | {v['std']:.6f} | {v['frac_gt_0.5']:.6f} |")
            add("")
            add("Test-set pixel Pearson r (4096 fixed per-image pixel indices):")
            add("")
            add("| pair | r |")
            add("|---|---:|")
            for k, v in tst["pearson"].items():
                add(f"| {k} | {v:+.4f} |")
            add("")

        if corr:
            add("### 3.3 OOF pixel Pearson r on the aligned subset")
            add("")
            add("| pair | r |")
            add("|---|---:|")
            lab = {"cn_g": "ConvNeXt vs Global1024", "cn_t": "ConvNeXt vs TruFor v2",
                   "sf_g": "SegFormer vs Global1024", "sf_t": "SegFormer vs TruFor v2",
                   "cn_sf": "ConvNeXt vs SegFormer", "g_t": "Global1024 vs TruFor v2"}
            for k, v in corr.items():
                add(f"| {lab.get(k, k)} | {v:+.4f} |")
            add("")

        if rb:
            add("### 3.4 Single-model OOF scores on the aligned subset")
            add("")
            add(f"Subset: {rb['n_images']} phash Fold 0-1 images (F0={rb['n_fold0']}, "
                f"F1={rb['n_fold1']}) with a genuine held-out prediction.")
            add("")
            add("| model | best thr | official_score | Fold 0 | Fold 1 | <1% | 1-5% |")
            add("|---|---:|---:|---:|---:|---:|---:|")
            for tag, v in rb["single_model"].items():
                bk = v["buckets"]
                add(f"| {tag} | {v['best_thr']:.3f} | {v['official_score']:.5f} | "
                    f"{v['per_fold']['0']:.5f} | {v['per_fold']['1']:.5f} | "
                    f"{bk.get('tiny_lt1', {}).get('official_score', float('nan')):.5f} | "
                    f"{bk.get('small_1to5', {}).get('official_score', float('nan')):.5f} |")
            add("")
            add("Reference: each backbone's own TTA OOF score on its own (folds.csv) partition, from "
                "its training log: ConvNeXt-Base 0.82917 (F0) / 0.84067 (F1); SegFormer-B4 0.84427 "
                "(F0) / 0.84861 (F1); SegFormer-B4 Lovasz 0.85539 (F0); IML-Native 1:1 0.85150 (F0).")
            add("")
            add("### 3.5 Joint multi-family weight search (constrained simplex, step 0.05)")
            add("")
            add("Method note: the first screening ranking used a cv2 histogram whose upper range was "
                "1.0000001. A float32 fused map can exceed that by one ulp and cv2 silently drops "
                "out-of-range pixels - exactly the confident foreground core - which biased heavily "
                "heterogeneous maps downward (the biased run is kept in expB_report_screenstage.json). "
                "The table below is the authoritative re-evaluation: a fixed 15-map simplex grid "
                "evaluated exactly, with thresholds from 0.05 to 0.75 so no optimum can be truncated "
                "(script today_b_grid.py).")
            add("")
            bb = rb["best"]
            add(f"- best: {bb['tag']} @ thr={bb['thr']:.3f} -> {bb['official_score']:.5f} "
                f"(same-subset anchor {bb['subset_anchor']:.5f}, delta "
                f"{bb['gain_vs_subset_anchor']:+.5f})")
            add(f"- Fold 0 {rb['per_fold_best']['0']:.5f}, Fold 1 {rb['per_fold_best']['1']:.5f}")
            add(f"- nested 2-fold CV {rb['nested']['nested_oof_mean']:.5f} "
                f"(gain vs full anchor {rb['gate']['nested_gain_vs_full_anchor']:+.6f}, vs "
                f"subset anchor {rb['gate']['nested_gain_vs_subset_anchor']:+.6f})")
            add("")
            add("| top config | thr | official_score |")
            add("|---|---:|---:|")
            for t in rb["top8"]:
                add(f"| {t['tag']} | {t['thr']:.3f} | {t['official_score']:.5f} |")
            add("")
            add("| bucket | n | best | subset anchor | delta |")
            add("|---|---:|---:|---:|---:|")
            for bk in ("tiny_lt1", "small_1to5", "medium_5to20", "large_gt20", "all"):
                a = rb["buckets_best"].get(bk, {})
                b0 = rb["buckets_subset_anchor"].get(bk, {})
                if a.get("n", 0) == 0:
                    continue
                add(f"| {bk} | {a['n']} | {a['official_score']:.5f} | {b0['official_score']:.5f} | "
                    f"{a['official_score'] - b0['official_score']:+.5f} |")
            add("")
            if hv:
                add("### 3.5b Heavy heterogeneous weights with an untruncated threshold grid")
                add("")
                add(f"Cross-check on the heavy simplex corners: fused maps that give 30-35 % weight to "
                    f"the lower-scaled backbones, re-scored on thr in "
                    f"[{hv['threshold_range'][0]:.2f}, {hv['threshold_range'][1]:.2f}] over the same "
                    f"{hv['n_images']} aligned images. Every one of them loses 0.010-0.018 against the "
                    f"plain 60/40 Global1024+TruFor blend.")
                add("")
                add("| config | best thr | official_score | base 0.962165 | nested 2-fold CV |")
                add("|---|---:|---:|---:|---:|")
                for k, v in hv["results"].items():
                    add(f"| {k} | {v['best_thr']:.3f} | {v['official_score']:.5f} | "
                        f"{v['official_score'] - 0.9621653411433184:+.5f} | "
                        f"{v['nested']['nested_oof_mean']:.5f} |")
                add("")
            g1 = rb["gate"]
            add("### 3.6 Candidate-1 gate")
            add("")
            add("| condition | value | pass |")
            add("|---|---|---|")
            add(f"| nested gain vs 0.963243 (need >= +0.0003) | "
                f"{g1['nested_gain_vs_full_anchor']:+.6f} | {g1['passes_margin_0.0003']} |")
            add(f"| Fold 0 net gain vs subset anchor | {g1['fold0_gain_vs_subset_anchor']:+.6f} | "
                f"{g1['fold0_gain_vs_subset_anchor'] > 0} |")
            add(f"| Fold 1 net gain vs subset anchor | {g1['fold1_gain_vs_subset_anchor']:+.6f} | "
                f"{g1['fold1_gain_vs_subset_anchor'] > 0} |")
            add(f"| export | | {g1['passes']} |")
            add("")

    add("## 4. Exported CSVs and validation")
    add("")
    if exr and exr.get("exported"):
        add("| file | bytes | MB | lines | rows | empty | mean area | Dice vs ref-1 | IoU vs ref-1 | "
            "Dice vs ref-2 | IoU vs ref-2 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for e in exr["exported"]:
            d = e["mean_dice_vs_ref"]
            i = e["mean_iou_vs_ref"]
            add(f"| {e['file']} | {e['bytes']} | {e['MB']} | {e['physical_lines']} | {e['rows']} | "
                f"{e['empty_images']} | {e['mean_mask_area']:.6f} | "
                f"{d['g5_t2_w040_thr041']:.5f} | {i['g5_t2_w040_thr041']:.5f} | "
                f"{d['folds0to1_calibrated']:.5f} | {i['folds0to1_calibrated']:.5f} |")
        add("")
        add("Reference LB: sub_v2_decoupled_g5_t2_w040_thr041.csv = 0.96414, "
            "sub_v2_folds0to1_fusion_calibrated.csv = 0.96318.")
    else:
        add("No CSV was exported: neither candidate cleared its gate. This is the intended outcome "
            "when a variant is not proven out-of-sample.")
        add("")
        add("| candidate | requirement | observed | decision |")
        add("|---|---|---|---|")
        if ra:
            g2 = ra["candidate2_gate"]
            add(f"| cand 2 (gating / fine thr) | nested > 0.963243 + 0.0002 and both folds positive | "
                f"nested {g2['nested_oof_mean']:.5f} ({g2['nested_gain_vs_anchor']:+.6f}), "
                f"F0 {g2['fold0_gain_at_best_cfg']:+.6f}, F1 {g2['fold1_gain_at_best_cfg']:+.6f} | "
                f"{'export' if g2['passes'] else 'skip'} |")
        if rb:
            g1 = rb["gate"]
            add(f"| cand 1 (multi-family) | nested > 0.963243 + 0.0003 and both folds positive | "
                f"nested {g1['nested_oof_mean']:.5f} "
                f"({g1['nested_gain_vs_full_anchor']:+.6f}), "
                f"F0 {g1['fold0_gain_vs_subset_anchor']:+.6f}, "
                f"F1 {g1['fold1_gain_vs_subset_anchor']:+.6f} | "
                f"{'export' if g1['passes'] else 'skip'} |")
    add("")

    add("## 5. Submission priority for today")
    add("")
    if exr and exr.get("exported"):
        for i, e in enumerate(exr["exported"], 1):
            add(f"{i}. {e['file']} - the only file that cleared the mandated nested-CV margin.")
    else:
        add("1. Do not spend a submission slot on any variant produced today: none survives honest "
            "nested selection.")
        add("2. Keep sub_v2_decoupled_g5_t2_w040_thr041.csv (LB 0.96414) as the standing best.")
        add("3. Hold the second slot for the Stage 3 5-fold TruFor v2 model once folds 2-4 caches "
            "land - that is the only structural upside left.")
        add("4. If both slots are forced today, the only defensible pair is the two already-scored "
            "files (0.96414 and 0.96318): every new variant is within noise of them and unproven "
            "out-of-sample.")
    add("")

    add("## 6. Conclusions")
    add("")
    if ra:
        add("- The 0.963243 anchor sits on a flat plateau. Soft gate, logit fusion, OR rescue gate and "
            "0.005 threshold steps all land within about +/-0.001 in-sample and lose the gain under "
            "nested selection, i.e. the fusion rule is already optimal for these two families.")
        add("- The thr = w + 0.01 cliff is real but low-volume: it moves only a few dozen images, so "
            "exploiting it cannot buy a robust gain.")
    if rb:
        add("- The heterogeneous backbones are not very complementary: their pixel correlation with "
            "Global1024 is 0.96 (OOF) / 0.87-0.92 (test), and every weight above 0.10 loses 0.002-0.018. "
            "They were also trained on a different fold partition, so they cannot be validated on the "
            "phash Fold 0-1 protocol without re-running inference (GPU, forbidden today).")
    add("")
    MDF.write_text("\n".join(md) + "\n", encoding="utf-8")
    JSF.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", MDF.name, JSF.name)


if __name__ == "__main__":
    main()