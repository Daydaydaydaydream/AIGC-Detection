# Today's low-priority CPU experiments - soft gating, fine grid, heterogeneous caches

Generated: 2026-12-08 11:24:06

Metric: official_score = mean(0.7*IoU + 0.3*Recall); Dice reported separately. All accumulation is float64 on streamed per-image 1001-bin histograms - no probability set is ever fully resident in RAM.

## 0. Isolation and resource compliance

| check | value |
|---|---|
| CUDA_VISIBLE_DEVICES | empty string for every experiment process (CUDA never initialised) |
| torch / CUDA import | none - experiments use numpy, pandas, cv2 only |
| parallelism | ProcessPoolExecutor(max_workers=4); no other pool spawned |
| BLAS / OMP threads | OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1 |
| process priority | BELOW_NORMAL_PRIORITY_CLASS (0x4000) set in parent and each worker initializer |
| memory discipline | one probability map per worker at a time, 1001-bin histograms, float64 accumulation |
| Stage 3 fold2 checkpoint | last.pt last write 12/08/2026 11:21:23 (550 MB) - still being rewritten |
| Stage 3 fold2 train.log | last write 12/08/2026 11:23:03; last line: [iml] ep4/25 step 775/6250 loss=0.3368 |
| experiment processes still running | 0 processes matching today_*.py (0 = all exited) |
| python processes alive | 6 - all belong to the Stage 3 trainer / its data loaders |
| new zip files created today | 0 (total zip files in workspace: 6, all older) |
| new submissions created today | 0 |
| report files | today_cpu_exp_report.md / .json at the project root |

## 1. Baseline anchor reproduction (folds 0-1, 2000 OOF images)

| item | value |
|---|---|
| configuration | w_trufor = 0.40, thr = 0.41 |
| reproduced official_score | 0.9632430093739186 |
| historical anchor | 0.9632430093739187 |
| abs diff | 1.110e-16 |
| fold 0 | 0.9648998188320573 (expected 0.9648998188320573) |
| fold 1 | 0.9615861999157801 (expected 0.9615861999157802) |
| Dice / IoU / Recall | 0.97521 / 0.95631 / 0.97941 |

Baseline bucket table:

| bucket | n | official | Dice | IoU | Recall |
|---|---:|---:|---:|---:|---:|
| empty | 0 | - | - | - | - |
| tiny_lt1 | 356 | 0.92274 | 0.94361 | 0.90842 | 0.95617 |
| small_1to5 | 720 | 0.96166 | 0.97487 | 0.95430 | 0.97883 |
| medium_5to20 | 568 | 0.97794 | 0.98641 | 0.97368 | 0.98787 |
| large_gt20 | 356 | 0.98350 | 0.98962 | 0.98058 | 0.99032 |
| all | 2000 | 0.96324 | 0.97521 | 0.95631 | 0.97941 |

## 2. Experiment A - explicit soft gating, non-linear fusion, 0.005 grid

### 2.1 Summary on the full 2000-image OOF (folds 0-1)

| scheme | best config | full-2000 OOF | vs anchor | nested 2-fold CV | nested vs anchor | Fold 0 | Fold 1 | <1% bucket (delta) | 1-5% bucket (delta) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | w=0.40, thr=0.41 | 0.96324 | 0.00000 | - | - | 0.96490 | 0.96159 | 0.92274 | 0.96166 |
| linear_fine | w=0.40, thr=0.405 | 0.96354 | +0.00030 | 0.96289 | -0.00035 | 0.96483 | 0.96225 | 0.92344 (+0.00069) | 0.96178 (+0.00012) |
| or_gate | g>=0.44 or (g>=0.005 and t>=0.75) | 0.96136 | -0.00188 | 0.96046 | -0.00278 | 0.96254 | 0.96019 | 0.91711 (-0.00563) | 0.95954 (-0.00212) |
| soft_gate | w=0.50, g0=0.00, g1=0.05, thr=0.390 | 0.96275 | -0.00049 | 0.96263 | -0.00061 | 0.96523 | 0.96027 | 0.92313 (+0.00039) | 0.96117 (-0.00048) |
| logit | w=0.40, thr=0.355 | 0.96236 | -0.00089 | 0.96217 | -0.00107 | 0.96384 | 0.96087 | 0.92162 (-0.00113) | 0.96075 (-0.00091) |

### 2.2 Reading

- Linear in-sample optimum: w=0.40, thr=0.405 -> 0.96354 (+0.00030 vs anchor).
- Its honest nested 2-fold CV is 0.96289 (-0.00035 vs anchor): the apparent gain above the anchor is threshold/weight selection, not signal.
- or_gate: in-sample 0.96136 (-0.00188), nested 0.96046 (-0.00278).
- soft_gate: in-sample 0.96275 (-0.00049), nested 0.96263 (-0.00061).
- logit: in-sample 0.96236 (-0.00089), nested 0.96217 (-0.00107).

### 2.3 Fine linear grid, thr-w in {0.005, 0.010, 0.015, 0.020, 0.025}

| w_trufor | thr-w=0.005 | 0.010 | 0.015 | 0.020 | 0.025 |
|---|---:|---:|---:|---:|---:|
| w=0.36 | 0.96314 | 0.96296 | 0.96276 | 0.96258 | 0.96246 |
| w=0.38 | 0.96348 | 0.96323 | 0.96298 | 0.96274 | 0.96257 |
| w=0.40 | 0.96354 | 0.96324 | 0.96294 | 0.96268 | 0.96249 |
| w=0.42 | 0.96346 | 0.96312 | 0.96279 | 0.96249 | 0.96226 |

### 2.3b The cliff itself, sampled at 0.005 around thr = w

| w_trufor | thr=w-0.010 | w-0.005 | w | w+0.005 | w+0.010 | w+0.015 | jump at w->w+0.005 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.36 | 0.95633 | 0.95702 | 0.95964 | 0.96314 | 0.96296 | 0.96276 | +0.00350 |
| 0.38 | 0.95686 | 0.95749 | 0.96003 | 0.96348 | 0.96323 | 0.96298 | +0.00345 |
| 0.40 | 0.95713 | 0.95770 | 0.96014 | 0.96354 | 0.96324 | 0.96294 | +0.00340 |
| 0.42 | 0.95721 | 0.95773 | 0.96010 | 0.96346 | 0.96312 | 0.96279 | +0.00336 |

Below thr = w the score collapses by 2-3 thousandths within one 0.005 step, which is the cliff Stage 2 saw; the plateau above it is flat to about 2e-4, and that wiggle is smaller than the fold-to-fold spread (about 3e-3).

### 2.4 OR-gate top configurations (full 2000 OOF)

| thr_g | thr_gate | thr_t | official_score |
|---:|---:|---:|---:|
| 0.44 | 0.005 | 0.75 | 0.96136 |
| 0.44 | 0.010 | 0.75 | 0.96121 |
| 0.44 | 0.005 | 0.78 | 0.96115 |
| 0.42 | 0.005 | 0.75 | 0.96113 |
| 0.44 | 0.010 | 0.78 | 0.96099 |
| 0.42 | 0.010 | 0.75 | 0.96097 |
| 0.44 | 0.005 | 0.81 | 0.96095 |
| 0.42 | 0.005 | 0.78 | 0.96094 |

### 2.5 Candidate-2 gate

| condition | value | pass |
|---|---|---|
| nested 2-fold CV | 0.96289 | - |
| nested gain vs 0.963243 (need >= +0.0002) | -0.000352 | False |
| Fold 0 gain at best cfg (need > 0) | -0.000069 | False |
| Fold 1 gain at best cfg (need > 0) | +0.000660 | True |
| export | | False |

## 3. Experiment B - heterogeneous cache inventory and alignment audit

### 3.1 Alignment finding

- Global1024 and TruFor v2 OOF caches use splits/folds_phash5.csv.
- Every heterogeneous OOF cache here (ConvNeXt-Base, SegFormer-B4, the phase-3 Lovasz SegFormer, IML-Native 1:1) was produced by train.py whose default split is splits/folds.csv.
- The partitions differ: only about 172 of 1000 IDs coincide per fold. No heterogeneous cache is 100% aligned to folds_phash5 Fold 0-1; only images whose own old-split fold cache exists give a genuine held-out prediction for a phash fold.

| model | OOF fold (source split) | n files | IDs == folds.csv | IDs == folds_phash5 | shape/dtype errors | in phash F0 | test cache aligned |
|---|---|---:|---|---|---:|---:|---|
| ConvNeXt-Base | fold 0 | 1000 | True | False | 0 | 172 | yes |
| ConvNeXt-Base | fold 1 | 1000 | True | False | 0 | 210 | yes |
| SegFormer-B4 | fold 0 | 1000 | True | False | 0 | 172 | yes |
| SegFormer-B4 | fold 1 | 1000 | True | False | 0 | 210 | yes |
| SegFormer-B4 Lovasz (expB-fixed) | fold 0 | 1000 | True | False | 0 | 172 | - |
| IML-Native 1:1 | fold 0 | 1000 | True | False | 0 | 172 | yes |

| model | total OOF images | phash F0 | phash F1 | F0+F1 |
|---|---:|---:|---:|---:|
| ConvNeXt-Base | 2000 | 390 | 440 | 830 |
| SegFormer-B4 | 2000 | 390 | 440 | 830 |
| SegFormer-B4 Lovasz (expB-fixed) | 1000 | 172 | 230 | 402 |
| IML-Native 1:1 | 1000 | 172 | 230 | 402 |

### 3.2 Test-set probability statistics (float64, decoupled means)

| model family | mean | std | >0.5 fraction |
|---|---:|---:|---:|
| global1024_mean5 | 0.123664 | 0.316503 | 0.122329 |
| trufor_v2_mean2 | 0.138464 | 0.328910 | 0.132708 |
| convnext_base | 0.100155 | 0.278897 | 0.096950 |
| segformer_b4 | 0.105107 | 0.283032 | 0.102807 |
| iml_native1to1 | 0.149118 | 0.318376 | 0.127357 |

Test-set pixel Pearson r (4096 fixed per-image pixel indices):

| pair | r |
|---|---:|
| convnext_base_global1024_mean5 | +0.8718 |
| convnext_base_trufor_v2_mean2 | +0.8539 |
| segformer_b4_global1024_mean5 | +0.9009 |
| segformer_b4_trufor_v2_mean2 | +0.8711 |
| iml_native1to1_global1024_mean5 | +0.9233 |
| segformer_b4_convnext_base | +0.9328 |

### 3.3 OOF pixel Pearson r on the aligned subset

| pair | r |
|---|---:|
| ConvNeXt vs Global1024 | +0.9581 |
| ConvNeXt vs TruFor v2 | +0.9333 |
| SegFormer vs Global1024 | +0.9644 |
| SegFormer vs TruFor v2 | +0.9373 |
| ConvNeXt vs SegFormer | +0.9762 |
| Global1024 vs TruFor v2 | +0.9529 |

### 3.4 Single-model OOF scores on the aligned subset

Subset: 830 phash Fold 0-1 images (F0=390, F1=440) with a genuine held-out prediction.

| model | best thr | official_score | Fold 0 | Fold 1 | <1% | 1-5% |
|---|---:|---:|---:|---:|---:|---:|
| g_only | 0.380 | 0.95391 | 0.95940 | 0.94904 | 0.88506 | 0.96169 |
| t_only | 0.520 | 0.91455 | 0.90587 | 0.92224 | 0.84513 | 0.91687 |
| cn_only | 0.425 | 0.83064 | 0.83789 | 0.82422 | 0.63791 | 0.83370 |
| sf_only | 0.365 | 0.84177 | 0.84420 | 0.83963 | 0.63928 | 0.85478 |

Reference: each backbone's own TTA OOF score on its own (folds.csv) partition, from its training log: ConvNeXt-Base 0.82917 (F0) / 0.84067 (F1); SegFormer-B4 0.84427 (F0) / 0.84861 (F1); SegFormer-B4 Lovasz 0.85539 (F0); IML-Native 1:1 0.85150 (F0).

### 3.5 Joint multi-family weight search (constrained simplex, step 0.05)

Method note: the first screening ranking used a cv2 histogram whose upper range was 1.0000001. A float32 fused map can exceed that by one ulp and cv2 silently drops out-of-range pixels - exactly the confident foreground core - which biased heavily heterogeneous maps downward (the biased run is kept in expB_report_screenstage.json). The table below is the authoritative re-evaluation: a fixed 15-map simplex grid evaluated exactly, with thresholds from 0.05 to 0.75 so no optimum can be truncated (script today_b_grid.py).

- best: base_wt0.40 @ thr=0.405 -> 0.96251 (same-subset anchor 0.96217, delta +0.00035)
- Fold 0 0.96600, Fold 1 0.95943
- nested 2-fold CV 0.96143 (gain vs full anchor -0.001817, vs subset anchor -0.000740)

| top config | thr | official_score |
|---|---:|---:|
| base_wt0.40 | 0.405 | 0.96251 |
| base_wt0.40 | 0.410 | 0.96217 |
| base_wt0.35 | 0.355 | 0.96207 |
| base_wt0.35 | 0.360 | 0.96193 |
| base_wt0.40 | 0.415 | 0.96176 |
| base_wt0.45 | 0.455 | 0.96175 |
| base_wt0.35 | 0.365 | 0.96165 |
| base_wt0.35 | 0.370 | 0.96143 |

| bucket | n | best | subset anchor | delta |
|---|---:|---:|---:|---:|
| tiny_lt1 | 152 | 0.91191 | 0.91041 | +0.00150 |
| small_1to5 | 298 | 0.96662 | 0.96661 | +0.00001 |
| medium_5to20 | 233 | 0.97676 | 0.97673 | +0.00004 |
| large_gt20 | 147 | 0.98394 | 0.98360 | +0.00034 |
| all | 830 | 0.96251 | 0.96217 | +0.00035 |

### 3.5b Heavy heterogeneous weights with an untruncated threshold grid

Cross-check on the heavy simplex corners: fused maps that give 30-35 % weight to the lower-scaled backbones, re-scored on thr in [0.05, 0.75] over the same 830 aligned images. Every one of them loses 0.010-0.018 against the plain 60/40 Global1024+TruFor blend.

| config | best thr | official_score | base 0.962165 | nested 2-fold CV |
|---|---:|---:|---:|---:|
| base+cn0.15+sf0.20 | 0.435 | 0.94825 | -0.01391 | 0.94848 |
| base+cn0.25+sf0.10 | 0.440 | 0.94859 | -0.01358 | 0.94837 |
| base+cn0.20+sf0.20 | 0.450 | 0.94404 | -0.01813 | 0.94315 |
| base+cn0.30 | 0.410 | 0.95155 | -0.01061 | 0.95158 |
| base+sf0.30 | 0.400 | 0.95084 | -0.01133 | 0.95102 |
| base_wt0.40 | 0.405 | 0.96251 | +0.00035 | 0.96143 |

### 3.6 Candidate-1 gate

| condition | value | pass |
|---|---|---|
| nested gain vs 0.963243 (need >= +0.0003) | -0.001817 | False |
| Fold 0 net gain vs subset anchor | -0.000334 | False |
| Fold 1 net gain vs subset anchor | +0.000955 | True |
| export | | False |

## 4. Exported CSVs and validation

No CSV was exported: neither candidate cleared its gate. This is the intended outcome when a variant is not proven out-of-sample.

| candidate | requirement | observed | decision |
|---|---|---|---|
| cand 2 (gating / fine thr) | nested > 0.963243 + 0.0002 and both folds positive | nested 0.96289 (-0.000352), F0 -0.000069, F1 +0.000660 | skip |
| cand 1 (multi-family) | nested > 0.963243 + 0.0003 and both folds positive | nested 0.96143 (-0.001817), F0 -0.000334, F1 +0.000955 | skip |

## 5. Submission priority for today

1. Do not spend a submission slot on any variant produced today: none survives honest nested selection.
2. Keep sub_v2_decoupled_g5_t2_w040_thr041.csv (LB 0.96414) as the standing best.
3. Hold the second slot for the Stage 3 5-fold TruFor v2 model once folds 2-4 caches land - that is the only structural upside left.
4. If both slots are forced today, the only defensible pair is the two already-scored files (0.96414 and 0.96318): every new variant is within noise of them and unproven out-of-sample.

## 6. Conclusions

- The 0.963243 anchor sits on a flat plateau. Soft gate, logit fusion, OR rescue gate and 0.005 threshold steps all land within about +/-0.001 in-sample and lose the gain under nested selection, i.e. the fusion rule is already optimal for these two families.
- The thr = w + 0.01 cliff is real but low-volume: it moves only a few dozen images, so exploiting it cannot buy a robust gain.
- The heterogeneous backbones are not very complementary: their pixel correlation with Global1024 is 0.96 (OOF) / 0.87-0.92 (test), and every weight above 0.10 loses 0.002-0.018. They were also trained on a different fold partition, so they cannot be validated on the phash Fold 0-1 protocol without re-running inference (GPU, forbidden today).

