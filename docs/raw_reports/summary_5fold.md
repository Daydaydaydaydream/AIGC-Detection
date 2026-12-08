# Phase 5 v2 5-fold summary

## Completed folds
Fold0-4 Global1024 OOF: 0.95744 / 0.95317 / 0.95272 / 0.95385 / 0.95849.
TruFor v2 available: Fold0/1 only (0.90585 / 0.92293).

## 5-fold submissions
- sub_v2_5fold_global1024.csv: 5.906 MB, 501 lines, 500 rows, empty=1, mean_area=0.12477, RLE OK.
- sub_v2_5fold_fusion.csv: 5.772 MB, 501 lines, 500 rows, empty=1, mean_area=0.12471, RLE OK.
- Fusion rule: folds0/1 use w_trufor=0.40 with Global; folds2-4 use Global1024 only; threshold 0.41 (subset search score 0.95762).
- Global-only threshold 0.38 (subset score 0.95331).

## 2-fold calibrated
- sub_v2_folds0to1_fusion_calibrated.csv: OOF 0.96324 (w_trufor=0.40, thr=0.41), 5.764MB, 501 lines, empty=1.
