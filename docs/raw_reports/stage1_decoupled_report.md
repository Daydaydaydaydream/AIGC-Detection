# Stage 1 - Global F0-4 validation + model-family decoupled fusion

**Gate: PASSED**

## Per-fold test-cache statistics (500 images, full native res, float64)

| cache | mean | std | frac > 0.5 | pixels |
|---|---:|---:|---:|---:|
| global0 | 0.121610 | 0.320575 | 0.120967 | 1,732,805,304 |
| global1 | 0.119995 | 0.314011 | 0.117048 | 1,732,805,304 |
| global2 | 0.122800 | 0.320931 | 0.122216 | 1,732,805,304 |
| global3 | 0.124423 | 0.322277 | 0.122226 | 1,732,805,304 |
| global4 | 0.129494 | 0.326623 | 0.128173 | 1,732,805,304 |
| trufor0 | 0.138545 | 0.330084 | 0.133207 | 1,732,805,304 |
| trufor1 | 0.138383 | 0.331763 | 0.133947 | 1,732,805,304 |

## Global1024 5x5 pixel-level Pearson correlation (index-aligned, 4000 px/img)

| | F0 | F1 | F2 | F3 | F4 |
|---|---:|---:|---:|---:|---:|
| F0 | 1.0000 | 0.9741 | 0.9818 | 0.9772 | 0.9692 |
| F1 | 0.9741 | 1.0000 | 0.9774 | 0.9748 | 0.9600 |
| F2 | 0.9818 | 0.9774 | 1.0000 | 0.9762 | 0.9567 |
| F3 | 0.9772 | 0.9748 | 0.9762 | 1.0000 | 0.9744 |
| F4 | 0.9692 | 0.9600 | 0.9567 | 0.9744 | 1.0000 |

Gate rule: mean deviation of F2-4 vs F0 / mean(F0,F1) <= 20%, pairwise corr >= 0.85.

## Decoupled fusion

prob = 0.40 * mean(TruFor_F0,F1) + 0.60 * mean(Global_F0..F4), thr = 0.41

| check | value |
|---|---|
| file | sub_v2_decoupled_g5_t2_w040_thr041.csv |
| bytes | 5725910 |
| MB | 5.726 |
| lines | 501 |
| rows | 500 |
| empty_images | 1 |
| mean_mask_area | 0.12527215751228055 |
| mean_dice_vs_calibrated | 0.9960636019089623 |
| mean_iou_vs_calibrated | 0.9925165252856876 |
| id_order_ok | True |

Runtime 169.8 s