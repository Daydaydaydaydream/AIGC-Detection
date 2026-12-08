# Stage 3 - TruFor v2 pre-flight configuration audit

Verified 2026-12-08 before starting Fold 2. Source of truth: Fold 0/1 checkpoints,
their train.log, scripts/infer_trufor_v2_fold.py and train_iml_native.py.

## Training pipeline (Fold 0/1 actual)

| item | value | evidence |
|---|---|---|
| training script | train_iml_native.py | train.log appended per epoch |
| checkpoint dir | outputs/phase5_v2/trufor_v2_1to1/fold{0,1} | best.pt / last.pt / metrics.json |
| split file | splits/folds_phash5.csv | 1000 val imgs per fold, OOF file counts match |
| crop size | 640 | metrics.json crop_size=640; ckpt crop_size=640; log "crop=640" |
| epochs | 25 | metrics.json epochs=25; log ep1..ep25/25 |
| batch size | 2 | log "bs=2" |
| grad accumulation | 8 (effective batch 16) | log "accum=8"; 6250 steps = 25 x 250 |
| patches per image | 1 | log "patches=1" |
| seed | 42 | script default |
| precision | bf16 autocast (torch.amp.autocast cuda bfloat16) | script |
| optimizer | AdamW betas (0.9, 0.999) | script |
| lr | noiseprint 1e-5 / encoder 3e-5 / head 1.5e-4 | script |
| weight decay | noiseprint 1e-4, others 1e-2, norm/bias 0 | script |
| scheduler | cosine, 1-epoch warmup, shared step counter | script |
| EMA | decay 0.999 (saved, NOT used for inference) | ckpt has ema; infer uses ck["model"] |
| Noiseprint++ freezing | frozen epochs 1-2, unfrozen from epoch 3 (optimizer rebuilt) | log "unfroze Noiseprint++ at epoch 3" |
| loss | MetricAlignedSegLoss: bce 0.4, tversky 0.6 (a=0.45,b=0.55), lovasz 0.25 from epoch 3 | script |
| augmentation | Native1to1Patches(edge_prob 0.5, fg_prob 0.25, seed 42) | script defaults |
| data loader | num_workers 4, pin_memory, drop_last, shuffle | script defaults |
| val protocol | 250-image random subset, seed 42, best-of-thresholds 0.10..0.90 step 0.05 | script |

Fold 0 result: best_epoch 15, val_subset 0.93860. Fold 1: best_epoch 25, val_subset 0.93415.

## Inference pipeline (Fold 0/1 actual)

| item | value |
|---|---|
| script | scripts/infer_trufor_v2_fold.py |
| checkpoint | best.pt, key "model" (state_dict) |
| TTA | 4 views: none, hflip, rot180, vflip (inverse-transformed, then mean) |
| tiling | predict_native(tile_size=640, overlap=0.33, batch_size=2) |
| OOF output | outputs/phase5_v2/trufor_v2_1to1/fold{k}/oof/{ID}.npy, float16, native HxW |
| test output | outputs/test_prob_cache/v2_trufor1to1_f{k}/{ID}.npy, float16, native HxW |
| calibration | per-fold threshold search on the fold's full OOF, 0.10..0.90 step 0.05 |

## Fold 2/3/4 reproduction command (unchanged hyperparameters)

    python train_iml_native.py --fold F --crop_size 640 --epochs 25 --batch_size 2 \
        --grad_accum 8 --patches_per_image 1 --split_csv splits/folds_phash5.csv \
        --output_dir outputs/phase5_v2/trufor_v2_1to1/foldF
    python scripts/infer_trufor_v2_fold.py --fold F

Every other value above is a script default and is therefore identical to Fold 0/1.

## Pre-flight validation performed

1. Config cross-check vs ckpt metrics.json + train.log for both existing folds: consistent.
2. Pipeline smoke test (fold 2, limit_train 8, limit_val 4, 1 epoch, temp dir): exit 0.
3. Report/eval block dry-run on the existing Fold 0 data (--skip_train --skip_infer):
   TruFor-only 0.90605, Global-only 0.95759, fusion(w=0.40,thr=0.41) 0.964877
   vs validated calibration 0.9648998 (abs diff 2.3e-5 from 201-bin quantisation).
4. Full 5-fold fusion script smoke-tested on folds 0-1 at 1000 bins: coarse optimum
   (w=0.40, thr=0.41) -> 0.9632430093739187, i.e. BIT-EXACT reproduction of the
   validated calibration score.
5. Disk: 331.9 GB free (need ~30 GB for 3 folds of ckpts + prob caches).
6. GPU: RTX 5060 Ti 16 GB, idle before launch.
