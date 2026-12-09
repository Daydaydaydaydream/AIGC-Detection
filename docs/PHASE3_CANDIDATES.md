# Phase 3 候选实验命令（只写不跑）

> 严禁在 Phase 2 期间执行。所有命令保持旧默认路径不变；
> 新能力全部通过显式开关开启。CPU 校验命令均已带 CUDA_VISIBLE_DEVICES=""。

## 兼容性默认值（Phase 2 原行为）

| 参数 | 默认 | 说明 |
|---|---|---|
| --loss_type | legacy | 原 loss |
| --loss_reduction | batch | 仅 metric_aligned 时生效；sample 为新增单图等权口径 |
| --differential_lr | off | 默认仍 2 组 LR |
| --scheduler | legacy | 原 warmup + cosine |
| --warmup_epochs | 1.0 | 既有默认，未改 0 |
| --grad_checkpoint | auto | 既有默认；Phase 3 高分辨率可显式 on |
| --grad_accum_steps | None | None 时沿用 --grad_accum=4 |
| --fg_crop_prob | 0.0 | 关闭 |
| --fg_crop_small_boost | off | |
| --init_weights | None | 不加载外部权重 |
| --infer_mode | full | 原 8 视角 TTA 全图推理 |

## 实验 A：SegFormer-B4 收敛验证（25–30 epochs）

    python train.py --arch segformer_b4 --fold 0 --epochs 25 ^
      --img_size 768 --batch_size 4 --grad_accum 4 --precision bf16 ^
      --grad_checkpointing auto --split_csv splits/folds_phash5.csv ^
      --loss_type legacy ^
      --differential_lr --encoder_lr 6e-5 --decoder_lr_mult 5.0 ^
      --warmup_epochs 2 --scheduler cosine --min_lr 1e-6 ^
      --grad_clip 1.0

目的：判断 Phase 2 的 15 epoch 是否仍在陡峭上升期（当前 segformer Fold0 截至 ep10 末轮 +0.00931）。
建议同时保存一份 --epochs 30 的对照，观察最后 5 轮斜率是否 <0.002。

## 实验 B：Loss 粒度对齐（严格单变量：仅 Loss）

与 Phase 2 segformer_b4 Fold 0 的训练长度、LR、scheduler、增强、GPU 配置完全一致，
只切换 metric-aligned sample-level loss；输出目录独立，禁止覆盖 Phase 2 成果。

    python train.py --arch segformer_b4 --fold 0 --epochs 15 ^
      --img_size 768 --batch_size 4 --grad_accum 4 --precision bf16 ^
      --grad_checkpointing auto --split_csv splits/folds_phash5.csv ^
      --output_dir outputs/phase3_expB_sample_loss ^
      --loss_type metric_aligned --loss_reduction sample ^
      --bce_weight 0.4 --bce_pos_weight 1.0 ^
      --tversky_weight 0.6 --tversky_alpha 0.45 --tversky_beta 0.55 ^
      --lovasz_weight 0.3 --lovasz_start_epoch 5

基线：Phase 2 segformer_b4 Fold 0 的 8 视角 TTA OOF Score = 0.844268。
评估：训练结束后用 scripts/diagnose_oof.py 对
outputs/phase3_expB_sample_loss/segformer_b4_fold0/oof 与 Phase 2 同折 OOF
做同阈值分桶对比（tiny/small/medium/large 的 Score/FG IoU/FG Recall 与 FP 空间归因）。

## 实验 C：高分辨率 + 前景裁剪短程微调（基于 Fold 0 最优权重）

    python train.py --arch segformer_b4 --fold 0 --epochs 8 ^
      --img_size 1024 --batch_size 2 --grad_accum_steps 8 --precision bf16 ^
      --grad_checkpoint on --split_csv splits/folds_phash5.csv ^
      --init_weights outputs/segformer_b4_fold0/best.pt ^
      --fg_crop_prob 0.6 --fg_crop_small_boost ^
      --loss_type legacy ^
      --differential_lr --encoder_lr 3e-5 --decoder_lr_mult 5.0 ^
      --warmup_epochs 1 --scheduler cosine --min_lr 1e-6 ^
      --grad_clip 1.0

高分辨率推理（实验 C 权重）：

    python infer_and_submit.py --mode submit --outputs outputs ^
      --folds 0 --infer_mode sliding_window --tile_size 1024 ^
      --tile_overlap 0.25 --output outputs/sub_highres_fold0.csv

## RTX 5060 Ti 16GB 显存安全组合（基于 Phase 2 实测）

| 分辨率 | 架构 | 推荐 batch_size x grad_accum_steps | 预计 allocated | 备注 |
|---|---|---|---|---|
| 768 | segformer_b4 | 4 x 4 | ~7.5 GB | Phase 2 实测 |
| 768 | convnext_base | 4 x 4 | ~5.8 GB | Phase 2 实测 |
| 1024 | segformer_b4 | 2 x 8 | ~6.7 GB | 梯度检查点 on |
| 1024 | convnext_base | 2 x 8 | ~5.1 GB | 梯度检查点 on |
| 1024 | 任一 | 1 x 16 | ~3.3–5.1 GB | 最保守 |

保持等效 batch = 16；桌面/浏览器会额外占用 1.5–2.5 GB，建议训练时关闭大型 GPU 应用。

## Phase 2 结束后的 CPU 诊断与后处理评估命令

    $env:CUDA_VISIBLE_DEVICES=""
    python scripts/diagnose_oof.py --outputs outputs ^
      --archs convnext_base,segformer_b4 --folds 0,1 ^
      --out_dir outputs/diagnosis_round1

    $env:CUDA_VISIBLE_DEVICES=""
    python scripts/eval_no_empty_postprocess.py --outputs outputs ^
      --archs convnext_base --folds 0,1 ^
      --out_json outputs/no_empty_postprocess_eval.json

## 当前禁止
- 禁止运行 A/B/C 任一命令；
- 禁止新建 GPU 训练/推理；
- 诊断与评估脚本必须带 CUDA_VISIBLE_DEVICES=""。
