# Round 2 Playbook（双路线，一键执行）

> 所有新增开关默认关闭；不传参数时训练/搜索/推理行为与 Phase 2 完全一致。
> 所有 CPU 命令前加 $env:CUDA_VISIBLE_DEVICES=""；GPU 任务严格串行。

## 当前基线

- Phase 2 四折 8-view TTA OOF：convnext 0.82917 / 0.84067，segformer 0.84427 / 0.84861。
- 2-Fold 嵌套门禁：单阈值 t=0.45、w_convnext=0.4，OOF 0.853873；Round 1 LB 0.76。
- 审计结论：推理/RLE/EXIF/元数据/跨折泄露链路正常；Test 最大置信度显著低于 OOF，
  跨架构一致性 mean 0.750 vs OOF 0.848，指向语义 OOD，而不是提交格式 bug。

## 默认关闭开关一览

| 开关 | 默认 | 作用 |
|---|---|---|
| --ood_robust | 关闭 | 轻度亮度/噪声/模糊/强 JPEG 增强，抗公开测试退化 |
| --aux_cls_head | 关闭 | 空图辅助分类头（image-level empty/non-empty） |
| --aux_cls_weight | 0.0 | 辅助 BCE 权重，0 等于关闭；须配合 --aux_cls_head |
| --infer_scales | 768 | 全图推理尺度，可设 768,1024 多尺度平均 |
| --split_csv | splits/folds_phash5.csv | 唯一权威切分（pHash 5-Fold，无泄露） |
| --fg_crop_prob / --fg_crop_small_boost | 0.0 / off | 前景导向裁剪与 tiny 增强 |
| --infer_mode sliding_window | full | 滑窗推理（高分辨率） |

## 路线 A：抗 OOD + 5-Fold 无泄露重训（推荐先跑）

数据：splits/folds_phash5.csv（pHash/dHash/16x16 cosine 聚类，跨折近重复 0 对，5×1000）。

单折训练（示例 Fold 0）：

    python train.py --arch segformer_b4 --fold 0 --epochs 15 ^
      --img_size 768 --batch_size 4 --grad_accum 4 --precision bf16 ^
      --grad_checkpointing auto --split_csv splits/folds_phash5.csv ^
      --output_dir outputs/round2_routeA_segformer_fold0 ^
      --ood_robust --aux_cls_head --aux_cls_weight 0.1 ^
      --loss_type metric_aligned --loss_reduction sample ^
      --bce_weight 0.4 --bce_pos_weight 1.0 ^
      --tversky_weight 0.6 --tversky_alpha 0.45 --tversky_beta 0.55 ^
      --lovasz_weight 0.25 --lovasz_start_epoch 5

负样本/空图支持：SegDataset 在 annotation 为空且 mask 文件缺失时自动生成全 0 mask；
辅助分类头以 image-level "是否存在前景" 为 BCE target，可直接接收全 0 样本。
训练时只需让 --split_csv 指向包含这些 ID 的清单（或自定义 split 文件把负样本加入训练折）。

5-Fold 完成后：

    python scripts/oof_nested_search.py --outputs outputs --archs convnext_base,segformer_b4 ^
      --folds 0,1,2,3,4 --out_json outputs/round2_routeA_nested.json --w-lock-first

## 路线 B：高分辨率 + 多尺度推理

高分辨率短程微调（基于 Phase 2 Fold0）：

    python train.py --arch segformer_b4 --fold 0 --epochs 8 ^
      --img_size 1024 --batch_size 2 --grad_accum_steps 8 --precision bf16 ^
      --grad_checkpointing on --split_csv splits/folds_phash5.csv ^
      --init_weights outputs/segformer_b4_fold0/best.pt ^
      --output_dir outputs/round2_routeB_1024 ^
      --fg_crop_prob 0.6 --fg_crop_small_boost ^
      --loss_type legacy --scheduler cosine --min_lr 1e-6 --grad_clip 1.0

推理（全图 768+1024 平均；默认仍是 768）：

    python infer_and_submit.py --mode submit --outputs outputs ^
      --folds 0,1 --infer_scales 768,1024 ^
      --output outputs/sub_round2_routeB.csv

滑窗备选：

    python infer_and_submit.py --mode submit --outputs outputs ^
      --folds 0,1 --infer_mode sliding_window --tile_size 1024 --tile_overlap 0.25 ^
      --output outputs/sub_round2_sliding.csv

## 探针（只生成，不提交）

- outputs/probes/sub_probe1_empty_gate.csv：空图门控 tau=0.70（9.2% 空图）
- outputs/probes/sub_probe2_segformer_only.csv：纯 segformer
- outputs/probes/sub_probe2b_thr_shift.csv：融合阈值 0.55

## 建议执行顺序

1. 先用 3 份探针测 LB，确认断层是"过报"还是"空图/语义 OOD"。
2. 若空图门控有利：路线 A 的 aux_cls_head + 负样本是长期解。
3. 若高阈值有利：路线 B 多尺度/高分辨率优先。
4. 任何新 5-Fold 实验必须用 pHash 文件，禁止用旧 folds.csv 报告新 CV。

## 安全约定

- 不覆盖 outputs/convnext_base_fold*、outputs/segformer_b4_fold*、旧划分 splits/folds.csv（已弃用）、sub_round1_ensemble.csv。
- 每个实验独立 --output_dir。
- GPU 训练/推理串行；CPU 审计显式 CUDA_VISIBLE_DEVICES=""。
