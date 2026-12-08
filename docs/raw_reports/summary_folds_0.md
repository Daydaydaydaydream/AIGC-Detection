# Phase 5 v2 Fold0 汇总

## 显存与配置
- Global1024 chroma：1024×bs2、grad_accum8、bf16、gradient checkpointing；探测峰值 10.84GB。
- TruFor v2 1:1：crop_size=640、bs2、grad_accum8、bf16；训练观测峰值约 12.56GB。

## Fold0（folds_phash5.csv）OOF
| 模型/融合 | all | tiny | small | medium | large | 阈值 |
|---|---:|---:|---:|---:|---:|---:|
| Global1024 chroma | 0.95744 | 0.92434 | 0.96523 | 0.98198 | 0.98226 | 0.40 |
| TruFor v2 1:1 | 0.90585 | 0.85717 | 0.91467 | 0.94900 | 0.93736 | 0.50 |
| 融合（0.4 TruFor + 0.6 Global） | **0.96417** | 0.93920 | 0.96843 | 0.98292 | 0.98747 | 0.45 |

## 提交文件（CSV，无 ZIP）
- outputs/sub_v2_f0_fusion.csv
  - 5.737 MB，501 物理行，500 行，空图 1，平均面积 0.12258，RLE 校验通过。
- outputs/sub_v2_f0_global1024_only.csv
  - 5.933 MB，501 物理行，500 行，空图 0，平均面积 0.11952，RLE 校验通过。

## 后续一键续跑
python train_v2_multifold.py --folds 1,2,3,4 --models global1024_chroma,trufor_v2_1to1
（若使用当前等价入口，则分别续跑 Global 与 TruFor 的 Fold1-4，再执行融合脚本。）
