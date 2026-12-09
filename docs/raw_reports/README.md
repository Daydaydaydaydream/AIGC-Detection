# `docs/raw_reports/` — 权威实验报告索引

> 说明：文中以 `outputs/...`、`*.log`、`*.pt`、`sub_*.csv` 等形式出现的路径为本地训练产物，未纳入 Git，仅用于实验溯源；数据集与权重同样不入库。

本目录是工作区中已落盘实验报告的**只读副本（verbatim copy，未做任何数字改动）**。
报告与指南中的每一个数字，都以本目录文件为准；`docs/REPORT_GUIDE.md` 已逐条标注出处（文件名 + 小节）。

> **关于绝对路径**：部分 JSON 的 `dir` 字段保留了原始机器路径前缀（形如 `D:\projects\AIGC_Detection_Project\outputs\...`）。该前缀即本仓库根目录，不含用户名或凭据，属实验记录的原始状态，为保证副本保真而**未做改写**。阅读时按仓库相对路径理解即可。

## 一、主结果与融合

| 文件 | 内容 | 关键数字 |
|---|---|---|
| `oof_full5000_report.md` / `.json` | ⭐ **最重要**：Global1024 五折全量 OOF、2 折融合精确 2D 网格、四张面积分桶表 | 单模 0.95479；融合 0.96324 |
| `summary_5fold.md` | 5 折汇总：各折分数、3 个提交文件、融合规则 | TruFor F0/F1 = 0.90585 / 0.92293 |
| `stage1_decoupled_report.md` / `.json` | 族解耦融合（5 折 Global + 2 折 TruFor）与提交校验 | w=0.40 / thr=0.41；与校准方案 Dice 0.99606 |
| `5fold_fusion_summary.json` | 5 折融合阈值与面积摘要 | — |
| `summary_folds_0.md` | Fold 0 阶段性小结 | — |
| `summary_metrics.json` | 早期指标汇总 | — |
| `calibration_f01.md` / `.json` | Fold 0–1 校准记录 | — |
| `fusion_summary_0to1.json` / `fusion_buckets.json` | 2 折融合摘要与分桶 | — |
| `stage2_summary.json` | Stage 2 流式 OOF 运行摘要 | — |
| `fold{1,2,3,4}_oof_metrics.json` | 各折最优阈值与分数（fold0 未落盘，见下） | 各折 0.953–0.959 |

> 已知证据缺口：**Fold 0 的 `oof_metrics.json` 不存在**（目录内只有 `oof/` 与权重）。Fold 0 分数取自 `oof_full5000_report.md` §1 与 `summary_5fold.md`，来源可靠但缺原始 json。

## 二、消融与负结果

| 文件 | 内容 | 关键数字 |
|---|---|---|
| `today_cpu_exp_report.md` / `.json` | ⭐ 三大负结果：阈值左悬崖 / 门控与 Logit 融合 / 异构旧主干融合；含切分错位审计与像素相关性 | 线性细扫嵌套 CV 0.96289（−0.00035）；重权重异构 −0.010~−0.018 |
| `oof_postproc_validation.md` / `.json` | 76 组形态学/连通域后处理的 2 折嵌套 CV | 全局嵌套 0.962911（−0.000332），选中 base |
| `oof_error_anatomy.md` / `.json` | Top-50 错题误差解剖（FN / Boundary / FP-Noise / Hole 四类互斥） | FN 27、Boundary 14、FP-Noise 9、Hole 0 |

## 三、配置审计与可行性

| 文件 | 内容 |
|---|---|
| `stage3_config_audit.md` | TruFor v2 训练/推理配置逐项取证（crop 640 / overlap 0.33 / 4-view TTA / Noiseprint++ 冻结策略 / 分组学习率 / EMA），并给出 Fold 2–4 复现命令 |
| `stage4_ema_tta_probe_audit.md` | EMA 权重只读校验（可 `strict=True` 直接加载）、8-view D4 TTA 逆变换正确性（误差 0）、Fold 0 三组消融的脚本与耗时预估 |
| `stage4_third_backbone_audit.md` | 第三异构主干可行性审计（DINOv2-B/14 首选、ConvNeXt-B 备选）、14 个必须避开的坑、门禁规则 |

## 四、阅读顺序建议

1. `oof_full5000_report.md` → 拿到主结果与分桶（30 分钟）
2. `stage1_decoupled_report.md` + `summary_5fold.md` → 理解最终方案与提交（20 分钟）
3. `today_cpu_exp_report.md` → 负结果与方法论（40 分钟）
4. `oof_postproc_validation.md`、`oof_error_anatomy.md` → Discussion 素材（30 分钟）
5. `stage3_config_audit.md`、`stage4_*.md` → 复现细节与后续计划（按需）
