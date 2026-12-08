# PLAN.md — CS5489 AIGC Image Forgery Localization

本文件为 `D:\projects\AIGC_Detection_Project` 的唯一工程规范与执行基准。所有代码修改、训练启动与推理提交均须以本文件为准，并在执行前通过自动化回归测试。

---

## 1. 项目目标与基线

- **任务定义**：像素级 AIGC 篡改区域定位（二值语义分割，原图分辨率非正方形，输出列优先 1-indexed RLE）。
- **参考基线**：既有 2-Fold `segformer_b4` 集成方案（Public LB `0.57913`）。
- **本阶段目标**：在本地单卡 RTX 5060 Ti 16 GB 环境下，构建可复现、无泄漏、显存与内存受控的双架构（`convnext_base` FPN + `segformer_b4`）训练与推理流水线，通过异构集成、D4 TTA 与 OOF 双阈值滞回后处理稳定超越既有基线。

---

## 2. 目录结构与数据契约

```text
D:\projects\AIGC_Detection_Project\
├── PLAN.md                         # 本规范文件（唯一依据）
├── requirements.txt                # 锁定依赖版本
├── AIGC Detection Dataset 2026/
│   ├── train/images/               # 000001–005000.webp（5,000 张，518–4079 px，非正方形）
│   ├── test/images/                # 005001–005500.webp（500 张）
│   ├── train.csv                   # 列：ID, annotation(RLE), height, width（无 mask PNG）
│   ├── test.csv
│   └── sample_submission.csv       # 500 行提交模板
├── splits/
│   └── folds.csv                   # 5,000 行 × 5 折（每折 1,000 张）
│                                   # 列：ID, fold, area_frac, height, width, group_id
├── metrics_and_loss.py             # RLE 编解码、逐图指标、Tversky+BCE 损失、低阈值连通域预计算
├── dataset.py                      # 非正方形几何对齐、Albumentations 2.x 数据增强与反变换元数据
├── train.py                        # 双架构训练、BF16、梯度检查点、best checkpoint 与 OOF 落盘
├── infer_and_submit.py             # D4 TTA、OOF 网格搜索、多模型加权融合与 500 行提交校验
├── tests/
│   └── test_pipeline.py            # 4 项硬性单测（8 用例）
└── outputs/                        # 模型权重、日志、OOF 概率图与提交文件
```

- **数据划分基准**：统一复用 `splits/folds.csv`（按篡改面积比例 `area_frac` 分层 + 按同分辨率/同源 `group_id` 分组），所有架构共享同一份 5 折划分以保证 OOF 严格对齐，训练脚本通过 `--split_csv splits/folds.csv` 显式传入。

---

## 3. 运行环境基线（已锁定）

| 项目 | 锁定规格 |
| :--- | :--- |
| Conda 环境 | `aigc_seg`（Python `3.11.16`） |
| 深度学习栈 | `torch 2.8.0+cu128`、`torchvision 0.23.0+cu128`、CUDA `12.8` |
| GPU / 算力 | NVIDIA GeForce RTX 5060 Ti 16 GB（`sm_120`，原生 BF16 开启） |
| 核心库 | `albumentations 2.0.8`、`transformers 5.26.0`、`timm 1.0.31`、`segmentation-models-pytorch 0.6.0`、`scipy 1.17.1`、`scikit-learn 1.9.1`、`pytest 9.2.0` |
| OpenCV | 保留 `opencv-python-headless 5.1.0.95`，**禁止**再安装 `opencv-python` 避免冲突 |

---

## 4. 模块逐一实现规范与不变量

### 4.1 `metrics_and_loss.py`
1. **RLE 编解码（硬性不变量）**
   - 严格采用 **列优先（Fortran order / F-order）+ 1-indexed** 编码，与真实训练样本已验证结果一致。
   - 必须正确处理空掩膜以及末像素边界情况（`start + length == H * W + 1`）。
   - 与独立逐像素参考实现逐字节一致。
2. **评测指标（`compute_image_metrics` / `evaluate_dataset`）**
   - 所有验证指标必须在还原回**原图尺寸 `(H, W)`** 后的概率图/二值掩膜上按逐图（sample-wise）计算，禁止在缩略图分辨率或全局拼接层面近似评分。
3. **损失函数（`SamplewiseTverskyBCELoss`）**
   - 逐样本计算 Tversky Loss 与 BCE Loss 的加权组合，直接对齐逐图 F1/Dice 评测目标，避免大面积篡改图在 batch 梯度中淹没小面积篡改样本。
4. **双阈值后处理加速（`precompute_low_components`）**
   - 对每张 OOF 原图概率图预先提取候选低阈值 `t_low` 的连通域及其最高置信度与像素面积；网格搜索 `(t_low, t_high, min_area)` 时直接复用预计算结构（滞回规则：仅保留最大概率不低于 `t_high` 且面积不小于 `min_area` 的 `t_low` 连通域）。

### 4.2 `dataset.py`
1. **非正方形坐标严格对齐**
   - 输入图像经保比例缩放与填充至固定网络输入尺寸（默认 `768×768`），同时记录精确的几何恢复元数据，用于将输出概率图无漂移还原回原图 `(H, W)`。
   - 必须在横图与竖图（如 `513×800`、`900×420`）的四角与中心点验证零像素偏移。
2. **Albumentations 2.x 兼容**
   - 全面使用 2.x 参数规范（如 `fill` / `fill_mask`、`quality_range`），消除弃用告警或运行时异常。
3. **验证与测试确定性**
   - 验证集与测试集禁止使用任何随机增强，确保 OOF 与测试推理完全可复现。

### 4.3 `train.py`
1. **双架构配置**
   - `convnext_base`（FPN 解码器）：CNN 局部纹理与边缘伪影归纳偏置，实测约 `0.32 s/micro-step`，单折 15 epochs 约 `1.7–1.9 h`。
   - `segformer_b4`（`mit-b4` 骨干）：Transformer 全局语义与光照一致性建模，实测约 `0.53 s/micro-step`，单折 15 epochs 约 `2.5–2.8 h`。
2. **显存与精度护栏（Windows 长时间运行硬性要求）**
   - 默认训练分辨率 `768`、微批次 `BS=4`、混合精度 `BF16`。
   - **梯度检查点必须保持开启**（`auto` / enabled，峰值显存控制在 `7.5–8.3 GB` 区间）。禁止为提速关闭梯度检查点，防止 Windows 桌面合成器与验证阶段大图推理叠加引发中途 OOM。
3. **OOF 概率图内存与落盘护栏（硬性要求）**
   - 原图尺寸 `float16` 概率图单张最高约 `11.4 MB`（`2448×2448`），验证循环中**严禁**将 1,000 张全尺寸概率图同时常驻内存，逐张计算指标后立即释放临时大数组。
   - **严禁**每个 epoch 都将全量 OOF 概率图落盘；仅在验证集主指标刷新历史最佳时写盘（或在训练结束后重新加载 `best.pt` 执行一次全量验证并导出最终 OOF `float16` 概率图）。
4. **产物规范**
   - 每折独立输出目录（如 `outputs/{arch}_fold{k}/`），固定包含：`best.pt`、逐 epoch 训练/验证指标日志、OOF `float16` 概率图目录及汇总指标 JSON。

### 4.4 `infer_and_submit.py`
1. **D4 TTA**
   - 支持完整 8 变换二面体群（4 种旋转 × 2 种翻转）测试时增强，反向变换后在原图空间取平均，数值可逆误差须严格为 `0.0`。
2. **OOF 搜索与多模型融合**
   - 支持单折/多折及双架构按权重融合 OOF 概率图，严格在 OOF 上搜索最优融合权重与 `(t_low, t_high, min_area)` 后处理超参，禁止凭经验硬编码阈值提交。
3. **提交文件硬性校验**
   - 导出 CSV 后自动执行校验：严格 500 行、列名与 `ID` 顺序与 `sample_submission.csv` 完全一致、无 `NaN`/非法字符、RLE 编码符合列优先 1-indexed 规范，并打印非空掩膜占比及预测面积分位数统计。

### 4.5 `tests/test_pipeline.py`（回归门禁）
每次改动核心脚本后必须运行 `pytest tests/test_pipeline.py` 且全部通过，覆盖 4 项硬性单测：
1. 非正方形坐标前向/逆向对齐（`513×800`、`900×420` 四角 + 中心）。
2. D4 TTA 前向/逆向严格可逆（最大绝对误差 `0.0`）。
3. RLE 编解码 roundtrip、空掩膜与末像素边界，以及与逐像素参考实现逐字节一致。
4. 指标计算、损失函数前向/反向及 `precompute_low_components` 与直接连通域过滤结果一致性。

---

## 5. 分阶段执行计划与人工确认门禁

单卡 GPU 严格按**顺序执行**，禁止并行启动多个训练进程。

### Gate 0：启动前代码核查（已完成 / 每次改代码后复核）
- 核对 `train.py` 确认以下两项护栏已落地，若未满足先修复并重跑 `pytest`：
  1. 梯度检查点保持开启。
  2. 验证循环不常驻 1,000 张原图尺寸概率图，且仅在刷新 `best` 或训练结束后落盘一次 OOF `float16`。
- 运行 `pytest tests/test_pipeline.py` 全绿通过。

### Phase 1：单折快速闭环与 CV-LB 对齐验证（预计 1.8–2.0 小时）
目的：以最快速度跑通“训练 -> OOF 搜索 -> D4 TTA 推理 -> 500 行校验 -> 上榜核对”全链路，排除任何提交格式、掩膜极性或分布偏移隐患。

1. 训练 `convnext_base` Fold 0（15 epochs，768，BS4，BF16，梯度检查点开启，使用 `splits/folds.csv`）。
2. 基于 `convnext_base` Fold 0 的 OOF 概率图运行双阈值后处理网格搜索，记录最优 `(t_low, t_high, min_area)` 与 Fold 0 CV。
3. 使用 `convnext_base` Fold 0 `best.pt` + 最优后处理参数运行 `infer_and_submit.py`（开启 D4 TTA），生成单折验证提交 CSV 并通过 500 行完整性校验。
4. **人工确认门禁（Phase 1 结束后暂停等待指令）**：
   汇报以下数据，待人工提交 Kaggle 确认 CV 与 Public LB 对齐后再启动 Phase 2：
   - 平均每 epoch 耗时与峰值显存
   - 最佳 epoch 及对应验证指标（原始默认阈值 vs. OOF 搜索后指标）
   - OOF 最优 `(t_low, t_high, min_area)`
   - 提交文件路径、非空掩膜占比与预测面积统计

### Phase 2：Round 1 双架构夜间全量训练与集成（预计 7.0–7.5 小时）
待 Phase 1 榜单核对无误后，按以下顺序一次性挂机执行：

1. 训练 `convnext_base` Fold 1（15 epochs，约 1.8 h）
2. 训练 `segformer_b4` Fold 0（15 epochs，约 2.7 h）
3. 训练 `segformer_b4` Fold 1（15 epochs，约 2.7 h）
4. 双架构 OOF 融合与后处理搜索：在 Fold 0 + Fold 1（共 2,000 张 OOF）上分别评估单架构 2-Fold CV 与双架构加权集成 CV，搜索最优融合权重 `(w_convnext, w_segformer)` 及 `(t_low, t_high, min_area)`。
5. 生成双架构 4 模型（2 架构 × 2 折）D4 TTA 集成提交文件并通过 500 行校验。

### Phase 3：后续扩展（视 Phase 2 榜单与误差分析决定）
- 若 Phase 2 显著超过 `0.57913` 且双架构互补增益明显，补齐剩余 Fold 2/3/4 形成完整 5-Fold 集成。
- 视显存与耗时预算，评估高分辨率微调（如 `896` 或 `1024`）或引入第三异构骨干网络。

---

## 6. 执行命令参考（参数名以现有脚本 CLI 为准）

> 注：以下命令用于明确执行顺序与核心超参；实际执行时直接使用现有 `train.py` 与 `infer_and_submit.py` 已定义的 CLI 参数名，不得擅自破坏现有命令行接口。

### Phase 1 执行序列
```powershell
# 0. 激活环境并运行回归单测
conda activate aigc_seg
pytest tests/test_pipeline.py

# 1. 训练 ConvNeXt-Base Fold 0（实际参数名对齐当前 train.py）
python train.py --arch convnext_base --fold 0 --epochs 15 --img_size 768 --batch_size 4 --precision bf16 --grad_checkpointing auto --split_csv splits/folds.csv

# 2. 单折 OOF 后处理搜索 + D4 TTA 推理与提交校验（实际参数名对齐当前 infer_and_submit.py）
python infer_and_submit.py --runs outputs/convnext_base_fold0 --tta d4 --search_oof --output outputs/sub_convnext_f0.csv
```

### Phase 2 夜间顺序执行序列（Phase 1 人工确认后启动）
```powershell
# 1. 顺序完成剩余 3 折训练
python train.py --arch convnext_base --fold 1 --epochs 15 --img_size 768 --batch_size 4 --precision bf16 --grad_checkpointing auto --split_csv splits/folds.csv
python train.py --arch segformer_b4  --fold 0 --epochs 15 --img_size 768 --batch_size 4 --precision bf16 --grad_checkpointing auto --split_csv splits/folds.csv
python train.py --arch segformer_b4  --fold 1 --epochs 15 --img_size 768 --batch_size 4 --precision bf16 --grad_checkpointing auto --split_csv splits/folds.csv

# 2. 双架构 4 模型 OOF 权重/阈值搜索与集成提交
python infer_and_submit.py --runs outputs/convnext_base_fold0 outputs/convnext_base_fold1 outputs/segformer_b4_fold0 outputs/segformer_b4_fold1 --tta d4 --search_oof --output outputs/sub_round1_ensemble.csv
```

---

## 7. 异常处理与中止条件

- **中途 OOM**：禁止降低分辨率直接续跑导致折间不一致；先核查是否误关梯度检查点或验证集未及时释放 GPU/CPU 张量，修复后从对应折重新启动。
- **Loss NaN / 验证指标异常崩塌**：立即中止当前折并保存最近日志，排查学习率、BF16 数值稳定性（尤其是 Tversky 分母 `eps`）与空掩膜梯度。
- **提交校验不通过**：严禁绕过校验直接输出 CSV，必须修复并重跑 `pytest tests/test_pipeline.py`。