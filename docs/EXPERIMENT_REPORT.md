# AI 局部编辑图像篡改区域分割（AIGC-Detection）

> **归档说明**：本文为 `README.md` 的完整实验报告归档副本（生成于 2026-12-10），用于长期保存 Stage 1–5 的方法、消融表格与负结果；两份文档内容保持一致。

> **路径约定**：文中行内代码出现的 `scripts/`、`splits/`、`outputs/`、`stage5_final_battle/` 等路径均相对**仓库根目录**；在 `docs/` 下浏览时，实际文件位置需在路径前加 `../`。文末的 Markdown 超链接已按 `docs/` 目录校正。

---

> 基于**双范式解耦集成（Global Semantic + Native 1:1 Forensic）**、**多尺度推理外推（MS-TTA）**与**嵌套交叉验证门控（LOFO Stop-Loss）**的像素级图像篡改定位方案。

本仓库对应竞赛任务：对局部 AIGC 编辑图像输出**同尺寸二值篡改掩码**，官方指标为逐图加权的 `Official = 0.7·IoU + 0.3·Recall`，再对全图等权平均。完整实验归档见 [`docs/EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md)，思路复盘见 [`docs/JOURNEY.md`](JOURNEY.md)，写作速查见 [`docs/REPORT_GUIDE.md`](REPORT_GUIDE.md)。

## 📌 文档导航

| 入口 | 用途 |
|---|---|
| [`docs/EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) | **完整实验报告归档**（本文全文，含全部表格与负结果） |
| [`docs/JOURNEY.md`](JOURNEY.md) | 思路与实验演进复盘（七个关键决策、踩坑记录） |
| [`docs/REPORT_GUIDE.md`](REPORT_GUIDE.md) | 报告写作速查（Method / Setup / Results / Ablation / Error Analysis） |
| [`docs/raw_reports/`](raw_reports/) | 权威报告原件（27 份只读副本，数字以此为准） |
| [`docs/FINAL_SUBMISSION_GUIDE.md`](FINAL_SUBMISSION_GUIDE.md) | **Stage 5 最终提交指南**：双选 CSV、门控记录、健康度校验 |
| [`docs/STAGE5_DASHBOARD.md`](STAGE5_DASHBOARD.md) | Stage 5 流水线看板快照（各步骤真实状态） |
| [`docs/AUDIT_20261209_SUMMARY.md`](AUDIT_20261209_SUMMARY.md) | 2026-12-09 全量误差审计摘要（n=4000） |
| [`docs/PHASE3_CANDIDATES.md`](PHASE3_CANDIDATES.md) | 早期主干选型与 16 GB 显存预算 |
| [`docs/ROUND2_PLAYBOOK.md`](ROUND2_PLAYBOOK.md) | 第二轮作战手册 |

## 📊 核心指标速览

| 项目 | 数值 | 说明 |
|---|---:|---|
| **上一版最佳 LB（`g5_t4`）** | **0.96543** | `g5_t4`：Global 5 折 (1024) + TruFor 4 折，`0.60G+0.40T @ 0.41` |
| **Stage 5 MS-TTA（FINAL）** | **OOF 0.96414 / LB 0.96734** | Global 5 折 `1024+1280` 双尺度 4-flip TTA + TruFor 4 折；Public LB **`0.96734`**（较 `g5_t4` **`+0.00191`**，排名第 7） |
| 2 折校准 OOF | 0.96324 | 与 LB 0.96318 仅差 **6e-5**，证明 pHash 切分无泄漏 |
| Global1024 单模五折 OOF | 0.95479 | thr=0.38，Dice 0.96744 / IoU 0.94545 / Recall 0.97660 |
| TruFor v2 单模 | 0.90585 (F0) / 0.92293 (F1) | 单模弱，但融合净增益 +0.0085 |
| 最弱面积桶 | `<1%`：0.89931（单模）→ **0.92274**（融合） | 极小目标是全场瓶颈，也是最大增益来源（+0.0234） |
| v1 旧主干基线 | ConvNeXt-B 0.831 / SegFormer-B4 0.842 | 未做 pHash 对齐切分，仅作历史对照 |

---

## 1. 任务定义与核心挑战

- **任务目标**：对局部 AI 编辑图像输出像素级二值篡改掩码，官方评测指标为逐图加权指标：
  $$\text{Official} = 0.7 \cdot \text{IoU} + 0.3 \cdot \text{Recall}$$
- **核心难点**：
  1. **分辨率跨度大（1–12 MP）**：全局语义模型需要大感受野捕捉光影与结构违和，但整图缩放会损伤高频取证痕迹与极小目标边缘；1:1 取证模型保留微观伪影，但缺乏全局语义上下文。
  2. **极小目标主导失分**：面积小于 1% 的极小目标（`tiny_lt1`）和小目标（`small_1to5`）在官方指标与常规 Dice 之间产生最显著的落差。

---

## 2. 方法设计与防泄漏实验协议

### 2.1 零泄漏验证体系

- **分组折划分**：采用基于感知哈希分组的 5 折交叉验证（`folds_phash5.csv`），防止近重复样本跨折泄漏。
- **统一评测口径**：全流程对齐 `metrics_and_loss.py` 官方公式，使用 1001-bin 精细概率直方图并经原始概率图逐像素复核（小数点后 9 位完全一致）。
- **门控与嵌套检验**：所有融合权重、校准参数、后处理阈值均强制通过 **4 折 Leave-One-Fold-Out（LOFO）嵌套交叉验证**；所有新架构或微调分支须先通过最难折（Fold 2）单折探针门控，未过线立即止损。

### 2.2 双范式解耦集成架构

- **全局语义流（`Global1024`）**：5 折 `SegFormer-B4`，预处理采用等比长边缩至 1024 + 镜像填充（`fit_image`），推理后裁剪回原尺寸，主攻全局光影、几何与语义异常。
- **原生取证流（`TruFor` v2）**：4 折 1:1 原生分辨率取证分支，保留像素级噪声残差与重压缩伪影特征。
- **线性解耦融合**：
  $$P_{\text{ens}} = 0.60 \cdot \bar{P}_{\text{Global}} + 0.40 \cdot \bar{P}_{\text{TruFor}}, \quad \text{thr} = 0.41$$
- **多尺度推理外推（MS-TTA）**：利用 `SegFormer` 无绝对位置编码（Mix-FFN）的高分辨率外推能力，在零重新训练的前提下为 5 折 `Global1024` 补齐 `1024 + 1280` 双尺度 + 4 路翻转 TTA。`1280` 尺度将 1/4 MLP 解码器内部特征图面积扩大 **1.56 倍**，直接修复缩放导致的边缘模糊。

---

## 3. 核心消融与迭代实验结果

### Table 1a：最难折（Fold 2, $n=1000$）双范式互补性与分桶增益验证

| 模型 / 融合配置 | Fold 2 整体分 | 相对 Global 增益 | `tiny_lt1` (<1%) | `small_1to5` | `medium_5to20` | `large_gt20` | 最优单模阈值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TruFor` 单折（Fold 2） | `0.88736` | `-0.06555` | `0.76251` | `0.87357` | `0.92868` | `0.95765` | `0.565` |
| `Global1024` 单折（Fold 2） | `0.95291` | — | `0.89004` | `0.95266` | `0.97202` | `0.98018` | `0.325` |
| **双模融合 (`0.60G+0.40T @ 0.41`)** | **`0.96105`** | **`+0.00814`** | **`0.90884`** (`+0.01880`) | **`0.96069`** (`+0.00803`) | **`0.97665`** (`+0.00463`) | **`0.98434`** (`+0.00416`) | `0.405` ($\Delta=1.2\times 10^{-4}$) |

> **分析**：`TruFor` 单模虽低于 `Global1024` 逾 6.5 个百分点，但因取证特征与语义特征强互补，融合后在最难折反超 `Global` 达 **`+0.00814`**；其中极小目标桶 `tiny_lt1` 获益 **`+0.01880`**（全量平均增益的 2.3 倍、大目标桶的 4.5 倍），且固定阈值 `0.41` 与折内最优阈值 `0.405` 仅差 `1.2e-4`，具备极强泛化稳定性。

### Table 1b：主线演进、折数边际收益与多尺度 TTA 跃升

| 版本 | 模型与推理配置 | 4 折 OOF Dice ($n=4000$) | 4 折 OOF Official ($n=4000$) | Fold 2 Official ($n=1000$) | Public LB | 边际 LB 增量 | 测试集健康度（面积 / 空图 / 重合度） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `g5_t2` | Global 5折 (1024) + TruFor 2折 | — | — | — | `0.96414` | 基线 | 面积 `0.12527` / 空图 1 |
| `g5_t3` | Global 5折 (1024) + TruFor 3折 | `0.97424` *(3折)* | — | `0.96105` | `0.96514` | `+0.00100` | 面积 `0.12479` / 空图 1 / vs `g5_t2` Dice `0.9977` |
| `g5_t4` (`m1`) | Global 5折 (1024) + TruFor 4折 | `0.97370` | `0.96203` | `0.96099` | `0.96543` | `+0.00029` | 空图 1 / vs `g5_t3` Dice `0.99925` |
| **`Stage 5 MS-TTA` (`FINAL`)** | **Global 5折 (`1024+1280` 4-flip TTA) + TruFor 4折** | — | **`0.96414`** (`+0.00211`) | **`0.96341`** (`+0.00242`) | **`0.96734`** | **`+0.00191`** | 501 行校验通过 / 空图 1 / 面积 `0.12508` / vs 基线 Dice `0.996` |

> **分析**：TruFor 2→3 折带来 `+0.00100` 高转化率去噪增益，但 3→4 折衰减至 `+0.00029`。据此提前拦截 TruFor Fold 4（节省约 9.5 小时 GPU），将算力转投零训练多尺度 TTA，仅用约 1.5 小时即在 4000 张全量 OOF 上取得 **`+0.00211`** 确定性增益。

该 OOF 增益在 Public LB 上兑现为 **`+0.00191`**（OOF→LB 转化率 **90.5%**），较 `g5_t2` 累计提升 **`+0.00320`**，Public 排名升至 **第 7 名**。

**最终双选提交（Kaggle Final）**

| 定位 | 文件 | Public LB | 说明 |
|---|---|---:|---|
| **主稿（推荐）** | `outputs/sub_stage5_FINAL.csv` | **`0.96734`** | Stage 5 MS-TTA；4 折 OOF `0.96414`，OOF→LB 转化率 **90.5%**，较 `g5_t2` 累计 **+0.00320**，Public 排名 **第 7** |
| 保守基线 | `outputs/sub_stage4_m1_g5_t4_raw.csv` | `0.96543` | `g5_t4`（Global 5 折 1024 + TruFor 4 折，`0.60G+0.40T @ 0.41`），双选兜底 |

---

## 4. 官方指标公式拆解与全量误差取证（$n=4000$）

在 4 折全量 OOF（`g5_t4`, `0.40T+0.60G @ 0.41`）上，测得 $\overline{\text{Dice}}=0.9737014$、$\overline{\text{IoU}}=0.9546893$、$\overline{\text{Recall}}=0.9791455$、$\overline{\text{Official}}=0.9620261$。两口径间 `-0.0116753` 的系统性差距精确拆解为：

$$\overline{\text{Official}} - \overline{\text{Dice}} = 0.7(\overline{\text{IoU}} - \overline{\text{Dice}}) + 0.3(\overline{\text{Recall}} - \overline{\text{Dice}}) = -0.0133085 + 0.0016332 = -0.0116753$$

### Table 2a：按目标面积分桶的指标差归因

| 目标面积桶 | 样本数 $n$ | mean Dice | mean Official | 桶内 Gap ($\text{Dice}-\text{Official}$) | 对总 Gap 贡献 | 占总 Gap 比例 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny_lt1` (<1%) | 698 | `0.93918` | `0.91870` | `0.02048` | `0.00357` | **30.6%** |
| `small_1to5` (1–5%) | 1385 | `0.97369` | `0.96051` | `0.01318` | `0.00456` | **39.1%** |
| `medium_5to20` (5–20%) | 1207 | `0.98416` | `0.97581` | `0.00835` | `0.00252` | 21.6% |
| `large_gt20` (>20%) | 710 | `0.98989` | `0.98414` | `0.00575` | `0.00102` | 8.7% |
| **全量合计** | **4000** | **`0.97370`** | **`0.96203`** | **`0.01168`** | **`0.01168`** | **100.0%** |

- `tiny_lt1` 与 `small_1to5` 合计贡献了 **69.7%** 的公式指标差。

### Table 2b：四类互斥误差取证统计

| 误差类别 | 定义口径 | 样本数（占比） | 关键诊断结论 |
| :--- | :--- | :---: | :--- |
| **A 类（零信号漏检）** | GT 非空，$\text{Dice} < 0.10$ 且 GT 内 $\max(G,T) < 0.05$ | **0 (0.0%)** | 双模型无完全定位盲区；`tiny_lt1 @ 0.05` 图级召回 **100.0%**、像素覆盖 **98.9%** |
| **B 类（弱信号/过分割失败）** | GT 非空，GT 内 $\max(G,T) \ge 0.05$ 且 $\text{Dice} < 0.50$ | **24 (0.6%)** | 分布在 24 个不同分辨率，含 10 例面积爆炸过分割及极端欠分割 |
| **C 类（纯误报）** | 空 GT 产生非空预测 | **0 (0.0%)** | 背景抑噪稳健，无整图误报 |
| **D 类（边界与尺度偏移）** | GT 非空，$0.50 \le \text{Dice} < 0.95$ | **335 (8.4%)** | 核心失分源；GT 面积相关性（$\rho=-0.556$）显著强于缩放比例（$\rho=+0.239$）与长宽比（$\rho=+0.200$） |
| **OK（高质量样本）** | $\text{Dice} \ge 0.95$ | **3641 (91.0%)** | 主体样本接近满分，要求精修与后处理必须保证高置信区零回撤 |

---

## 5. 负结果、门控止损与静态审计记录

为防止过拟合验证集与无效消耗算力，项目严格执行嵌套门控与启动前只读审计，以下 5 项负结果均被及时止损或拦截：

| 探索方向 | 实验配置与验证范围 | 实测结果 vs 门控线 | 决策 | 深度技术归因 |
| :--- | :--- | :--- | :---: | :--- |
| **LOFO 校准与后处理** | 4 折 LOFO：权重重搜 / 温度缩放 / 滞后生长 / Platt + 逐图期望官方阈值 | 固定阈值 `+0.00025` (2/4折)；滞后生长 `0.96103`；逐图动态阈值 `0.95630`（门控 `+0.0005`） | **REJECT** | `0.60/0.40 @ 0.41` 已逼近全局标量最优；逐图期望阈值因像素空间强相关性破坏独立性假设而退化 |
| **Rocket 1（Stage-2 残差精修器）** | `ConvNeXt-Small` 10 通道（RGB+SRM+先验+分歧图），Fold 2 探针 | 修复验证子集选模 bug 后 $\Delta = -0.00073$（门控 `+0.0035`） | **STOP-LOSS** | 91% 样本已达 `0.95+`，ROI 内被已正确像素主导；全区域微扰对好图的轻微回撤抵消难图收益 |
| **Rocket 2（DINOv2-L 双流分支）** | `vit_large_patch14_reg4_dinov2` (518×518) + 高频卷积流，Fold 2 探针 | 单模 Dice `0.7679`（`tiny_lt1` 仅 `0.503`），相关性 $r=0.865$，融合 $\Delta = -0.00363$ | **STOP-LOSS** | 去相关达标（$r < 0.92$），但 518 下采样严重损毁极小目标且短程冷启欠校准（最优阈值 `0.10`） |
| **Global 1280 热启微调** | 现有 Global1024 权重热启 1280 官方损失微调，Fold 2 探针 | Fold 2 Official `0.96000`（低于基线 `0.96099` 与 MS-TTA `0.96341`） | **STOP-LOSS** | 短程切换损失函数扰动原收敛权重的边界概率校准，反不如纯推理多尺度外推稳健 |
| **Rocket 3（伪标签脚本预审计）** | 启动 GPU 前静态只读代码审计 | 发现真标图第 4 通道误喂 GT 掩码（测试期喂融合概率）及缺失图 fallback 置强背景 bug | **INTERCEPT** | 提前拦截标签泄漏与训练/推理分布错配，避免无效消耗 14–20 小时 GPU |

---

## 6. 工程保障与复现实践

- **确定性验证与异常防护**：修复了 9 张全前景 GT 图断言崩溃、Windows `spawn` 模式下 DataLoader 闭包不可 pickle、多任务并发触发 15 GB 宿主内存溢出、以及 HuggingFace 直连硬超时（统一路由 `hf-mirror.com`）等工程问题。
- **冷热数据归档**：大体积历史归档严格执行“单线程拷贝 → 文件数/字节/SHA256 逐一校验 → 写入还原清单 → 释放主盘”事务流，累计零误差归档 115.7 GB。

---

## 7. 总结与后续展望

1. **核心结论**：在目标定位已近饱和（`A=0, C=0`）的阶段，通过精确拆解官方指标公式并利用 Transformer 主干的无位置编码外推特性引入 `1024+1280` 双尺度 TTA，获得了显著高于折数堆叠与短程微调的确定性增益。
2. **Future Work**：针对 `<5%` 小目标边界锐度瓶颈，后续可探索原生 1024 级高分辨率锐利边缘分割底座（如 SAM2 / Hiera-Large 微调）与严格纯 3 通道、Ignore-Band 隔离的无泄漏半监督域自适应方案。

---

## 8. 项目结构与复现指南

### 8.1 环境安装

~~~bash
conda create -y -n aigc_seg python=3.11
conda activate aigc_seg
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
~~~

> `torch 2.8.0+cu128` 是 RTX 5060 Ti（Blackwell sm_120 / BF16）所需版本。完整固定版本见 `requirements.txt`（与 `aigc_seg` 环境 `pip freeze` 逐项一致）。实测硬件：单卡 RTX 5060 Ti 16 GB、宿主内存 15 GB 护栏、Windows 11。

### 8.2 数据放置

将竞赛数据解压为以下结构（**数据本身不进 Git**，见 `.gitignore`）：

~~~
AIGC Detection Dataset 2026/
├── train/            # 5000 张无损 WebP
├── test/             # 500 张
├── train.csv         # ID, annotation(RLE), height, width
├── test.csv
└── sample_submission.csv
~~~

掩码从 `train.csv` 的列优先 RLE 解码（仓库不附带 mask PNG）；若存在 `train/masks` 会自动优先使用。

### 8.3 目录结构

~~~
.
├── docs/                          # 已入库文档 8 篇 + raw_reports/ 27 份
│   ├── EXPERIMENT_REPORT.md       # 完整实验报告归档
│   ├── FINAL_SUBMISSION_GUIDE.md  # Stage 5 最终提交指南
│   ├── STAGE5_DASHBOARD.md        # Stage 5 看板快照
│   ├── AUDIT_20261209_SUMMARY.md  # 全量误差审计摘要
│   ├── JOURNEY.md                 # 思路与实验演进复盘
│   ├── REPORT_GUIDE.md            # 报告写作速查（五段式）
│   ├── PHASE3_CANDIDATES.md       # 早期选型与显存预算
│   ├── ROUND2_PLAYBOOK.md         # 第二轮作战手册
│   └── raw_reports/               # 27 份原始报告副本（.md / .json）
│
├── scripts/                       # 35 个实验脚本（见 8.4）
├── splits/
│   └── folds_phash5.csv           # 唯一权威切分：pHash 分组 5 折 × 1000
├── datasets/                      # native_1to1.py（1:1 patch 采样）
├── models/                        # iml_pretrained.py / aux_cls.py
├── losses/                        # metric_aligned.py
├── inference/                     # sliding_window.py
├── postprocess/                   # no_empty_cc.py
├── tests/                         # 6 个单元测试
├── third_party/                   # vendored TruFor 源码与文档（不含权重）
│
├── stage5_final_battle/           # Stage 5 核心推理脚本（其余为本地资产）
│   ├── common.py                  # 路径/指标/融合/校准/CSV 导出工具
│   └── step2_global_mstta.py      # 1024+1280 4-flip MS-TTA 推理与终稿导出
│
├── train_global1024_v2.py         # 族 A：Global1024（SegFormer-B4 + 7 通道）
├── train_iml_native.py            # 族 B：TruFor v2 原生 1:1
├── train.py                       # v1 旧主干（历史基线）
├── infer_and_submit.py            # v1 旧管线：OOF 阈值/融合搜索 + CSV
├── dataset.py                     # 数据集、RLE 解码、图像增强
├── metrics_and_loss.py            # 官方指标 + 损失 + 后处理 + RLE
├── requirements.txt
├── PLAN.md
├── today_cpu_exp_report.md
├── today_cpu_exp_report.json
└── .gitignore
~~~

### 8.4 关键脚本速查（`scripts/`）

| 类别 | 脚本 | 说明 |
|---|---|---|
| **切分与缓存** | `make_phash_folds.py` | 用 pHash/dHash 近重复聚类生成防泄漏 5 折切分 |
| | `precompute_global_chroma_maps.py` | 预计算 4 通道 1024 色度/高通缓存（CPU） |
| **族 A 训练/推理** | `infer_global1024_v2.py` | Global1024 的 8 视角 TTA 推理，输出 native 分辨率 OOF/测试概率 |
| **族 B 训练/推理** | `infer_trufor_v2_fold.py` | TruFor v2 单折推理（4 视角 TTA + 640 滑窗） |
| | `infer_trufor_v2.py` / `infer_iml_native.py` | TruFor/IML 原生 1:1 全量滑窗推理 |
| **融合与提交** | `stage1_decoupled.py` / `stage1_v2_correct.py` | 按模型族解耦融合，生成最终提交 CSV |
| | `stage3_final_fusion.py` | 5 折全量 OOF 联合网格 + 细阈值扫描 + 安全边际 + CSV 导出 |
| | `fuse_v2_multifold.py` | 精确全量 OOF 的 2 折融合校准 |
| **OOF 评估** | `stage2_full_oof.py` | 全 5000 流式 OOF 统计（1001-bin 直方图，不落内存） |
| | `diagnose_oof.py` | OOF 误差与面积桶诊断 |
| | `oof_nested_search.py` / `eval_no_empty_postprocess.py` | 后处理的 2 折嵌套 CV 门控搜索 |
| **训练流水线** | `stage3_fold_pipeline.py` | 单折「训练 → OOF 推理 → 测试推理 → 报告」串行流水线 |
| | `stage3_autocontinue_watcher.py` | 守护进程：按折串行续跑 Fold 2–4 |
| **消融探针** | `stage4_probe_ema_tta_f0.py` | EMA vs raw、4/8 视角 TTA、overlap 0.33/0.50 三组消融 |
| **今日 CPU 实验** | `today_expA.py` | 显式软门控 / 非线性融合 / 0.005 细阈值网格 |
| | `today_expB.py` | 异构缓存盘点、切分对齐审计、多族权重搜索 |
| | `today_postproc.py` | 76 组形态学/连通域后处理 + 2 折嵌套 CV |
| | `today_b_grid.py` / `today_b_heavy.py` | 多族单纯形网格 / 重权重公平阈值核查 |
| | `today_corr2.py` / `today_export.py` / `today_report.py` / `today_lib.py` | 相关性重算 / 门控导出 / 报告渲染 / 公共库 |
| **审计** | `audit_cv_lb_gap.py` | CV 与 LB 差距审计（只读、CPU） |
| | `audit_forensic_1to1.py` | 1:1 与 768 物理取证对比审计 |
| | `audit_phase1.py` | 收敛曲线与 train/test 面积分布审计 |
| **对照实验** | `compare_expB_oof.py` / `compare_iml_oof.py` | ExpB 与 IML 的 OOF 对照 |
| **辅助** | `build_lb_probes.py` / `build_expB_swap_submission.py` | LB 探针构造 / 单折替换提交构造 |
| | `run_phase2.ps1` / `today_isolation.ps1` | 资源隔离启动脚本（限线程、降优先级） |

### 8.5 复现运行

~~~bash
# 0) 族 A 首次需生成 4 通道色度/高通缓存（CPU，约 10.7 GB，耗时 ~11 min）
python scripts/precompute_global_chroma_maps.py

# 1) 族 A：Global1024 逐折训练（15 epoch，batch 2 × accum 8，BF16；单折约 4h22m）
python train_global1024_v2.py --fold 0 --size 1024 --batch 2 --accum 8 --epochs 15
python scripts/infer_global1024_v2.py --fold 0        # 8 视角 TTA → OOF/测试缓存

# 2) 族 B：TruFor v2 训练 + 推理（25 epoch，crop 640，Noiseprint++ 前 2 epoch 冻结）
python train_iml_native.py --fold 0 --crop_size 640 --epochs 25 --batch_size 2 \
    --grad_accum 8 --patches_per_image 1 --split_csv splits/folds_phash5.csv \
    --output_dir outputs/phase5_v2/trufor_v2_1to1/fold0
python scripts/infer_trufor_v2_fold.py --fold 0       # 4 视角 TTA + 640 滑窗

# 3) 全量 OOF 评估与分桶
python scripts/stage2_full_oof.py

# 4) 族解耦融合与提交
python scripts/stage1_decoupled.py                    # 0.40·TruFor + 0.60·Global，thr=0.41
python scripts/stage3_final_fusion.py --folds 0,1,2,3,4

# 5) 多尺度 TTA 升级（Stage 5，零重训；核心脚本已入库 stage5_final_battle/）
python stage5_final_battle/step2_global_mstta.py --mode fold2 --fold 2 --views 4
python stage5_final_battle/step2_global_mstta.py --mode extend --views 4

# 6) 单元测试
pytest tests/ -q
~~~

> 全 5 折可交给流水线串行执行：`python scripts/stage3_fold_pipeline.py --fold 2`（单折）；守护进程 `scripts/stage3_autocontinue_watcher.py --run` 会自动按折续跑 2→3→4。

### 8.6 Stage 5 全自动流水线

`stage5_final_battle/` 是最后一次训练的无人值守流水线。复现最终 **0.96734** 的核心脚本（`common.py`、`step2_global_mstta.py`）已入库；编排/训练脚本、日志、看板与运行产物仍为本地资产。流水线**严格串行**执行四步：

~~~bash
python stage5_final_battle/run_battle.py --stages 1,2,3,4 --epochs 10 --folds 2,0,1,3,4
~~~

| 步骤 | 内容 | 门控 / 产物 |
|---|---|---|
| Step 1 | 现有 4 折 OOF 上做 Linear / Logit / Noisy-OR / Max-Boost 与固定阈值 / Platt 逐图期望阈值 / 滞后生长的 4 折 LOFO 搜索 | 净增 ≥ +0.0005 且 ≥3/4 折正向才导出；否则保留基线 |
| Step 2 | Global1024 补 `1024+1280` 双尺度 + 4-flip TTA，零重训（[核心脚本](../stage5_final_battle/step2_global_mstta.py)） | Fold 2 净增 ≥ +0.0008 才扩展 5 折与测试集 |
| Step 3 | ConvNeXt-Base + 高分辨率 FPN（纯 3 通道、官方对齐损失、EMA、BF16、grad ckpt、2× 难图加权） | Fold 2 epoch-5 早筛 <0.88 即止损；三模 Fold 2 净增 ≥ +0.0020 且 large 退化 <0.001 才跑满 5 折 |
| 兜底 | Global 热启 1280 官方损失微调（6 epoch，lr=2e-5，梯度累积） | Fold 2 净增 ≥ +0.0015 才跑满 5 折 |
| Step 4 | 全量 3 范式 4 折 LOFO 集成 + 5 项健康度校验 | 本地 `outputs/sub_stage5_FINAL.csv`（未入库） + [最终提交指南](FINAL_SUBMISSION_GUIDE.md) |

### 8.7 工程护栏

- **路径与随机性**：所有入口最先设置 `HF_ENDPOINT=https://hf-mirror.com`；DataLoader 的 `worker_init_fn` / `collate_fn` 均为模块顶层可 pickle 函数，种子按 `(base_seed, epoch, worker_id)` 独立派生。
- **显存/内存**：全程单进程串行，禁止并发训练/推理；每阶段结束 `gc.collect()` + `torch.cuda.empty_cache()`；BF16 + gradient checkpointing 实测峰值约 4.7 GB。
- **边界样本**：9 张全前景 GT 与若干空 GT 图在所有损失、采样、指标、后处理中均按 `metrics_and_loss.py` 约定处理，无任何非空断言。

### 8.8 本地产物清单（未入库）

| 路径 | 内容 | 入库 |
|---|---|---|
| `outputs/` | OOF/测试概率缓存、阶段报告、提交 CSV（`sub_stage5_FINAL.csv` 等） | 否 |
| `stage5_final_battle/` | 编排/训练脚本、日志、看板、本地验收表（核心推理脚本已入库） | 否 |
| `stage4_098_sprint/` | Stage 4 实验产物（伪标签、集成概率） | 否 |
| `AIGC Detection Dataset 2026/` | 原始竞赛数据（5000 train / 500 test） | 否 |
| `pretrained/` | TruFor 官方权重 | 否 |
| `checkpoints/` | 训练检查点 | 否 |

> 上述路径在文档中一律以行内代码标注，不提供可点击链接，避免 GitHub 上出现死链。唯一权威折划分为 `splits/folds_phash5.csv`（pHash 5 折 × 1000）；早期未分组切分已弃用且不入库。

---

## 9. 关键设计决策（为什么这样做）

1. **`splits/folds_phash5.csv` 防泄漏切分**：同源派生图整簇分配，杜绝近重复泄漏。实测 OOF 0.96324 对 LB 0.96318，误差 6e-5。
2. **族 A 用 7 通道而非 3 通道**：4 个手工色度/高通通道抓 JPEG 色度下采样与高频能量异常；首层新增通道权重置零，保证预训练特征在 step 0 不被破坏。
3. **族 B 保持原生 1:1**：不做缩放，保留噪声残差，这是与族 A 去相关的物理基础（OOF 像素相关仅 r=0.9529）。
4. **族层面解耦融合，而非折间混排**：等权混排会把 TruFor 有效权重稀释到 `0.40 × (2/5) = 16%`，LB 反而掉到 0.95413。
5. **阈值必须略高于权重（thr=0.41 > w=0.40）**：数学上等价于一个「隐式软门控」——TruFor 只做助推不做主导，避免阈值附近的判决抖动。
6. **所有后处理/门控方案一律过嵌套 CV 门控**：76 组形态学后处理、OR 门控、软门控、Logit 融合全部未通过，因此**不导出提交**——这是本仓库「负结果也可信」的纪律。

---

## 10. 仓库体积与隐私边界

- **不纳入 Git**：`outputs/`、`checkpoints/`、`pretrained/`、数据集目录、模型权重（`*.pt`/`*.pth`/`*.ckpt`/`*.safetensors`/`*.onnx`）、概率缓存（`*.npy`/`*.npz`/`*.h5`）、压缩包、日志（`*.log`）、提交 CSV（`sub_*.csv`）、凭据（`.env`/`kaggle.json` 等）。完整规则见 [`.gitignore`](../.gitignore)。
- **纳入 Git**：核心源代码、`splits/folds_phash5.csv`、`requirements.txt`、`README.md`、`docs/`（含 `docs/raw_reports/` 的 27 份原始报告），以及复现 Stage 5 MS-TTA 的 `stage5_final_battle/common.py` 与 `stage5_final_battle/step2_global_mstta.py`；其余 `stage5_final_battle/` 产物、`outputs/`、`stage4_098_sprint/` 为本地资产。
- 若需重新生成提交文件，运行 §8.5/§8.6 的融合脚本；`sub_*.csv` 约 5.7 MB/份，属大体积产物，不入库。

---

## 11. 引用与致谢

- 主干：HuggingFace **SegFormer-B4 / MiT-B4**（`nvidia/mit-b4`）、**TruFor**（含 Noiseprint++ 噪声指纹）。
- 第三范式：**ConvNeXt-Base**（`convnext_base.fb_in22k_ft_in1k_384`，timm / ImageNet-22k 预训练）。
- TruFor 官方源码以 vendored 形式存放于 `third_party/TruFor/`，遵循其原始 LICENSE（见同目录 `LICENSE.txt`、`LICENSE_CMX.txt`）。
