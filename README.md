# AIGC Detection 2026 · AI 编辑区域分割

面向「AIGC 生成/编辑图像区域检测」竞赛的端到端分割方案仓库。任务是对图像中被生成式模型编辑的区域输出**同尺寸二值掩码**，官方指标为 `0.7·IoU + 0.3·Recall`（逐图计算后等权平均）。

**核心思路**：不堆叠同族模型，而是刻意构造两个**误差机理互补**的模型族——族 A 用整图 1024² 全局感受野 + 手工色度/高通伪影特征，族 B 用原生 1:1 分辨率 + Noiseprint++ 噪声残差——再在**模型族层面**做解耦融合。

---

## 📌 组员写报告快速入口

> **如果你只是来写报告，不需要看代码，请直接从这里开始：**

**按顺序读这三份就够了：**

| 顺序 | 入口 | 用途 |
|---|---|---|
| **①** | **[`docs/JOURNEY.md`](docs/JOURNEY.md)** | **思路与实验演进复盘**。从任务剖析到七个关键决策，讲清每一步「为什么这么做、结果如何、踩了什么坑」，含稀释破案、隐式软门控机理、两起评估 Bug 排雷 |
| **②** | **[`docs/REPORT_GUIDE.md`](docs/REPORT_GUIDE.md)** | **报告写作速查手册**。按 `Method / Experimental Setup / Main Results / Ablation & Negative Results / Error Analysis` 五段组织，表格可直接粘贴，数字逐条标出处 |
| **③** | **[`docs/raw_reports/`](docs/raw_reports/)** | **权威报告原件**（27 份，只读副本）。**所有数字以此为准** |

补充资料：[`docs/PHASE3_CANDIDATES.md`](docs/PHASE3_CANDIDATES.md)（早期选型与 16 GB 显存预算） · [`docs/ROUND2_PLAYBOOK.md`](docs/ROUND2_PLAYBOOK.md)（第二轮作战手册） · [`PLAN.md`](PLAN.md)（总体计划） · [`docs/raw_reports/README.md`](docs/raw_reports/README.md)（原件索引与阅读顺序）

报告章节速查（对应 `REPORT_GUIDE.md`）：
[一、Method 方法](docs/REPORT_GUIDE.md) · [二、Experimental Setup 实验设置](docs/REPORT_GUIDE.md) · [三、Main Results 主结果](docs/REPORT_GUIDE.md) · [四、Ablation & Negative Results 消融与负结果](docs/REPORT_GUIDE.md) · [五、Error Analysis 误差分析](docs/REPORT_GUIDE.md) · [六、待补填占位符](docs/REPORT_GUIDE.md)

---

## 📊 最终核心指标速览

| 项目 | 数值 | 说明 |
|---|---:|---|
| **最终 LB** | **0.96414** | 5 折 Global1024 + 2 折 TruFor v2 解耦融合（`0.40·TruFor + 0.60·Global`，thr=0.41） |
| 2 折校准 OOF | 0.96324 | 与 LB 0.96318 仅差 **6e-5**，证明 phash 切分无泄漏 |
| Global1024 单模五折 OOF | 0.95479 | thr=0.38，Dice 0.96744 / IoU 0.94545 / Recall 0.97660 |
| TruFor v2 单模 | 0.90585 (F0) / 0.92293 (F1) | 单模弱，但融合净增益 +0.0085 |
| 最弱面积桶 | `<1%`：0.89931（单模）→ **0.92274**（融合） | 极小目标是全场瓶颈，也是最大增益来源（+0.0234） |
| v1 旧主干基线 | ConvNeXt-B 0.831 / SegFormer-B4 0.842 | 未做 phash 对齐切分，仅作历史对照 |

> 完整演进链路、七大决策与踩坑复盘见 [`docs/JOURNEY.md`](docs/JOURNEY.md)；分桶表与全部负结果见 [`docs/REPORT_GUIDE.md`](docs/REPORT_GUIDE.md) 第三、四章。

---

## 🗂 仓库目录导航

```
.
├── docs/
│   ├── JOURNEY.md               # ⭐ ① 思路与实验演进复盘（先看这个）
│   ├── REPORT_GUIDE.md          # ⭐ ② 报告写作速查（五段式，表格可直接贴）
│   └── raw_reports/             # ⭐ ③ 权威报告原件（27 份 md/json，只读副本）
│
├── train_global1024_v2.py       # 族 A：Global1024（SegFormer-B4 + 7 通道）训练
├── train_iml_native.py          # 族 B：TruFor v2 原生 1:1 训练
├── train.py                     # v1 旧主干训练（ConvNeXt-B / SegFormer-B4，历史基线）
├── infer_and_submit.py          # v1 旧管线：OOF 阈值/融合搜索 + 提交 CSV 生成
├── dataset.py                   # 数据集、RLE 解码、图像增强
├── metrics_and_loss.py          # 官方指标 + 损失 + 后处理算子 + 列优先 RLE 编解码
├── requirements.txt             # 精简依赖清单（不含本地路径，可直接 pip install -r）
│
├── splits/
│   └── folds_phash5.csv         # ⭐ 唯一权威切分：pHash 分组防泄漏 5 折 × 1000
│
├── scripts/                     # 全部实验脚本（按阶段分组，见下表）
│
├── datasets/                    # 原生 1:1 patch 数据集（边缘/前景采样）
├── models/                      # TruForIML 容器、辅助分类头
├── losses/                      # MetricAlignedSegLoss（BCE + Tversky + Lovász）
├── inference/                   # 通用 1:1 Gaussian 滑窗推理
├── postprocess/                 # no-empty 先验后处理算子
├── tests/                       # 6 个单元测试（指标/损失/切窗/后处理/流水线）
└── third_party/TruFor/          # vendored TruFor 官方源码（仅 .py/.yaml，不含权重/压缩包）
```

### `scripts/` 分类说明（一句话/个）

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

---

## 🚀 复现运行

### 0) 环境

```bash
conda create -y -n aigc_seg python=3.11
conda activate aigc_seg
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> `torch 2.8.0+cu128` 是 RTX 5060 Ti（Blackwell sm_120 / BF16）所需版本。完整固定版本见 `requirements.txt`（与 `aigc_seg` 环境 `pip freeze` 逐项一致）。

### 1) 数据放置

将竞赛数据解压为以下结构（**数据本身不进 Git**，见 `.gitignore`）：

```
AIGC Detection Dataset 2026/
├── train/            # 5000 张无损 WebP
├── test/             # 500 张
├── train.csv         # ID, annotation(RLE), height, width
├── test.csv
└── sample_submission.csv
```

### 2) 族 A：Global1024 训练 + 推理（单折）

```bash
# 首次需先生成 4 通道色度/高通缓存（CPU，约 10.7 GB，耗时 ~11 min）
python scripts/precompute_global_chroma_maps.py

# 逐折训练（15 epoch，batch 2 × accum 8，BF16；单折约 4h22m）
python train_global1024_v2.py --fold 0 --size 1024 --batch 2 --accum 8 --epochs 15

# 8 视角 TTA 推理 → OOF/测试概率缓存
python scripts/infer_global1024_v2.py --fold 0
```

### 3) 族 B：TruFor v2 训练 + 推理（单折）

```bash
# 25 epoch，crop 640，原生 1:1，Noiseprint++ 前 2 epoch 冻结
python train_iml_native.py --fold 0 --crop_size 640 --epochs 25 --batch_size 2 \
    --grad_accum 8 --patches_per_image 1 \
    --split_csv splits/folds_phash5.csv \
    --output_dir outputs/phase5_v2/trufor_v2_1to1/fold0

# 4 视角 TTA + 640 滑窗推理
python scripts/infer_trufor_v2_fold.py --fold 0
```

> 全 5 折可交给流水线串行执行：`python scripts/stage3_fold_pipeline.py --fold 2`（单折）；守护进程 `scripts/stage3_autocontinue_watcher.py --run` 会自动按折续跑 2→3→4。

### 4) 全量 OOF 评估与分桶

```bash
python scripts/stage2_full_oof.py        # 生成 outputs/phase5_v2/oof_full5000_report.{md,json}
```

### 5) 族解耦融合与提交

```bash
python scripts/stage1_decoupled.py       # 0.40·mean(TruFor) + 0.60·mean(Global)，thr=0.41
python scripts/stage3_final_fusion.py --folds 0,1,2,3,4
```

### 6) 单元测试

```bash
pytest tests/ -q
```

---

## 📐 关键设计决策（为什么这样做）

1. **`folds_phash5` 防泄漏切分**：同源派生图整簇分配，杜绝近重复泄漏。实测 OOF 0.96324 对 LB 0.96318，误差 6e-5。
2. **族 A 用 7 通道而非 3 通道**：4 个手工色度/高通通道抓 JPEG 色度下采样与高频能量异常；首层新增通道权重置零，保证预训练特征在 step 0 不被破坏。
3. **族 B 保持原生 1:1**：不做缩放，保留噪声残差，这是与族 A 去相关的物理基础（OOF 像素相关仅 r=0.9529）。
4. **族层面解耦融合，而非折间混排**：等权混排会把 TruFor 有效权重稀释到 `0.40 × (2/5) = 16%`，LB 反而掉到 0.95413。
5. **阈值必须略高于权重（thr=0.41 > w=0.40）**：数学上等价于一个「隐式软门控」——TruFor 只做助推不做主导，避免阈值附近的判决抖动。
6. **所有后处理/门控方案一律过 2 折嵌套 CV 门控**：76 组形态学后处理、OR 门控、软门控、Logit 融合全部未通过，因此**不导出提交**——这是本仓库「负结果也可信」的纪律。

---

## 🔒 仓库体积与隐私边界

- **不纳入 Git**：`outputs/`、`checkpoints/`、`pretrained/`、数据集目录、模型权重（`*.pt`/`*.pth`/`*.ckpt`/`*.safetensors`/`*.onnx`）、概率缓存（`*.npy`/`*.npz`/`*.h5`）、压缩包、日志（`*.log`）、提交 CSV（`sub_*.csv`）、凭据（`.env`/`kaggle.json` 等）。完整规则见 [`.gitignore`](.gitignore)。
- **纳入 Git**：核心源代码、`splits/folds_phash5.csv`、`requirements.txt`、`README.md`、`docs/`。
- 若需重新生成提交文件，运行 §5 的融合脚本；`sub_*.csv` 约 5.7 MB/份，属大体积产物，不入库。

---

## 📄 引用与致谢

- 主干：HuggingFace **SegFormer-B4 / MiT-B4**（`nvidia/mit-b4`）、**TruFor**（含 Noiseprint++ 噪声指纹）。
- TruFor 官方源码以 vendored 形式存放于 `third_party/TruFor/`，遵循其原始 LICENSE（见同目录 `LICENSE.txt`、`LICENSE_CMX.txt`）。
