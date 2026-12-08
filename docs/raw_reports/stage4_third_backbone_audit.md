# Stage 4 第三异构主干可行性审计（Global1024 v2，只读）

- 审计时间：2026-12-08 12:36–13:05（Asia/Shanghai）
- 审计方式：纯只读（源码 / 日志 / 检查点 / 报告 / 缓存目录），未启动任何 GPU 任务、未训练/推理、未改动任何历史文件、未生成 ZIP/CSV
- 背景：Stage 3 scripts/stage3_fold_pipeline.py --fold 2 正在训练（GPU 占用约 11.97 GB / 16.31 GB，利用率 100%）
- 本报告唯一写入文件：outputs/phase5_v2/stage4_third_backbone_audit.md
- 证据优先级：检查点/日志实测 > 脚本常量 > 历史报告 > 文档估算 > 本文外推（外推均标注"推断"）

---

## 0. 结论速览

| 问题 | 结论 |
|---|---|
| Global1024 v2 是什么 | SegFormer-B4（MiT-B4，HF nvidia/mit-b4，ImageNet-1k 监督预训练）+ 1 通道分割头；输入 **7 通道 = RGB 3 + 手工 Chroma 4**；1024×1024；64.0 M 参数 |
| 训练成本 | **4 h 22 m ± 8 min / 折**（15 epoch，4000 图/折，实测日志墙钟）；显存峰值 **10.84 GB 量级（实测探针）** |
| 五折成绩 | Global 单模全 5000 OOF **0.95479**（thr 0.38，Dice 0.96744）；与 TruFor v2 融合（仅 folds 0-1）**0.96324** |
| 推荐第三主干 | **首选 DINOv2 ViT-B/14（自监督纯 ViT，timm vit_base_patch14_dinov2.lvd142m，896 输入，7 通道）**；**备选 ConvNeXt-Base FPN（本地已缓存权重，1024，7 通道）** |
| 2 折（Fold 0-1）耗时 | DINOv2-B/14 @896：**约 15–19 h**（含 P0 探针、2 次推理、OOF 融合评估）；ConvNeXt-B @1024：**约 7.5–9.0 h** |
| 建议做法 | **先做 Fold 0 单折 + 硬门禁**（≤10 h），通过再投 Fold 1；若剩余 GPU <10 h 或权重下载失败，退 ConvNeXt-B 保底 |
| 优先级 | Stage 3 五折融合（已验证的结构性增益）> 第三主干 Fold 0 门禁 > Fold 1 > 其他 |

---

## 1. Global1024 v2 精确配置

### 1.1 主干架构（代码取证）

| 项 | 精确值 | 证据来源 |
|---|---|---|
| 训练脚本 | train_global1024_v2.py（91 行，自包含 Dataset / Model / main） | 文件本身 |
| 主干类型 | HuggingFace **SegFormer-B4 = MiT-B4 编码器 + SegFormer 1 通道 MLP 解码头** | train.py:129-169（class SegformerB4）；train_global1024_v2.py:50 |
| 预训练权重 | **nvidia/mit-b4**（ImageNet-1k 监督预训练；候选还含 nvidia/segformer-b4-finetuned-ade-512-512，实际加载前者） | 训练日志 "[model] loaded SegFormer weights from nvidia/mit-b4"（_global1024_f0b.log）；HF 本地缓存 models--nvidia--mit-b4 |
| 加载细节 | 编码器权重加载成功；**解码头 decode_head.* 与 classifier.* 为随机初始化**（LOAD REPORT：MISSING / UNEXPECTED） | 同上日志 LOAD REPORT |
| 总参数量 | **64,007,874（≈64.0 M）**，fp32，state_dict 930 个 key，256.03 MB | CPU 载入 global1024_seg/fold1/best.pt 统计（实测） |
| 编码器 / 解码头 | 60,855,232（60.86 M）/ 3,152,642（3.15 M） | 同上按 key 前缀统计（实测） |
| 第一层 stem | Conv2d(7→64, k=7, s=4, p=3)，**7 通道**（原 3 通道，新增 4 通道补零） | 检查点 key base.net.segformer.stages.0.patch_embeddings.proj.weight shape (64,7,7,7)（实测）；改造代码 train_global1024_v2.py:51-56 |
| 梯度检查点 | 编码器 + 解码头全程开启（gradient_checkpointing_enable） | train_global1024_v2.py:57 |
| 上采样 | 输出 logits 双线性插值回输入尺寸 | train_global1024_v2.py:60 |

> 结论：**不是"双主干"，也不是"RGB+噪声特征"**。Global1024 v2 只用一个 MiT-B4，输入是 RGB 与**手工设计的 Chroma 伪影图**（非 Noiseprint/SRM 噪声残差；噪声残差是 TruFor 的职责）。

### 1.2 输入通道构成（1024×1024×7）

| 通道 | 内容 | 生成方式 | 归一化 | 证据 |
|---|---|---|---|---|
| 0-2 | RGB（BGR→RGB） | 原图等比缩放长边到 1024、居中、反射填充 | ImageNet mean/std [.485,.456,.406]/[.229,.224,.225] | train_global1024_v2.py:13,16-21,41-42 |
| 3 | c420：4:2:0 半分辨率色度上采样后的残差均值（abs(CrCb − up(CrCb/2)) 的均值，5×5 高斯） | precompute_global_chroma_maps.py:33-37,47 | 整图 max 归一化到 uint8，读入后 /127.5−1 → [−1,1] | 同上 + train_global1024_v2.py:43 |
| 4 | hfstd：Cr/Cb 拉普拉斯高通后 15×15 局部标准差 | precompute_global_chroma_maps.py:38-43,48 | 同上 | 同上 |
| 5 | ch3：对 hfstd 做 3×3 膨胀（保峰）+ 最近邻上采样 | precompute_global_chroma_maps.py:49-51 | 同上 | 同上 |
| 6 | z8：高通能量的鲁棒 z-score（median/IQR 裁剪到 [−4,10]，映射到 0-255） | precompute_global_chroma_maps.py:44-46,52 | 同上 | 同上 |

- **拼接方式**：np.concatenate([rgb.transpose(2,0,1), fore.transpose(2,0,1)], axis=0)（先 RGB 后 Chroma，通道维拼接）——train_global1024_v2.py:44。
- **初始化策略**：加载 3 通道预训练权重后，new.weight[:, :3] = conv.weight，新增 4 通道权重**置零**，bias 复制——train_global1024_v2.py:53-55。即预训练特征在第 0 步完全保持，Chroma 分支从零学起。
- **分辨率**：训练与推理均 1024×1024；Chroma 缓存已离线固定为 1024² PNG（5500 张，10.70 GB，8 进程 683 s，见 _chroma_precompute2.log）。
- **几何处理**：fit_image 等比缩放 + 居中 + BORDER_REFLECT_101 填充；mask 用最近邻；推理时用同一 box 裁回并 resize 到原图 H×W（infer_global1024_v2.py:12-17,30-33）。
- **无噪声/频域残差通道、无 EXIF/元数据通道**。

### 1.3 Loss 组成与权重（losses/metric_aligned.py + 构造参数）

| 分项 | 权重 | 参数 | 生效范围 | 证据 |
|---|---|---|---|---|
| BCEWithLogits（逐像素 mean） | **0.4** | pos_weight = 1.0 | 全程 15 epoch | train_global1024_v2.py:73；metric_aligned.py:82-84,128 |
| Tversky（逐图等权，仅含前景图参与均值） | **0.6** | α=0.45, β=0.55, smooth=1.0 | 全程 | train_global1024_v2.py:73；metric_aligned.py:86-109,129 |
| Lovász-Hinge（逐图） | **0.25** | lovasz_start_epoch=5 | **第 6–15 epoch**（0-based ep≥5） | train_global1024_v2.py:73-75；metric_aligned.py:131-141 |
| reduction | sample（逐图等权，避免空 patch 梯度震荡） | — | — | train_global1024_v2.py:73 |

### 1.4 数据增强

| 增强 | 概率/方式 | 说明 |
|---|---|---|
| 水平翻转 | 0.5 | RGB / GT / Chroma 同步 |
| 垂直翻转 | 0.5 | 同步 |
| 90 度随机旋转 | k ∈ {0,1,2,3} 均匀 | 同步 |

- **无**随机裁剪、缩放抖动、颜色抖动、MixUp/CutMix、模糊/压缩增强。
- 随机数种子为 random.Random(seed + i*1009)（train_global1024_v2.py:36），因此**同一张图每个 epoch 的增强固定**（不是每 epoch 重采样），增强多样性有限。
- 划分：splits/folds_phash5.csv（5×1000，实测分组计数一致），每折训练 4000、验证 1000；测试集 500。**无空 GT**。

### 1.5 训练超参

| 项 | 值 | 证据 |
|---|---|---|
| epoch | 15 | train_global1024_v2.py:65 默认；日志 ep1..ep15 |
| batch / 梯度累积 | 2 / 8（等效 batch 16） | 同上 |
| 优化器 | AdamW（betas 默认），lr **1e-4**，weight_decay **1e-2**（全参数同组，无 differential LR） | train_global1024_v2.py:72 |
| 调度器 / warmup / EMA | **无**（恒定 lr；无 cosine、无 EMA、无 early stop） | 脚本无 scheduler/EMA 代码 |
| 精度 | bf16 autocast（torch.amp.autocast('cuda', bfloat16)） | train_global1024_v2.py:78 |
| 梯度裁剪 | 1.0 | train_global1024_v2.py:82 |
| seed | 42（torch / numpy） | train_global1024_v2.py:66 |
| DataLoader | num_workers=4, pin_memory, shuffle, drop_last | train_global1024_v2.py:70 |
| 每 epoch 步数 | 2000 micro-batch / 250 optimizer step；共 3750 opt step | 4000/2=2000，2000/8=250（推算，与日志 step 计数一致） |
| 保存策略 | 每 epoch 存 last.pt，训练结束把最后权重存为 best.pt | train_global1024_v2.py:85-88 |

> **审计发现（重要）**：best.pt 并不是"验证集最优"，而是**第 15 epoch 的最后权重**；训练过程**不做验证、不做模型选择**。复用 v2 管线时必须保持一致（不要引入 early stop，否则不可比）。

### 1.6 单折训练耗时 / 吞吐 / 显存（实测）

| 项 | 值 | 类型 | 证据 |
|---|---|---|---|
| 单折训练墙钟 | Fold1 **4 h 21 m 54 s**；Fold2 4 h 23 m 20 s；Fold3 4 h 22 m 00 s；Fold4 4 h 18 m 26 s；Fold0（重跑）4 h 36 m 04 s | **实测** | 日志文件 CreationTime→LastWriteTime |
| 典型单折 | **≈4 h 22 m**（17.5 min/epoch） | 实测 | 同上 |
| 吞吐 | ≈0.262 s/图，≈0.524 s/micro-step（batch 2） | 实测推算 | 60,000 图训练 / 15,660 s |
| 显存峰值 | **10.8376**（日志原文 "peak 10.83756288"；口径未注明，量级 10.8 GB / 11.6 GiB） | **实测探针** | _mem_global.log（2026-12-05 17:38，Global7 构建 + 单步后打印） |
| 显存参考 | 同仓库文档对 1024/batch2/梯度检查点估 ~6.7 GB（3 通道、RGB-only 口径）；建议按 **11–12 GB** 预留 | 文档估算 vs 实测差异 | docs/PHASE3_CANDIDATES.md 显存表；train.py:351-356 |
| 单折初始化+加载 | ≈40–60 s（加载 HF 权重、构建 64 M 模型） | 推断（日志文件长度与首个 step 位置估算） | _global1024_f1.log |

> 说明：日志无逐 epoch 时间戳，耗时由"日志创建时间→最后一次写入时间"得到；不含数据缓存预生成（Chroma 缓存为一次性 683 s）。fold0 首次尝试（_global1024_f0.log，17:44:58–17:47:23）因 libpng 读图失败崩溃，额外浪费 ~2.5 min。

### 1.7 推理与 OOF 评估协议（实测）

| 项 | 值 | 证据 |
|---|---|---|
| 推理脚本 | scripts/infer_global1024_v2.py | 文件 |
| TTA | **8 视角：rot90 k∈{0,1,2,3} × 水平翻转与否**，逆变换后取均值 | infer_global1024_v2.py:22-29 |
| 输出 | 每个 ID 一张 float16 .npy，**还原到原图 H×W**；OOF 写 global1024_seg/fold{k}/oof/，测试写 test_prob_cache/v2_global1024_seg_f{k}/ | infer_global1024_v2.py:34-51 |
| OOF 推理耗时 | 1000 张 **755 s**（0.755 s/图） | _global1024_f1_infer.log（实测） |
| 测试推理耗时 | 500 张 **379 s**（0.758 s/图） | 同上（实测） |
| 单折推理墙钟 | **≈21–23 min**（含加载 + 阈值搜索） | f1 21m52s / f2 23m05s / f3 22m00s / f4 20m56s（实测） |
| 阈值搜索 | 101 bin 上遍历 0.10–0.90（步长 0.05），取 official_score 最大 | infer_global1024_v2.py:52-62 |
| 指标 | official_score = 0.7*IoU + 0.3*Recall（逐图均值） | metrics_and_loss.py:4,73-106 |
| 缓存完整性 | 5 折 OOF 各 1000 npy、5 折测试各 500 npy（实测计数） | outputs/... |

### 1.8 五折结果（权威报告：outputs/phase5_v2/oof_full5000_report.md）

| fold | n | best thr | official_score |
|---|---:|---:|---:|
| 0 | 1000 | 0.37 | 0.95758 |
| 1 | 1000 | 0.40 | 0.95317 |
| 2 | 1000 | 0.34 | 0.95282 |
| 3 | 1000 | 0.46 | 0.95388 |
| 4 | 1000 | 0.36 | 0.95851 |
| **合并 5000** | 5000 | **0.38** | **0.95479**（Dice 0.96744 / IoU 0.94545 / Recall 0.97660） |

- 五折分桶（合并 OOF，thr=0.38）：tiny<1% **0.89931**（837 张，最弱桶），small 0.95441，medium 0.97269，large 0.97652 → **提升空间集中在 tiny/small 桶**。
- 与 TruFor v2 的融合（仅 folds 0-1 有 TruFor OOF）：**w_trufor=0.40, thr=0.41 → 0.96324**（fold0 0.96490 / fold1 0.96159），相对 Global 单模两折最优（0.95758 / 0.95317，均值 0.9554）约 **+0.008**。
- 证据缺口：**Fold0 的 oof_metrics.json 不存在**（目录内仅 oof/ + best.pt + last.pt），fold0 分数取自 oof_full5000_report.md 与 summary_5fold.md；fold0 的推理日志也未保存（只有 _infer_global1024_v2b.log）。

### 1.9 其他审计发现（复用前须知）

| # | 发现 | 影响 |
|---|---|---|
| 1 | 训练脚本硬编码 device='cuda'、OUTBASE；推理脚本硬编码 CUDA_VISIBLE_DEVICES="0" 与 ROOT | 复用必须复制新脚本，勿直接改原文件 |
| 2 | 解码头随机初始化、编码器预训练 | 换主干时同样只需加载编码器 |
| 3 | best.pt = last.pt（最后一轮），无验证选择 | 新主干沿用同一协议才可比 |
| 4 | Chroma 缓存 5500 张 / 10.70 GB 已在本地 | 新主干若也用 7 通道可直接复用，省 683 s |
| 5 | fold0 首次运行因 Chroma PNG 缺失/损坏崩溃（libpng error: Read Error → f is None） | 开跑前必须校验缓存完整性（当前 5500/5500 完整） |
| 6 | 无 val loader、无 val 指标落盘 | 无法做"训练中挑选"，只能训完再推理评分 |
| 7 | 8 视角 TTA 由 rot90 4 个角度 × 翻转 2 种组成，无重复视角 | 无需改 |

---

## 2. 第三异构主干建议（Stage 3 结束后 15–20 h GPU 窗口）

### 2.1 现实约束（实测）

| 约束 | 现状 | 证据 |
|---|---|---|
| GPU | RTX 5060 Ti，**16,311 MiB**；当前 Stage3 已占 **11,970 MiB / 100%** | nvidia-smi（实测） |
| 空闲显存 | 仅 ~4.1 GB → **必须等 Stage3 完全退出**再开训 | 同上 |
| 磁盘 | D: 剩余 **331 GB**（5 折 Global1024 检查点 ~1.28 GB + 概率缓存） | Get-PSDrive（实测） |
| HuggingFace 直连 | **TCP 443 超时**（历史日志多次 WinError 10060/10061） | 实测 + _global1024_f1.log 等 |
| 镜像可达 | hf-mirror.com OK、modelscope.cn OK、download.pytorch.org OK、github.com OK、pypi.org OK | 实测 TCP 443 |
| 本地已缓存预训练 | nvidia/mit-b4、nvidia/segformer-b4-finetuned-ade-512-512、timm convnext_base.fb_in22k_ft_in1k_384；pretrained/ 仅 TruFor 权重 | HF/timm 缓存目录（实测） |
| 软件版本 | torch 2.8.0+cu128 / torchvision 0.23.0+cu128 / transformers **5.26.0** / timm 1.0.31 / smp 0.6.0 | 实测 |
| 既有"第三族"教训 | 旧 ConvNeXt-B、SegFormer-B 缓存用 splits/folds.csv 训练，与 folds_phash5 每折仅 ~172/1000 ID 重合；直接融合 w≥0.10 反而 **−0.002~−0.018** | today_cpu_exp_report.md §3.1/§3.5b（CPU 实测） |

### 2.2 候选对比（推荐 2 个 + 1 个降级选项）

| 候选 | 权重来源 / 是否需下载 | 参数量 | 原生 patch / 建议输入 | 7 通道改造 | 显存预估 | 单折训练预估 | 2 折全流程预估 | 预期 OOF 像素 r vs Global1024 | 异构性理由 | 结论 |
|---|---|---|---:|---|---:|---:|---:|---:|---|---|
| **DINOv2 ViT-B/14** | timm vit_base_patch14_dinov2.lvd142m；HF 镜像（~330 MB），**必须预下载** | ~86 M | 14 / **896**（64×64 token）或 1008（72×72） | patch_embed.proj：Conv2d(3,768,14,14) → 7 通道，复制 RGB、新增置零 | 9–12 GB（推断） | 6.5–8 h（推断，FLOPs≈1.5× Global1024） | **15–19 h** | **0.87–0.92**（推断） | **自监督（无标签）、纯全局注意力、无层级金字塔**；与监督式 MiT 误差模式差异最大 | **首选** |
| DINOv2 ViT-S/14（降级） | timm vit_small_patch14_dinov2.lvd142m（~90 MB） | ~22 M | 14 / 1008 | 同上 | 4–6 GB（推断） | 2.5–3.5 h | 6–7.5 h | 0.87–0.92（推断） | 同上，容量小 | 时间 <10 h 时的降级 |
| **ConvNeXt-Base FPN** | timm convnext_base.fb_in22k_ft_in1k_384，**本地已缓存**；代码 train.py 已有 ConvNextFPN | ~89 M（+FPN） | 32 / 1024 | smp 首层 conv 3→7，复制 RGB、新增置零；encoder_weights=True 需先按 3 通道构建再换层 | 6–8 GB（768 实测 5.1 GB，推断 1024 更高） | 3.0–3.5 h | **7.5–9.0 h** | **0.95–0.96**（旧划分实测 OOF **0.9581**、测试集 0.8718） | CNN 局部纹理归纳偏置，与 Transformer 异构 | **备选/保底**（集成风险最低，但相关性高、增益存疑） |

不推荐：再训一个 SegFormer/MiT（同族，旧划分实测 r=0.9644，最差）；再训 TruFor/Noiseprint（已是第二主干）；RGB-only 768 输入（信息量低于 Global1024 且旧划分错位）；Swin-B/ViT-B16（下载 + 时间不划算，相关性预计仍 0.94–0.96）。

### 2.3 为什么首选 DINOv2 而不是 ConvNeXt

1. **异构维度更多**：MiT-B4 是"卷积式重叠 patch embedding + 层级高效注意力 + ImageNet-1k 监督"；DINOv2 是"14×14 无重叠 patch + 12 层全局注意力 + 自监督（无标签）"，预训练目标与感受野都不同，理论上误差去相关（r 更低）优于再上一个 CNN/同族 Transformer。
2. **代价可接受**：896 输入下 FLOPs ≈1.5× Global1024，训练 6.5–8 h/折，2 折 15–19 h（含推理与融合评估），落在 15–20 h 窗口内（需严格门禁 + 探针校准）。
3. **风险可控**：timm 路线不依赖 transformers 5.26 的新 API；权重可从 hf-mirror 预下载；失败则立即退 ConvNeXt-B（本地权重、8 h 内完成 2 折）。

> 相关性预期依据：跨族实测 OOF r = TruFor 0.9529、ConvNeXt 0.9581、SegFormer 0.9644；Global1024+TruFor 在 r=0.953 时仍贡献约 +0.008，说明"r 高≠无用"，关键在 tiny 桶是否互补。DINOv2 预计 r 低于 0.95，但**能否转化为融合增益必须用 Fold 0 门禁验证**。

### 2.4 时间预算（以 DINOv2-B/14 @896 为主选）

| 阶段 | 内容 | 预估小时 |
|---|---|---:|
| P0 | 权重预下载/离线校验、7 通道改造、CPU smoke、单 batch 显存/step 探针（20 step） | 0.5–1.0 |
| P1 | Fold 0 训练 15 epoch（4000 图） | 6.5–8.0 |
| P2 | Fold 0 OOF(1000) + 测试(500) 8 视角 TTA 推理 | 0.5–0.7 |
| P3 | Fold 0 门禁评估（预注册 w=0.15 / thr=0.41 + 小网格） | 0.2–0.3 |
| **小计（到门禁）** | | **7.7–10.0** |
| P4 | Fold 1 训练（仅当门禁通过） | 6.5–8.0 |
| P5 | Fold 1 推理 | 0.5–0.7 |
| P6 | 2 折嵌套融合 + 报告 | 0.5–0.8 |
| **合计（2 折）** | | **15.2–19.5**（门禁不过则在 P3 止损，总投入 ≤10 h） |

- **决策规则**：P0 探针实测 step 时间若使 "2×(训练 + 0.8 h 推理) + 0.6 h" > 剩余 GPU × 0.85，则把输入降到 **784（56×56 token，≈5 h/折）**，或直接改用 ConvNeXt-B 方案。
- ConvNeXt-B 方案：P0 0.5 h + 2×(3.0–3.5 h 训练 + 0.35 h 推理) + 0.6 h 融合 ≈ **7.5–9.0 h**。
- 若剩余 <10 h：只做 Fold 0 单折（任一主干），不出"2 折验证"结论，只保留可行性证据。

### 2.5 门禁规则（防止把调参噪声当增益）

- 基线：fold0 Global1024+TruFor 在预注册参数（w=0.40, thr=0.41）下 **0.96490**。
- 预注册第三主干融合：p = 0.85*(0.6*g + 0.4*t) + 0.15*new（w_new=0.15），thr=0.41；**不先看最优网格**。
- 通过条件（Fold 0，1000 图，单折噪声约 ±0.003）：固定参数 Δ ≥ **+0.002**，且最优小网格（w_new∈{0,0.1,0.2,0.3} × thr∈{0.38..0.44}）Δ ≥ +0.004，且 tiny/small 桶不退化 >0.005。
- Fold 1 完成后：2 折 honest nested CV（在 fold0 选 w/thr、fold1 验证）增益 ≥ **+0.0003** 且两折同向，才允许写"建议采纳"，否则明确写"负结果"。
- 评估复用现有流式直方图（101/201/1000 bin），**不要**把 5000 张 1024² 概率图全部载入内存（Stage 2 已用流式，648 s 完成 5000 图）。

### 2.6 必须避开的坑（按风险排序）

| # | 坑 | 具体表现 / 证据 | 规避 |
|---|---|---|---|
| 1 | **划分错位** | 旧 ConvNeXt/SegFormer 缓存 OOF 来自 splits/folds.csv，与 folds_phash5 每折仅 ~172/1000 ID 重合；直接融合会得出错误负结论（今日实验已踩） | 新主干训练/推理一律用 splits/folds_phash5.csv；校验每折 OOF npy 数量=1000 且 ID 与 CSV 一致 |
| 2 | **输入通道数不匹配** | smp/timm 的 3 通道 stem 直接喂 7 通道会 shape 报错或静默丢通道；Global1024 正确做法是"复制 RGB 权重 + 新增通道置零" | 手工替换首层 conv/patch_embed；**不要**用 in_channels=7 + encoder_weights=True（smp 因权重形状不匹配失败） |
| 3 | **patch 整除 / 分辨率** | DINOv2/14 的 1024 不是 14 的整数倍（73.14），强行走 1024 会插值位置编码或取整造成几何错位；Swin 还要求 /32 | ViT/14 用 **896（64×64）或 1008（72×72）**；Swin 用 1024（/32 可整除） |
| 4 | **HF 不可达** | 实测直连 443 超时；历史日志 WinError 10060/10061 多次 | 预下载：HF_ENDPOINT=https://hf-mirror.com，然后 HF_HUB_OFFLINE=1 加载；提前 timm.create_model(..., pretrained=True) 冒烟成功后再排训练；失败退本地 ConvNeXt |
| 5 | **显存** | Stage3 占 11.97 GB；Global1024 峰值 10.84 GB；ViT-B/14@896 预计更高（9–12 GB），16 GB 卡只剩 ~4 GB 余量 | 等 Stage3 完全退出；先跑 1-batch 峰值探针；OOM 时 batch 1 + accum 16、或 896→784；训练时关浏览器/桌面 GPU 加速 |
| 6 | **覆盖历史产物** | 严禁改动 outputs/phase5_v2/global1024_seg/*、test_prob_cache/*、splits/*.csv、sub_v2_*.csv、任何 ZIP | 新目录：outputs/phase5_v2/{backbone}_seg/fold{k}、outputs/test_prob_cache/v2_{backbone}_f{k}；先 Test-Path 确认不存在 |
| 7 | **推理脚本硬编码** | infer_global1024_v2.py 固定 CUDA_VISIBLE_DEVICES="0"、ROOT、OUT/TC 由 --fold 推出 | 复制成新脚本；显式 $env:CUDA_VISIBLE_DEVICES="0"；输出路径参数化 |
| 8 | **原图尺寸还原** | 融合在原始 H×W 上按阈值二值化；若 OOF npy 停在 1024² 会与 GT 错位 | 复用 prep/predict 的 box 裁回 + resize 到原图，保存 float16 native npy |
| 9 | **best.pt 语义** | Global1024 的 best.pt = 第 15 epoch（无验证选择） | 新主干同协议；不要引入 early stop/EMA，否则不可比 |
| 10 | **增强实现细节** | 现有 v2 增强按 seed+i*1009 固定，且无裁剪/颜色增强 | 直接复用同款增强保持可比；不要加 mosaic/cutmix |
| 11 | **数据缓存** | fold0 曾因 Chroma PNG 缺失/损坏崩溃；缓存 10.70 GB | 开跑前 5500 PNG 计数校验 + 随机抽 20 张 cv2.imread 非空 |
| 12 | **融合口径** | 阈值在 w+0.01 附近有"悬崖"（今日报告：0.005 步长内跳 +0.0034），只用粗网格会误判 | 复用 201/1000 bin 精确直方图；报告 in-sample 与 nested 两个数；预注册 w/thr |
| 13 | **时间 / 排期** | 单折 4.3–4.6 h，别在 15–20 h 里排 3 折；DINOv2 2 折接近窗口上限 | 严格按 §2.4 门禁；P0 探针校准；留 ≥2 h 缓冲 |
| 14 | **用户约束** | 严禁生成 ZIP、不得改历史 CSV/权重/缓存、不得在 Stage3 运行期间占 GPU | 只新增本报告与训练输出目录 |

---

## 3. 结论与优先级

1. **先做完 Stage 3 五折融合，这是唯一已被验证的结构性增益**（folds 0-1 融合 0.96324 vs Global 单模两折约 0.9554，≈+0.008；五折 TruFor OOF 齐后可复算 5 折融合）。第三主干不应抢占本轮 GPU 窗口的第一优先级。
2. **第三主干值得做，但必须"单折门禁"而非"直接铺 2 折"**：
   - 首选 **DINOv2 ViT-B/14 @896 + 7 通道**：Fold 0 训练 + 推理 + 门禁 ≈ **7.7–10 h**；门禁通过再投 Fold 1（+7–9 h），合计 **15–19 h**，落在 15–20 h 窗口内但无冗余，必须用 P0 探针校准并在超时降级到 784。
   - 备选 **ConvNeXt-Base FPN @1024 + 7 通道**（本地权重、代码已有）：2 折全流程 **7.5–9 h**，集成风险最低；但相关性高（OOF r≈0.958），预期融合增益小，定位为"时间不足/下载失败"的保底。
   - 若剩余 GPU **<10 h**：只做单折可行性（优先 DINOv2-S/14 或 ConvNeXt-B 单折），不出 2 折增益结论。
3. **不做**：同族 SegFormer/MiT 重训、TruFor 复刻、RGB-only@768、任何会改动历史 CSV/权重/缓存或生成 ZIP 的操作。
4. **最终判据**：只有 2 折 honest nested 融合增益 ≥ +0.0003 且两折同向，才建议把第三主干写进下一版提交；否则保留"负结果"，避免用 in-sample 调参收益冒领增益。

---

## 附：证据来源清单

| 文件 | 用途 | 关键位置 |
|---|---|---|
| train_global1024_v2.py | 训练全流程、7 通道、Loss、超参、增强 | 全文（91 行） |
| scripts/precompute_global_chroma_maps.py | 4 通道 Chroma 定义 | L33-53 |
| scripts/infer_global1024_v2.py | 8 视角 TTA、native 还原、阈值搜索 | L12-62 |
| train.py | SegFormerB4 / ConvNextFPN 定义、显存与梯度检查点注释 | L129-169、L181-226、L351-356 |
| losses/metric_aligned.py | Loss 数学定义 | 全文 |
| metrics_and_loss.py | official_score 定义 | L4、L73-106 |
| _global1024_f0.log / f0b / f1 / f2 / f3 / f4 | 训练日志、崩溃原因、每折 15 epoch | f0 崩溃；f1 尾部 ep15 done |
| _global1024_f1_infer.log | 推理耗时（1000→755 s，500→379 s）、OOF 分数 | 全文 |
| _mem_global.log | 显存峰值 10.83756288 | 尾行 |
| _chroma_precompute2.log | Chroma 缓存 5500 张 / 683 s | 全文 |
| outputs/phase5_v2/oof_full5000_report.md | 五折 OOF、融合网格、分桶 | §1-§3、§6 |
| outputs/phase5_v2/5fold_fusion_summary.json | 5 折融合阈值/面积 | 全文 |
| outputs/phase5_v2/summary_5fold.md | 5 折分数与提交摘要 | 全文 |
| outputs/phase5_v2/global1024_seg/fold{1..4}/oof_metrics.json | 各折 best_thr/score | 全文 |
| outputs/phase5_v2/global1024_seg/fold1/best.pt | 参数量 64,007,874、7 通道 stem | CPU 载入统计 |
| docs/PHASE3_CANDIDATES.md | 16 GB 显存安全组合（1024 SegFormer/ConvNeXt） | 显存表 |
| today_cpu_exp_report.md | 异构缓存划分错位、像素相关性、第三族融合负结果 | §3.1/§3.4/§3.5b |
| outputs/phase5_v2/stage3_config_audit.md | Stage 3 现状（对照） | 全文 |
| 环境实测 | GPU / 磁盘 / 网络 / 包版本 | nvidia-smi、TCP 443 探测、import 版本 |
