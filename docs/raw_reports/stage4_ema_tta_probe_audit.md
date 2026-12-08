# Stage 4 EMA / 8-view TTA / overlap 探针审计小结

- 生成时间：2026-12-08（后台训练 scripts/stage3_fold_pipeline.py --fold 2 期间，本次未启动任何推理/训练、未改动任何历史权重/CSV/缓存/目录）
- 任务：team task-1（任务2：Stage4 EMA/TTA 单折速测脚本预写与 best.pt EMA 只读校验）
- 执行者：task2-ema
- 工作区：D:\projects\AIGC_Detection_Project

## 0. 结论速览

1. EMA 校验：fold0/fold1 的 best.pt 顶层字段为 model / ema / best_score / best_epoch / crop_size / patch_train。ema 是普通 state_dict（不是 EMA 对象/优化器状态），952 个张量、dtype 与 key 顺序与 model 完全一致，不存在 num_updates / step / decay 等元数据；已在 CPU 上对 fold0 做 load_state_dict(strict=True) 实测，missing=[]、unexpected=[]，可直接 model.load_state_dict(ck['ema'])。
2. 现有 OOF 用的是 ck['model']（见 scripts/infer_trufor_v2_fold.py 第 30 行），EMA 从未参与过推理评估，因此本探针的 A 组权重消融有实际意义。
3. 新脚本 scripts/stage4_probe_ema_tta_f0.py 已就位：py_compile PASS；--list-ablations 正常；--dry-run PASS（13 项路径/配置校验 + 3 项 D4 自检）。dry-run 期间未 import torch（实测 TORCH_LOADED=False、TORCH_CUDA_LOADED=False），未读图片、未推理。
4. 预计耗时（fold0 单折三组消融）：乐观 4.30 h / 悲观 7.81 h（按 fold0、fold1 历史 4-view OOF 实测跨度标定）；扩展到 5 折：乐观 21.05 h / 悲观 38.21 h。建议明天先只跑 fold0 探针，再决定是否全 5 折。
5. 8-view D4 TTA 逆变换正确性：8 视角 apply->invert roundtrip 误差 0；4-view 子集与旧脚本手写 none/hflip/rot180/vflip 逐元素 0 差异；用“恒等预测 + 真实 Gaussian 滑窗”做端到端验证，4-view 误差 0、8-view 误差 1.19e-7（float32 舍入量级）。

## 1. EMA 权重只读校验（CPU，未使用 GPU）

### 1.1 校验方法

所有命令均带 $env:CUDA_VISIBLE_DEVICES='' ，脚本内先 os.environ['CUDA_VISIBLE_DEVICES']=''、线程数=1、进程优先级 BELOW_NORMAL(0x4000)，再用 torch.load(map_location='cpu', weights_only=False) 只读键名/结构，读后 del + gc。没有加载任何模型权重到 GPU，也没有做图片推理。

检查脚本（临时证据，保留在 _stage4_probe/ 下）：

    outputs/phase5_v2/_stage4_probe/_inspect_ckpt.py       # 结构/键名/dtype/EMA vs model 差异
    outputs/phase5_v2/_stage4_probe/_verify_ema_strict.py  # strict=True 真实加载 + CPU 前向 smoke

运行方式：

    $env:CUDA_VISIBLE_DEVICES=''
    & 'D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe' outputs/phase5_v2/_stage4_probe/_inspect_ckpt.py outputs/phase5_v2/trufor_v2_1to1/fold0/best.pt outputs/phase5_v2/trufor_v2_1to1/fold1/best.pt

### 1.2 fold0 / fold1 best.pt 结构

| 项目 | fold0/best.pt | fold1/best.pt |
|---|---|---|
| 文件大小 | 550,197,189 B (0.51 GB) | 550,197,189 B (0.51 GB) |
| 顶层类型 | dict | dict |
| 顶层字段 | model, ema, best_score, best_epoch, crop_size, patch_train | 同左 |
| model | 952 张量 / 262.09 MB / float32+int64 | 952 / 262.09 MB / float32+int64 |
| ema | 952 张量 / 262.09 MB / float32+int64 | 952 / 262.09 MB / float32+int64 |
| best_score | 0.938602425799427 | 0.9341465324590166 |
| best_epoch | 15 | 25 |
| crop_size | 640 | 640 |
| patch_train | True | True |
| 非有限值张量数 | 0 | 0 |
| 元数据 num_updates/step/decay | 无 | 无 |

结论：ema 不是“包装对象”，就是 dict[str, Tensor]；key 前缀统一为 net.*（952 个，全部以 net. 开头）；没有任何 EMA 计数器/衰减系数元数据，衰减系数是训练脚本里写死的 0.999。

### 1.3 ema 与 model 的差异（说明二者不是同一份权重）

- keys 集合相同：True；key 顺序完全相同：True；shape 不一致数：0；dtype 不一致数：0。
- 抽样大张量的 |ema-model| 均值：fold0 约 1.2e-4 ~ 2.4e-4（相对差 2.2% ~ 3.9%）；fold1 约 1.8e-5 ~ 3.7e-5（相对差 0.3% ~ 0.6%）。二者没有任何张量完全相等（exact_equal=0）。
- 这符合 EMA(decay=0.999) 的预期：EMA 权重与逐步更新后的 raw 权重有系统性小差异，fold1 在更长训练后趋同更明显。

### 1.4 能否直接 model.load_state_dict(ck['ema']) —— 实测通过

用 models/iml_pretrained.py 的 TruForIML（device='cpu'）构造真实模型后：

    [ema] plain dict: dict | n = 952
    [model] state_dict n = 952
    [keys] ema==model_state_dict: True | order: True
    [load_state_dict(strict=True)] OK missing=[] unexpected=[]
    [smoke] forward_prob(cpu zeros 64x64) -> (1, 1, 64, 64) finite: True mean=0.163122
    [done] CPU-only strict load verified, no CUDA touched

结论：可以 strict=True 直接加载；推理侧只需要把 scripts/infer_trufor_v2_fold.py 第 30 行的 ck['model'] 换成 ck['ema']（新脚本按权重实例分别加载，不改旧脚本）。

### 1.5 训练脚本中的 EMA 机制（train_iml_native.py）

- 初始化（第 138 行）：ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}，即普通 state_dict 的 float 拷贝。
- 更新（第 62-68 行、第 167 行）：每个 optimizer step 后 ema_update(ema_state, model, 0.999)：浮点张量做 mul_(0.999).add_(新权重, alpha=0.001)，非浮点 buffer（如 num_batches_tracked）直接 clone。没有 num_updates、没有 warmup 式动态 decay。
- 保存（第 176-181 行）：best.pt = {model, ema, best_score, best_epoch, crop_size, patch_train}；last.pt 同样含 model+ema。metrics.json 只有 best_score/best_epoch/crop_size/epochs。
- best 选择（第 171-179 行）：validate_subset 用的是 raw model（model.eval() 后直接 predict_native），不是 EMA；即 best.pt 中的 ema 是该 best step 时的 EMA 影子权重，但“best”是按 raw 模型选出来的。这一点在解读 A 组结果时需要注意（EMA 可能更好也可能更差，必须实测）。

## 2. 推理函数复用与 8-view 逆变换正确性

### 2.1 记录的可复用函数签名

| 函数/常量 | 位置 | 签名/说明 |
|---|---|---|
| TruForIML(weights_path=None, device='cpu') | models/iml_pretrained.py | 模型容器；官方 TruFor 权重 + 自定义头 |
| TruForIML.predict_native(rgb, tile_size=512, overlap=0.25, batch_size=2) | models/iml_pretrained.py | 1:1 Gaussian 滑窗，输入 uint8 RGB HWC，返回 float32 (H,W) 概率 |
| sliding_window_predict(predict_fn, image, tile_size=768, overlap=0.25, batch_size=4) | inference/sliding_window.py | 通用滑窗 + Gaussian 融合，反射 padding，任意 H/W |
| tta(model, rgb, tile, views=4) | scripts/infer_trufor_v2_fold.py | 4-view: none/hflip/rot180/vflip，tile=640、overlap=0.33、batch=2 |
| 融合/直方图口径 | scripts/stage3_fold_pipeline.py | p=0.40*TruFor+0.60*Global、thr=0.41、official_score=mean(0.7*IoU+0.3*Recall) |
| rle_decode(rle_str, shape, width=None) | metrics_and_loss.py | GT 解码 |

新脚本没有另写模型：直接 import TruForIML 并调用 predict_native；tta_d4 只是把 infer_trufor_v2_fold.py 的 tta() 从 4 视角推广到完整 D4 的 8 视角（并在文件内注释说明复制来源）。

### 2.2 8-view D4 TTA 视角与逆变换

- 正变换：对图像先 np.rot90(img, k)（k=0..3），可选再水平翻转（flip）；共 8 个视角，与 scripts/infer_global1024_v2.py 已验证的 torch 版 (rot90 k -> flip -> 预测 -> 逆 flip -> rot90 -k) 顺序一致。
- 逆变换：先逆水平翻转 p[:, ::-1]，再 np.rot90(p, -k)；逐视角逆变换后按 np.mean(..., axis=0) 回平均。
- 4-view 子集取 k∈{0,2}、flip∈{False,True}，恰好等于旧脚本的 none / hflip / rot180 / vflip，且顺序一致。

### 2.3 dry-run 内的 D4 自检（不读图、不加载模型）

    [D4 自检] ok=True
     - d4_roundtrip_all_8_views      ok=True  max_abs_diff=0.0
     - 4view_matches_legacy_ops      ok=True  none/hflip/rot180/vflip 最大差均为 0.0
     - identity_predict_sliding_window_tta ok=True  4view=0.0, 8view=1.19e-07

其中第 3 项用“恒等预测”（tile 预测值 = 该 tile 第 0 通道/255）走真实的 inference/sliding_window.py 滑窗 + 8 视角正逆变换：只要逆变换朝向或滑窗拼接有错，结果就会与原图对不上；实测 8-view 平均后与原图第 0 通道/255 的最大差仅 1.19e-7（float32 舍入），证明逆变换与滑窗拼接正确。

## 3. 新脚本设计（scripts/stage4_probe_ema_tta_f0.py）

### 3.1 三组消融

| 组 | 消融内容 | 变体 |
|---|---|---|
| A_weight | 权重：4-view、overlap 0.33 | A1_model = ck['model']；A2_ema = ck['ema']；A3_mix = 两者概率 50/50 平均 |
| B_tta | TTA：base 权重、overlap 0.33 | B1_4view；B2_8view（完整 D4 8 视角逆变换后平均） |
| C_overlap | 重叠：base 权重、4-view | C1_ov33；C2_ov50 |

- base_weight 默认 ema（可用 --base-weight model/mix 复跑 B/C）。
- 唯一前向组件（默认 4 个）：model_4v_ov33、ema_4v_ov33、ema_8v_ov33、ema_4v_ov50。每张图每个组件只前向一次，A3 的 50/50 平均与 B/C 的基线复用已有组件结果，避免重复推理。
- 每张图在内存中完成：TruFor 概率 -> 与 Global1024 OOF 融合（0.40/0.60）-> 单图 1001-bin float64 直方图 -> thr=0.41 逐图 official_score -> 累加统计并丢弃概率图（默认 --save-prob none，不落盘）。

### 3.2 指标与面积桶

- official_score = mean_i(0.7*IoU_i + 0.3*Recall_i)，阈值固定 thr=0.41（任务要求），bin 410 起算。
- 直方图：概率 float64，idx=clip(floor(p*1000),0,1000)，np.bincount（1001 bins），完全不用 cv2.calcHist，规避 8-bit 直方图上限/溢出；阈值量化误差 <=0.001，真实运行还会抽样做“直方图 vs 精确逐像素”校验并写入报告。
- 面积桶：lt1（GT 面积占比 <1%）、1to5（[1%,5%)）、5to20、gt20、all；报告对 A/B/C 每组的基线变体给出 Δ<1%、Δ1-5% 等桶变化。

### 3.3 输出与断点续跑（只写新目录/新文件）

- 最终报告（新文件）：outputs/phase5_v2/stage4_probe_ema_tta_f0_report.json 与 .md（fold>0 时文件名带 fold 后缀）。
- 临时文件（只写新目录）：outputs/phase5_v2/_stage4_probe/fold{F}/checkpoint.npz、run_state.json；开启 --save-prob 时概率图写到 _stage4_probe/fold{F}/cache/。
- checkpoint 记录已处理 ID、每个组件的耗时/图片数/tile 数、统计数组；支持断点续跑，配置哈希不一致会拒绝恢复而不是覆盖。
- 不修改任何历史 CSV / 权重 / 缓存 / 目录；不生成 ZIP。

### 3.4 安全与环境

- --dry-run 与 --list-ablations 强制 CPU、完全不 import torch；真实运行 --device auto 在外部显式 CUDA_VISIBLE_DEVICES='' 时也走 CPU，只有训练结束后显式 --device cuda（或环境未显式置空）才用 GPU。
- 启动即设 BELOW_NORMAL(0x4000) 优先级、OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1。
- 真实运行需要同时加载 model 与 ema 两个权重实例（RTX 5060 Ti 16GB 推理期足够；训练期间严禁运行）。

## 4. 本次实际执行的检查与 dry-run 输出摘要

### 4.1 py_compile

    & 'D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe' -m py_compile 'scripts/stage4_probe_ema_tta_f0.py'
    py_compile exit=0

### 4.2 --list-ablations

正常输出三组消融、baseline、7 个变体与 4 个唯一前向组件（见 3.1）。

### 4.3 --dry-run（PASS）

13 项路径/配置校验全部 OK：ROOT、split_csv、train_csv、fold0 n=1000、best.pt(0.51GB)、global1024 fold0 oof 存在且 1000/1000、train images、三个模块、probe/report 父目录。随后 D4 自检 PASS（见 2.3）。

耗时估算（基于历史 4-view / overlap 0.33 / tile 640 单折 OOF 实测）：

| 组件 | 乐观（fold0 标定） | 悲观（fold1 标定） |
|---|---:|---:|
| model_4v_ov33 | 2850 s (0.79 h) | 5175 s (1.44 h) |
| ema_4v_ov33 | 2850 s (0.79 h) | 5175 s (1.44 h) |
| ema_8v_ov33 | 5700 s (1.58 h) | 10349 s (2.87 h) |
| ema_4v_ov50 | 4091 s (1.14 h) | 7428 s (2.06 h) |
| fold0 合计 | 15491 s = 4.30 h | 28127 s = 7.81 h |

tile 统计：fold0 n=1000，tiles(overlap0.33)=19619，tiles(overlap0.50)=28163，ratio=1.435（与按图像尺寸逐张计算一致；fold0 图像 559~4056 px，中位 1512x1600）。

dry-run 计划已写入 outputs/phase5_v2/_stage4_probe/dry_run_plan.json。

### 4.4 非推理逻辑自测（额外，不涉及模型/图片）

为降低明天真实运行的风险，另在 CPU 上做了纯 numpy 逻辑自测（脚本 _selftest_probe_logic.py，结果在 _selftest_ckpt/）：

- 直方图 vs 精确逐像素指标：max|Δscore|=0.00000、max|ΔIoU|=0.00000（随机图）。
- checkpoint 保存/恢复往返：processed_ids 与统计数组完全一致。
- build_report 用合成数据完整构建成功（三组消融、耗时/5 折外推、JSON 序列化）。

## 5. 5 折扩展耗时预估

每折重复同样 4 个组件，按各自 tile 数缩放（同一 tile 吞吐假设）：

| fold | 预计小时（fold0 标定） |
|---|---:|
| 0 | 4.30 |
| 1 | 4.01 |
| 2 | 4.21 |
| 3 | 4.18 |
| 4 | 4.35 |
| 合计（5 折） | 21.05 h（悲观 38.21 h） |

5 折总 tile：overlap0.33 共 95880、overlap0.50 共 138078。说明与风险：

- 标定来源：outputs/phase5_v2/trufor_v2_1to1/fold0/oof 首末 .npy 的 mtime 跨度 2850.0 s（2026-12-06 14:33:49 -> 15:21:19）、fold1 为 5174.6 s（2026-12-07 03:46:58 -> 05:13:12）。fold1 明显更慢，可能当时与其他任务并行，故作为悲观上界。
- 8-view 理论耗时是 4-view 的 2 倍；overlap0.50 的 tile 数约为 0.33 的 1.435 倍；这两项是主要增量。
- 若只做决策，建议明天先跑 fold0 的 4.30 h 量级探针，得到 A/B/C 结论后再决定是否用 21 h 做全 5 折；全 5 折也可以按 fold 分批跑，脚本支持 --fold 与断点续跑。
- 真实运行时脚本会用实测的 seconds/(tile*view) 重新外推 5 折，并在报告 timing.five_fold_probe 中给出；上述数字是 dry-run 先验估计。

## 6. 明天一键运行方式

前置：确认 5 折训练全部结束、GPU 空闲（今天严禁运行）。

    cd D:\projects\AIGC_Detection_Project
    $env:PYTHONIOENCODING='utf-8'
    # 1) 先看清单（不推理）
    & 'D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe' scripts/stage4_probe_ema_tta_f0.py --list-ablations
    # 2) 再 dry-run（不推理）
    & 'D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe' scripts/stage4_probe_ema_tta_f0.py --dry-run
    # 3) 真实运行 fold0 三组消融（GPU）
    & 'D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe' scripts/stage4_probe_ema_tta_f0.py --fold 0 --device cuda --base-weight ema
    # 可选：需要保存概率图供后续阈值/融合搜索时（约 6.4GB/组件·折，只写 _stage4_probe/）
    & 'D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe' scripts/stage4_probe_ema_tta_f0.py --fold 0 --device cuda --save-prob trufor
    # 可选：扩展到 5 折（每折写自己的报告，fold0 写固定文件名）
    0..4 | ForEach-Object { & 'D:\software\scoop\apps\miniconda3\current\envs\aigc_seg\python.exe' scripts/stage4_probe_ema_tta_f0.py --fold $_ --device cuda --base-weight ema }

中断后重新执行同一条命令即可从 checkpoint 续跑；若改了 base-weight/tile 等配置，脚本会因配置哈希不一致而拒绝恢复（可加 --fresh 从头开始）。

## 7. 风险与注意事项

1. 今天严禁真实运行：后台仍在训练 fold2；本审计期间未启动任何 GPU 任务、未杀/重启进程、未修改历史权重/CSV/缓存、未生成 ZIP。
2. 显存：真实运行会同时加载 ck['model'] 与 ck['ema'] 两个权重实例（约 2x262MB 参数 + 激活），建议训练结束、显存清空后运行；如遇 OOM 可先跑 --base-weight model（少一个 8-view/50 组件），或按组件拆分运行。
3. 概率图默认不落盘；--save-prob trufor 约 4 个组件 x6.4GB≈25.7GB、--save-prob all 约 4 组件 + 7 个融合变体 ≈70GB，需自行确认磁盘（当前 D 盘剩余约 331GB）。
4. 阈值量化：thr=0.41 在 1001-bin 直方图中从 bin410 起算，边界误差 <=0.001；真实运行会抽样做直方图 vs 精确逐像素校验并写入报告 checks.hist_vs_exact。主指标口径与 stage3_fold_pipeline.py 的 0.40/0.60 + thr0.41 一致，但 stage3 旧实现是 201 档直方图（阈值近似 0.408），本探针升级为 1001 档，数值可能有极小差异，报告以本脚本口径为准。
5. B/C 组默认 base_weight=ema；如果 A 组显示 raw model 明显更好，应改用 --base-weight model 复跑 B/C，否则 B/C 的基线会与 A 组最优不一致。
6. 参考量级：outputs/phase5_v2/fusion_summary_0to1.json 中 raw model OOF 在 w=0.40/thr≈0.40 下 fold0 融合分约 0.95945（不同阈值/直方图实现，仅作量级参考，不作为本探针基线）。

## 8. 本次写作用域与产物清单

只新建/修改了任务允许的路径：

| 路径 | 说明 |
|---|---|
| scripts/stage4_probe_ema_tta_f0.py | 新建，Stage4 探针脚本（约 1200 行） |
| outputs/phase5_v2/stage4_ema_tta_probe_audit.md | 新建，本审计小结 |
| outputs/phase5_v2/_stage4_probe/dry_run_plan.json | dry-run 计划与估值 |
| outputs/phase5_v2/_stage4_probe/_inspect_ckpt.py | EMA 结构只读检查脚本（临时证据） |
| outputs/phase5_v2/_stage4_probe/_verify_ema_strict.py | EMA strict load 验证脚本（临时证据） |
| outputs/phase5_v2/_stage4_probe/_selftest_probe_logic.py | 非推理逻辑自测脚本（临时证据） |
| outputs/phase5_v2/_stage4_probe/_selftest_ckpt/ | 自测 checkpoint 与合成报告（临时） |

另外 py_compile 在 scripts/__pycache__/ 下生成了 stage4_probe_ema_tta_f0.cpython-311.pyc（解释器缓存，非项目产物）。除此之外未改动任何其他文件（历史 CSV/权重/OOF 缓存/报告均只读）。
