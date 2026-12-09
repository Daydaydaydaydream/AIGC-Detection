# Stage 5 最终提交指南与验收表

> 本文是 Stage 5 决战阶段的正式交付说明，所有数字来自仓库内真实日志与报告：
> `stage5_final_battle/step1_results.json`、`stage5_final_battle/step2_oof4.json`、
> `stage5_final_battle/step2_fold2_eval.json`、`stage5_final_battle/finalize_FINAL.json`、
> `stage5_final_battle/battle.log`。上述路径为**本地产物，未入库**。

## 1. 最终双选提交（Kaggle Final）

| 定位 | 提交文件（本地产物，未入库） | Public LB | 4 折 OOF Official | 说明 |
|---|---|---:|---:|---|
| **主稿（推荐）** | `outputs/sub_stage5_FINAL.csv` | **0.96734** | **0.96414** | Global 5 折 `1024+1280` 双尺度 4-flip TTA + TruFor 4 折；较 `g5_t4` **+0.00191** |
| 保守兜底 | `outputs/sub_stage4_m1_g5_t4_raw.csv` | 0.96543 | 0.96203 | `g5_t4`：Global 5 折 (1024) + TruFor 4 折，`0.60G+0.40T @ 0.41` |
| 同配方备份 | `outputs/sub_stage5_step2_global_mstta.csv` | 0.96734（同主稿） | 0.96414 | 与主稿内容一致，仅命名不同 |

## 2. 主线成绩演进

| 版本 | 配置 | 4 折 OOF Official | Public LB | 边际 LB |
|---|---|---:|---:|---:|
| `g5_t2` | Global 5 折 (1024) + TruFor 2 折 | — | 0.96414 | 基线 |
| `g5_t3` | Global 5 折 (1024) + TruFor 3 折 | — | 0.96514 | +0.00100 |
| `g5_t4` | Global 5 折 (1024) + TruFor 4 折 | 0.96203 | 0.96543 | +0.00029 |
| **Stage 5 MS-TTA** | **Global 5 折 (`1024+1280`) + TruFor 4 折** | **0.96414** | **0.96734** | **+0.00191** |

- 4 折 OOF 提升 **+0.00211**，Public LB 兑现 **+0.00191**，OOF→LB 转化率 **90.5%**。
- 相对 `g5_t2` 累计提升 **+0.00320**，Public 排名 **第 7 名**。

## 3. Stage 5 门控与验证记录

### Step 1：CPU 精确官方公式优化（4 折 LOFO）

| 方案 | LOFO Official | 相对基线 | 正向折数 | 结论 |
|---|---:|---:|---:|---|
| 基线 `0.4T+0.6G @ 0.41` | 0.96203 | — | — | 参照 |
| 固定阈值（Linear / Logit / Noisy-OR / Max-Boost 搜索） | 0.96227 | +0.00025 | 2/4 | 未达 +0.0005 门控，REJECT |
| Platt 校准 + 逐图 Expected-Official 动态阈值 | 0.95630 | −0.00573 | 0/4 | REJECT（像素独立性假设失效） |
| 双阈值滞后生长（Hysteresis） | 0.96103 | −0.00100 | 1/4 | REJECT |

> 门控线：净增 ≥ +0.0005 且至少 3/4 折正向。未通过，故不导出新 CSV，保留基线。

### Step 2：`1024+1280` 多尺度 TTA（零重训）

- Fold 2（n=1000）：0.96099 → **0.96341**，净增 **+0.00242**。
- 4 折 OOF（n=4000）：**0.96414**，净增 **+0.00211**；分折为 0.96641 / 0.96371 / 0.96341 / 0.96301。
- Public LB：**0.96734**，净增 **+0.00191**，达到“≥ +0.0008 才扩展”的门控并完成 5 折与测试集缓存。

### Step 3：ConvNeXt-Base + FPN 第三范式（探针止损）

| 尝试 | 配置 | Fold 2 验证 | 结论 |
|---|---|---|---|
| 首次探针 | ConvNeXt-Base + FPN，1024，10 epoch | Epoch 5 official **0.62955** | < 0.88 早筛线，自动止损 |
| 修正 LR 后重跑 | 修正 warmup 为优化器步数，常数 lr=1e-4 | Epoch 2 official **0.43442** | 训练被手动取消，未产生 OOF/测试缓存 |
| 兜底路线 | Global1024 热启 1280 官方损失微调，Fold 2 | official **0.96000** | 低于基线 0.96099 与 MS-TTA 0.96341，未采用 |

> 因此最终提交为**双范式 + MS-TTA**，未包含第三范式；三模门控（+0.0020）未被触发。

## 4. 提交文件健康度校验（5 项）

| 检查 | `sub_stage5_FINAL.csv` | `sub_stage4_m1_g5_t4_raw.csv` |
|---|---|---|
| 文件非空 | 5.677 MB | 5.661 MB |
| 行数 | 501（表头 + 500 行） | 501 |
| ID 顺序与 `test.csv` 一致 | 是 | 是 |
| 空图数量 | 1 | 1 |
| 平均掩码面积 | 0.12508 | 0.12471 |
| 与 `m1_g5_t4` 逐图 Dice | 0.99608 | 1.00000（参照） |

## 5. 复现命令（Step 2 主路径）

> 下列脚本位于本地 `stage5_final_battle/`，**未纳入 Git**；数据集、权重与概率缓存同样为本地资产。

~~~bash
# 1) Fold 2 体检：1024 + 1280 双尺度、4-flip TTA
python stage5_final_battle/step2_global_mstta.py --mode fold2 --fold 2 --views 4

# 2) 门控通过后扩展 5 折 OOF 与测试集缓存，并导出 CSV
python stage5_final_battle/step2_global_mstta.py --mode extend --views 4
~~~

## 6. 风险说明

- Public LB 基于公开测试集；Private LB 未知，双选提交以“主稿 + 保守基线”降低风险。
- 所有选模、门控、阈值搜索均使用完整真实验证折（1000 张/折），未使用训练子集。
- 指标口径统一为 `official = 0.7*IoU + 0.3*Recall`，逐图计算后等权平均。

---

返回：[项目主页](../README.md) · [完整实验报告](EXPERIMENT_REPORT.md) · [Stage 5 看板](STAGE5_DASHBOARD.md) · [误差审计](AUDIT_20261209_SUMMARY.md)
