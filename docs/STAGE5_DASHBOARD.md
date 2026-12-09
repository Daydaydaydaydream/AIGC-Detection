# Stage 5 流水线看板（快照）

> 本页是本地 `stage5_final_battle/dashboard.md` 的归档快照（本地产物，未入库），
> 用于在 GitHub 上复核 Stage 5 各步骤的真实状态。详细日志见本地 `stage5_final_battle/battle.log`。

_快照时间：2026-12-09 23:35（Asia/Shanghai）_

## 流水线状态

| 阶段 | 状态 | 关键指标 | 备注 |
|---|---|---|---|
| Step 1 CPU official-opt | 完成（门控未过） | 基线 0.96203；固定阈值 0.96227；动态阈值 0.95630 | 保留基线，不导出 |
| Step 2 `1024+1280` TTA | 完成并导出 | 4 折 OOF **0.96414** / Public LB **0.96734** | `sub_stage5_FINAL.csv` |
| Step 3 ConvNeXt-Base | 已取消 | Fold 2 ep2 val 0.43442 | 探针中止，无缓存 |
| Step 4 finalize | 完成（双范式） | OOF 0.96414 | 主稿由 Step 2 晋升 |

## 关键状态字段（节选）

| 字段 | 值 |
|---|---|
| `step1.gate` | `false` |
| `step2.fold2_baseline` | 0.96099 |
| `step2.fold2_ms` | 0.96341 |
| `step2.gain` | +0.00242 |
| `step2.oof4_at_041` | 0.96414 |
| `step2.oof4_gain` | +0.00211 |
| `step3.status` | `cancelled_by_user` |
| `step4.official` | 0.96414 |

## 说明

- Step 1 的三种候选（固定阈值 / Platt 逐图动态阈值 / 双阈值滞后生长）均未达到
  “净增 ≥ +0.0005 且 ≥3/4 折正向”的门控，因此未替换提交。
- Step 2 的 Fold 2 净增 **+0.00242**，超过 +0.0008 门控，随后扩展到 5 折 OOF 与测试集。
- Step 3 的 ConvNeXt 探针在首次运行 Epoch 5 仅 **0.62955**（<0.88 早筛线）被止损；
  修正学习率调度后的重跑在 Epoch 2 被手动取消，未产生可用权重与缓存。
- 最终提交与健康度校验见 [Stage 5 最终提交指南](FINAL_SUBMISSION_GUIDE.md)。

---

返回：[项目主页](../README.md) · [完整实验报告](EXPERIMENT_REPORT.md) · [误差审计](AUDIT_20261209_SUMMARY.md)
