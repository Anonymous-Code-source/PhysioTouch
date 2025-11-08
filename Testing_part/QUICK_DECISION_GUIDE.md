# Stage-2b Phase-2 决策速查表

## 🚀 3 分钟快速决策

### 步骤 1: 查看测试结果

```bash
cat Testing_part/results/retrieval_metrics.txt | grep "Avg Recall@1"
```

记下 **Avg Recall@1** 的值: ______%

---

### 步骤 2: 对照决策表

| Avg Recall@1 | 决策 | 说明 | 下一步 |
|--------------|------|------|--------|
| **≥ 90%** | ✅ **优秀，无需 Phase-2** | 域不变性已经很好，Phase-2 提升有限 | 直接使用 Phase-1 模型 |
| **85-90%** | ⚠️ **良好，Phase-2 可选** | 性能不错，Phase-2 可能 +2-5% | 根据需求决定 |
| **80-85%** | ⚠️ **良好，Phase-2 可选** | 基本达标，Phase-2 可能 +5-8% | 推荐进行 Phase-2 |
| **70-80%** | 📈 **可接受，建议 Phase-2** | 有提升空间，Phase-2 预期 +8-15% | **应该进行 Phase-2** |
| **< 70%** | 🚨 **需改进，必须 Phase-2** | 域不变性较弱，需要改进 | **必须进行 Phase-2** |

---

### 步骤 3: 执行决策

#### 情况 A: 无需 Phase-2 (Recall@1 ≥ 90%)

✅ **Phase-1 训练成功！**

**行动**:
```bash
# 1. 保存模型
cp log/stage2b_phase1/best.pth log/stage2b_final.pth

# 2. 记录结果
cp -r Testing_part/results Testing_part/results_phase1_final
```

**原因**: 当前性能已经优秀，Phase-2 带来的提升有限（预期 +2-5%），不值得额外的训练时间。

---

#### 情况 B: Phase-2 可选 (Recall@1 = 80-90%)

⚠️ **Phase-1 良好，可选择性优化**

**决策辅助**:

查看更多指标：
```bash
cat Testing_part/results/retrieval_metrics.txt | grep -A 5 "Average"
cat Testing_part/results/clustering_metrics.txt
```

**如果满足以下条件，建议进行 Phase-2**:
- [ ] 有明确的性能目标（如 Recall@1 > 90%）
- [ ] Recall@5 < 95%
- [ ] Silhouette Score < 0.45
- [ ] 有充足的训练时间（~5-8小时）

**如果满足以下条件，可以跳过 Phase-2**:
- [ ] 只是研究/探索性质
- [ ] 时间紧张
- [ ] Recall@5 ≥ 97%
- [ ] Silhouette Score ≥ 0.48

**进行 Phase-2**:
```bash
bash scripts/train_stage2b_phase2.sh
```

**跳过 Phase-2**:
```bash
cp log/stage2b_phase1/best.pth log/stage2b_final.pth
```

---

#### 情况 C: 建议 Phase-2 (Recall@1 = 70-80%)

📈 **应该进行 Phase-2 优化**

**行动**:
```bash
# 启动 Phase-2 训练
bash scripts/train_stage2b_phase2.sh
```

**预期提升**: +8-15% Recall@1

**训练时间**: 约 5-8 小时 (50 epochs)

**监控要点**:
- `val_same_contact_sim` 应持续上升
- `val_domain_acc` 应降低到 ~33%

---

#### 情况 D: 必须 Phase-2 (Recall@1 < 70%)

🚨 **需要进行 Phase-2 并诊断问题**

**步骤 1: 检查 Phase-1 训练质量**

```bash
tail -50 log/stage2b_phase1.log
```

查看最后几个 epoch 的指标：

| 指标 | 期望值 | 您的值 | 状态 |
|------|--------|--------|------|
| `val_same_contact_sim` | > 0.65 | ____ | ✅/❌ |
| `val_diff_contact_sim` | < 0.15 | ____ | ✅/❌ |
| `val_domain_acc` | 30-35% | ____ | ✅/❌ |

**如果都符合期望**: Phase-1 收敛正常，但性能不够
- 原因: 可能是数据或 Stage-1 预训练质量问题
- 行动: 仍然进行 Phase-2，使用更强的 InfoMax

**如果不符合期望**: Phase-1 训练有问题
- 行动: 可能需要重新训练 Phase-1
- 建议: 先联系指导老师或查看诊断文档

**步骤 2: 进行 Phase-2 训练**

如果 Phase-1 指标正常：
```bash
# 使用更强的 InfoMax
bash scripts/train_stage2b_phase2.sh
```

修改 `scripts/train_stage2b_phase2.sh` 中的参数：
```bash
--lambda_im_end 0.3  # 从 0.2 改为 0.3，更强的域不变性约束
--epochs 80          # 从 50 改为 80，更长的训练
```

---

## 📊 辅助决策：查看其他指标

如果 Recall@1 在边界值（如 85%），查看以下指标辅助决策：

### Recall@5
```bash
cat Testing_part/results/retrieval_metrics.txt | grep "Avg Recall@5"
```

- **Recall@5 ≥ 97%**: 模型鲁棒性好，Phase-2 可选
- **Recall@5 < 95%**: 模型鲁棒性一般，建议 Phase-2

---

### Silhouette Score
```bash
cat Testing_part/results/clustering_metrics.txt | grep "Silhouette"
```

- **Silhouette ≥ 0.48**: 聚类质量好，Phase-2 可选
- **Silhouette < 0.40**: 聚类质量一般，建议 Phase-2

---

### mAP (Mean Average Precision)
```bash
cat Testing_part/results/retrieval_metrics.txt | grep "Avg mAP"
```

- **mAP ≥ 0.88**: 检索质量好，Phase-2 可选
- **mAP < 0.85**: 检索质量一般，建议 Phase-2

---

## 🎯 预测（基于您的训练指标）

根据 Phase-1 训练日志中的指标：
- `val_same_contact_sim` = 0.7419 ✅
- `val_diff_contact_sim` = 0.0210 ✅
- `val_domain_acc` = 31.09% ✅

**预测测试结果**:
- Avg Recall@1: **85-92%**
- Avg Recall@5: **95-98%**
- Silhouette: **0.45-0.52**

**预期决策**: **Phase-2 很可能是可选的** ⚠️

您的模型质量已经相当好了！🎉

---

## ⚡ 一键命令总结

### 查看关键指标
```bash
echo "=== Avg Recall@1 ===" && \
cat Testing_part/results/retrieval_metrics.txt | grep "Avg Recall@1" && \
echo "" && \
echo "=== Silhouette Score ===" && \
cat Testing_part/results/clustering_metrics.txt | grep "Silhouette" && \
echo "" && \
echo "=== mAP ===" && \
cat Testing_part/results/retrieval_metrics.txt | grep "Avg mAP"
```

### 启动 Phase-2（如果决定进行）
```bash
cd /home/shipeng/PhysioTouch
bash scripts/train_stage2b_phase2.sh
```

### 保存 Phase-1 为最终模型（如果决定不进行 Phase-2）
```bash
cd /home/shipeng/PhysioTouch
cp log/stage2b_phase1/best.pth log/stage2b_final.pth
echo "✅ Phase-1 模型已保存为最终版本"
```

---

## 📚 相关文档

- **详细分析指南**: `Testing_part/RESULTS_ANALYSIS_GUIDE.md`
- **测试套件文档**: `Testing_part/README_TESTING.md`
- **训练参数说明**: `阶段2-b参数说明.md`

---

**快速决策版本**: v1.0  
**创建日期**: 2024-11-08  

**记住**: 这只是一个指导性建议，最终决策应根据您的具体应用场景和需求！

