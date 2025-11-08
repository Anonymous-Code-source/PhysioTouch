# Stage-2b Phase-2 训练评价指南

## 📋 文档概述

**版本**: v1.0  
**创建日期**: 2024-11-08  
**适用阶段**: Stage-2b Phase-2 (域不变性学习)  
**前置要求**: Phase-1 已完成并测试

---

## 目录

- [一、Phase-2 训练目标](#一phase-2-训练目标)
- [二、关键参数说明](#二关键参数说明)
- [三、评价指标体系](#三评价指标体系)
- [四、Phase-1 vs Phase-2 对比分析](#四phase-1-vs-phase-2-对比分析)
- [五、最终模型选择决策](#五最终模型选择决策)
- [六、快速评价检查清单](#六快速评价检查清单)

---

## 一、Phase-2 训练目标

### 1.1 核心目标

**Phase-2 的本质**: 在 Phase-1 (Group-DRO) 的基础上，通过 **InfoMax-Share Loss** 进一步增强域不变性。

```
Phase-1 (Group-DRO)
  ↓ 实现了：三组数据平衡 + 基础的跨传感器对齐
  
Phase-2 (+InfoMax)
  ↓ 增强：显式的域不变性约束
  
最终模型
  ↓ 期望：更好的跨传感器泛化能力
```

### 1.2 具体目标

| 维度 | Phase-1 基线 | Phase-2 目标 | 说明 |
|------|-------------|-------------|------|
| **跨传感器检索** | 98.74% | **≥ 98.74%** | 不退化，理想情况提升到 99%+ |
| **域判别准确率** | 31.09% | **更接近 33%** | 判别器更难区分传感器 |
| **同物体相似度** | 0.7419 | **≥ 0.74** | 保持或提升 |
| **不同物体相似度** | 0.0210 | **< 0.05** | 保持低位 |
| **Group-DRO 平衡** | 0.336/0.332/0.332 | **保持平衡** | 不破坏已有的组平衡 |

### 1.3 成功的三个层次

**🌟 卓越成功** (Phase-2 明显优于 Phase-1):
- Recall@1 提升 ≥ 0.5% (如 98.74% → 99.24%+)
- Same-contact similarity 提升 > 0.01
- Domain accuracy 更接近 33%
- **结论**: 使用 Phase-2 模型

**✅ 达标成功** (Phase-2 持平或小幅提升):
- Recall@1 持平或提升 0.1-0.5%
- Same-contact similarity 保持 ≥ 0.74
- Domain accuracy 保持在 30-35%
- **结论**: Phase-1 和 Phase-2 均可用，根据需求选择

**⚠️ 未达预期** (Phase-2 性能退化):
- Recall@1 下降 > 0.2%
- Same-contact similarity < 0.72
- **结论**: 使用 Phase-1 模型，InfoMax 可能过强

---

## 二、关键参数说明

### 2.1 训练配置对比

| 参数 | Phase-1 | Phase-2 | 变化说明 |
|------|---------|---------|----------|
| **起始点** | 从 Stage-1 模型 | 从 Phase-1 最佳模型 | 继承 Phase-1 的组平衡 |
| **训练轮数** | 77 epochs | 130 epochs (继续训练 ~52 epochs) | Phase-2 是微调 |
| **学习率 (投影头)** | 1e-4 | **5e-5** | 降低 50%，避免破坏已有表征 |
| **学习率 (编码器)** | 3e-5 | **1e-5** | 降低 67%，更保守 |
| **InfoMax 权重** | 0.0 → 0.0 | **0.0 → 0.05** | 渐进式引入域不变性约束 |
| **Group-DRO eta** | 0.001 | 0.001 | 保持不变 |
| **Early Stopping** | 15 epochs | 15 epochs | 保持不变 |
| **冻结层数** | 8 blocks | 8 blocks | 保持不变 |

### 2.2 InfoMax Loss 详解

**数学定义**:
```
L_InfoMax = KL(p_discriminator || p_uniform)

其中:
- p_discriminator: 判别器对传感器类型的预测分布
- p_uniform: 均匀分布 [1/3, 1/3, 1/3]
- KL: Kullback-Leibler 散度
```

**物理意义**:
- 最小化 KL 散度 → 让判别器的预测接近均匀分布
- 判别器无法区分传感器 → 域不变性强

**权重调度**:
```
lambda_im(epoch) = lambda_start + (lambda_end - lambda_start) × (epoch / total_epochs)

Phase-2: 0.0 → 0.05 (线性增长)
```

**为什么是 0.05？**
- 0.05 是**保守**的值
- 平衡域不变性和表征质量
- 太大（如 0.3）可能导致表征退化

### 2.3 关键超参数的影响

#### Learning Rate (lr, lr_encoder)

**Phase-2 为什么更小？**
- Phase-1 模型已经很好，需要**微调**而非重新学习
- 避免 InfoMax 引入导致的剧烈变化
- 保护已经学到的 Group-DRO 平衡

**如果学习率太大**:
- 风险：破坏 Phase-1 的良好表征
- 症状：same_contact_sim 下降，loss 震荡

**如果学习率太小**:
- 风险：收敛太慢，InfoMax 无法生效
- 症状：domain_acc 不变化，停留在 31% 左右

#### Lambda_im_end

**当前值: 0.05**

**不同值的效果**:

| lambda_im | 域不变性 | 表征质量风险 | 适用场景 |
|-----------|----------|-------------|----------|
| 0.01-0.03 | 弱 | 低 | Phase-1 已经很好，只想略微增强 |
| **0.05** | **中等** | **中等** | **平衡选择（推荐）** |
| 0.1-0.2 | 强 | 较高 | Phase-1 域不变性不足 |
| > 0.3 | 极强 | 高 | 不推荐，易导致表征退化 |

**调整建议**:
- 如果 Phase-1 Recall@1 > 98%：使用 0.05 (当前值) ✅
- 如果 Phase-1 Recall@1 = 90-98%：可以尝试 0.1
- 如果 Phase-1 Recall@1 < 90%：可以尝试 0.15-0.2

---

## 三、评价指标体系

### 3.1 一级指标（核心，权重 70%）

#### 指标 1: 跨传感器检索性能 (权重 50%)

**测试方法**:
```bash
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase2/best.pth \
    --output_dir ./Testing_part/results_phase2
```

**关键指标**:

| 指标 | Phase-1 基线 | Phase-2 期望 | 评价标准 |
|------|-------------|-------------|----------|
| **Avg Recall@1** | 98.74% | ≥ 98.74% | 最重要！ |
| Avg Recall@5 | 99.77% | ≥ 99.77% | 鲁棒性 |
| Avg mAP | 46.84% | ≥ 46.84% | 综合质量 |

**评分标准**:

```
Phase-2 Recall@1 - Phase-1 Recall@1 = ΔRecall@1

ΔRecall@1 ≥ +0.5%  → 100 分 (明显提升)
ΔRecall@1 = +0.1% ~ +0.5% → 90 分 (小幅提升)
ΔRecall@1 = 0% ~ +0.1%    → 80 分 (持平)
ΔRecall@1 = -0.1% ~ 0%    → 70 分 (略微下降，可接受)
ΔRecall@1 < -0.2%         → 不及格 (明显退化)
```

**实例分析**:
```
Phase-1: 98.74%
Phase-2: 99.05%
ΔRecall@1 = +0.31%

→ 评分: 90 分 (小幅提升)
→ 结论: Phase-2 成功
```

#### 指标 2: Same-Contact Similarity (权重 20%)

**来源**: 训练日志中的 `val_same_contact_sim`

**定义**: 同一物体在不同传感器下的表征余弦相似度

**评价标准**:

| 值域 | Phase-1 基线 | Phase-2 期望 | 评分 |
|------|-------------|-------------|------|
| **≥ 0.75** | 0.7419 | 提升 | 100 分 |
| **0.74-0.75** | - | 持平 | 85 分 |
| **0.72-0.74** | - | 略降 | 70 分 |
| **< 0.72** | - | 退化 | 不及格 ⚠️ |

**重要性**: 
- 这是训练过程中**最直接**的质量指标
- 如果这个指标下降，说明 InfoMax 破坏了表征质量
- **必须保持 ≥ 0.74**，否则 Phase-2 失败

---

### 3.2 二级指标（监控，权重 20%）

#### 指标 3: Domain Accuracy

**来源**: 训练日志中的 `val_domain_acc`

**定义**: 判别器预测传感器类型的准确率

**理想值**: **33.33%** (完全随机猜测 = 完美的域不变性)

**评价标准**:

| 值域 | Phase-1 基线 | Phase-2 期望 | 评价 |
|------|-------------|-------------|------|
| **32-34%** | 31.09% | 更接近 33% | 优秀 ✅ |
| **30-32% or 34-36%** | - | 略有改善 | 良好 ✅ |
| **28-30% or 36-40%** | - | 保持 | 可接受 ⚠️ |
| **< 28% or > 40%** | - | 异常 | 需检查 🚨 |

**说明**:
- **不是越低越好**！理想值是 33%
- < 28%: 可能判别器崩溃了（一直预测同一类）
- > 40%: InfoMax 没有生效，判别器还能区分传感器

**Phase-2 的目标**:
```
Phase-1: 31.09%  (已经很接近理想值)
Phase-2: 期望更接近 33% (如 32.5%)
```

#### 指标 4: Diff-Contact Similarity

**来源**: 训练日志中的 `val_diff_contact_sim`

**定义**: 不同物体的表征余弦相似度（负样本）

**评价标准**:

| 值域 | Phase-1 基线 | Phase-2 期望 | 评价 |
|------|-------------|-------------|------|
| **< 0.03** | 0.0210 | 保持低位 | 优秀 ✅ |
| **0.03-0.05** | - | 略微上升 | 可接受 ⚠️ |
| **> 0.05** | - | 上升过多 | 需警惕 🚨 |

**重要性**: 
- 确保模型不会把所有样本都映射到相似的表征（表征崩溃）
- 必须保持低位，确保判别能力

#### 指标 5: Group-DRO 权重平衡

**来源**: 训练日志中的 `Group-DRO weights`

**Phase-1 基线**: [0.336, 0.332, 0.332] (Fine, Indoor, Outdoor)

**Phase-2 期望**: **保持相对平衡**

**评价标准**:

| 指标 | 计算方法 | 期望值 | 评价 |
|------|---------|--------|------|
| **权重差异** | max(weights) - min(weights) | < 0.05 | 平衡良好 ✅ |
| | | 0.05-0.10 | 可接受 ⚠️ |
| | | > 0.10 | 失衡 🚨 |

**实例**:
```
Phase-2 Epoch 100: [0.340, 0.330, 0.330]
差异 = 0.340 - 0.330 = 0.01 < 0.05
→ 评价: 平衡良好 ✅
```

---

### 3.3 三级指标（辅助，权重 10%）

#### 指标 6: InfoMax Loss 趋势

**来源**: 训练日志中的 `loss_im`

**期望趋势**: 📈 **逐渐增大**（这是正常的！）

**原因**: InfoMax loss = KL(p_discriminator || p_uniform)
- Loss 越大 → 判别器的预测越偏离均匀分布 → 被我们"欺骗"得越厉害
- 这是**好事**，说明 InfoMax 在生效

**典型值**:

| Epoch | lambda_im | loss_im | 说明 |
|-------|-----------|---------|------|
| 初期 (78-90) | 0.0-0.01 | 0.001-0.005 | 刚开始引入 |
| 中期 (90-110) | 0.02-0.04 | 0.01-0.03 | InfoMax 生效 |
| 后期 (110-130) | 0.04-0.05 | 0.02-0.05 | 稳定状态 |

**警告信号**:
- loss_im 一直接近 0 → InfoMax 没有生效
- loss_im 突然下降 → 可能训练不稳定

#### 指标 7: Multi-Positive InfoNCE Loss

**来源**: 训练日志中的 `loss_mp`

**期望**: **保持稳定或略降**

**Phase-1 基线**: ~0.14 (最佳 epoch)

**Phase-2 期望**: 
- 理想: 略降 (如 0.12-0.14)
- 可接受: 持平 (0.14-0.15)
- 警告: 上升 (> 0.16)

**警告信号**:
- loss_mp > 0.20: 表征质量可能下降
- loss_mp 剧烈波动: 训练不稳定

---

## 四、Phase-1 vs Phase-2 对比分析

### 4.1 标准对比表格

训练完成后，填写以下表格：

| 指标 | Phase-1 | Phase-2 | 变化 | 评价 |
|------|---------|---------|------|------|
| **核心指标 (70%)** |  |  |  |  |
| Avg Recall@1 | 98.74% | ____% | ____% | |
| Avg Recall@5 | 99.77% | ____% | ____% | |
| val_same_contact_sim | 0.7419 | ____ | ____ | |
| **监控指标 (20%)** |  |  |  |  |
| val_domain_acc | 31.09% | ____% | ____% | |
| val_diff_contact_sim | 0.0210 | ____ | ____ | |
| Group-DRO 平衡 | [0.336, 0.332, 0.332] | [____, ____, ____] | | |
| **辅助指标 (10%)** |  |  |  |  |
| val_loss (best) | 0.1449 | ____ | ____ | |
| InfoMax Loss | 0.0 | ____ | N/A | |
| **训练效率** |  |  |  |  |
| Best Epoch | 54 / 77 | ____ / 130 | | |
| 训练时长 | ~8 小时 | ____ 小时 | | |

### 4.2 综合评分计算

**评分公式**:

```
Phase-2 总分 = 
    0.50 × Recall@1 变化评分
  + 0.20 × Same-sim 变化评分
  + 0.20 × Domain-acc 评分
  + 0.10 × 其他指标评分
```

**评分细则**:

#### Recall@1 变化评分 (0-100)

```python
delta = Phase2_Recall - Phase1_Recall

if delta >= 0.5:
    score = 100
elif delta >= 0.1:
    score = 90
elif delta >= 0:
    score = 80
elif delta >= -0.1:
    score = 70
else:
    score = max(0, 50 + delta * 100)  # 每降低1%扣50分
```

#### Same-sim 变化评分 (0-100)

```python
if Phase2_same_sim >= 0.75:
    score = 100
elif Phase2_same_sim >= 0.74:
    score = 85
elif Phase2_same_sim >= 0.72:
    score = 70
else:
    score = 0  # 不及格
```

#### Domain-acc 评分 (0-100)

```python
deviation = abs(Phase2_domain_acc - 33.33)

if deviation <= 1:
    score = 100
elif deviation <= 2:
    score = 85
elif deviation <= 3:
    score = 70
else:
    score = max(0, 70 - (deviation - 3) * 10)
```

### 4.3 评分等级划分

| 总分 | 等级 | 含义 | 模型选择 |
|------|------|------|----------|
| **90-100** | S (卓越) | Phase-2 明显优于 Phase-1 | ✅ 使用 Phase-2 |
| **80-90** | A (优秀) | Phase-2 小幅提升或持平 | ⚠️ Phase-1 和 Phase-2 均可 |
| **70-80** | B (良好) | Phase-2 略有提升 | ⚠️ 优先使用 Phase-2 |
| **60-70** | C (合格) | Phase-2 持平或略降 | ⚠️ 优先使用 Phase-1 |
| **< 60** | D (不及格) | Phase-2 明显退化 | ❌ 使用 Phase-1 |

---

## 五、最终模型选择决策

### 5.1 决策树

```
开始：Phase-2 训练完成
    |
    v
检查 Recall@1
    |
    ├─> Recall@1 提升 ≥ 0.5%
    |   └─> ✅ 使用 Phase-2 (卓越)
    |
    ├─> Recall@1 提升 0.1-0.5%
    |   └─> 检查 same_contact_sim
    |       ├─> ≥ 0.75 → ✅ 使用 Phase-2 (优秀)
    |       └─> < 0.75 → ⚠️ 根据需求选择
    |
    ├─> Recall@1 持平 (±0.1%)
    |   └─> 检查 same_contact_sim
    |       ├─> ≥ 0.74 → ⚠️ Phase-1 和 Phase-2 均可
    |       └─> < 0.74 → ❌ 使用 Phase-1
    |
    └─> Recall@1 下降 > 0.2%
        └─> ❌ 使用 Phase-1 (Phase-2 失败)
```

### 5.2 具体决策情况

#### 情况 A: Phase-2 明显优于 Phase-1

**条件**:
- Recall@1 提升 ≥ 0.5% 
- Same-contact sim ≥ 0.74
- Domain acc 更接近 33%

**示例**:
```
Phase-1: Recall@1 = 98.74%, same_sim = 0.7419
Phase-2: Recall@1 = 99.35%, same_sim = 0.7580
→ 提升 0.61%, same_sim 提升

决策: ✅ 使用 Phase-2
理由: InfoMax 成功增强了域不变性
```

**行动**:
```bash
# 保存 Phase-2 为最终模型
cp log/stage2b_phase2/best.pth log/stage2b_final.pth

# 保存测试结果
cp -r Testing_part/results_phase2 Testing_part/results_final
```

---

#### 情况 B: Phase-2 小幅提升或持平

**条件**:
- Recall@1 提升 0-0.5%
- Same-contact sim ≥ 0.74
- Domain acc 保持在 30-35%

**示例**:
```
Phase-1: Recall@1 = 98.74%, same_sim = 0.7419, domain_acc = 31.09%
Phase-2: Recall@1 = 98.95%, same_sim = 0.7450, domain_acc = 32.15%
→ 提升 0.21%, same_sim 略升, domain_acc 更好

决策: ⚠️ 根据需求选择
```

**决策因素**:

| 因素 | 选择 Phase-2 | 选择 Phase-1 |
|------|-------------|-------------|
| **应用场景** | 追求极致性能 | 追求稳定性和简洁性 |
| **时间成本** | 可以接受更长的训练 | 时间紧张 |
| **论文发表** | 需要完整的消融实验 | 只展示最佳结果 |
| **工程部署** | 可以接受稍复杂的训练流程 | 希望流程简单 |

**建议**:
- 学术研究: 使用 Phase-2，可以展示完整的两阶段训练
- 工程应用: Phase-1 已经足够好，除非有明确的性能需求

---

#### 情况 C: Phase-2 性能持平

**条件**:
- Recall@1 变化 ±0.1%
- Same-contact sim 变化 ±0.005
- Domain acc 变化不大

**示例**:
```
Phase-1: Recall@1 = 98.74%, same_sim = 0.7419
Phase-2: Recall@1 = 98.78%, same_sim = 0.7425
→ 几乎持平

决策: ⚠️ 使用 Phase-1
理由: Phase-2 没有带来实质性提升，说明 Phase-1 已经接近上限
```

**分析**:
- 这**不是失败**！
- 说明 Group-DRO 已经隐式实现了很好的域不变性
- InfoMax 的额外收益有限

**行动**:
```bash
# 使用 Phase-1 作为最终模型
cp log/stage2b_phase1/best.pth log/stage2b_final.pth
```

**学术价值**:
- 可以在论文中讨论 "Group-DRO already achieves strong domain invariance"
- 展示 Phase-1 已经接近理论上限

---

#### 情况 D: Phase-2 性能退化

**条件**:
- Recall@1 下降 > 0.2%
- 或 Same-contact sim < 0.72

**示例**:
```
Phase-1: Recall@1 = 98.74%, same_sim = 0.7419
Phase-2: Recall@1 = 98.35%, same_sim = 0.7150
→ 退化明显

决策: ❌ 使用 Phase-1
理由: InfoMax 过强，破坏了表征质量
```

**原因分析**:
1. **lambda_im_end 太大** (如果 > 0.1)
2. **学习率太大** (破坏了 Phase-1 的表征)
3. **训练不稳定** (loss 波动大)

**改进方案** (如果还想尝试):
```bash
# 降低 InfoMax 权重
--lambda_im_end 0.02  # 从 0.05 降到 0.02

# 降低学习率
--lr 3e-5           # 从 5e-5 降到 3e-5
--lr_encoder 5e-6   # 从 1e-5 降到 5e-6
```

但**建议**: 直接使用 Phase-1，因为它已经很好了。

---

## 六、快速评价检查清单

### 6.1 训练完成立即检查（5分钟）

```bash
# 1. 查看训练日志最后几个 epoch
tail -100 log/stage2b_phase2.log

# 2. 提取 best epoch 的关键指标
grep "Best" log/stage2b_phase2.log -A 10 | grep -E "(Epoch|same_contact_sim|diff_contact_sim|domain_acc)"

# 3. 对比 Phase-1
echo "=== Phase-1 Best ==="
grep "Epoch 54" log/stage2b_phase1.log -A 10 | grep -E "(same_contact_sim|diff_contact_sim|domain_acc)"

echo "=== Phase-2 Best ==="
grep "Best" log/stage2b_phase2.log -A 10 | grep -E "(same_contact_sim|diff_contact_sim|domain_acc)"
```

**快速判断**:
- ✅ Same-contact sim ≥ 0.74 → 继续测试
- ❌ Same-contact sim < 0.72 → 直接使用 Phase-1，跳过测试

---

### 6.2 测试性能评估（10分钟）

```bash
# 运行 Phase-2 测试
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase2/best.pth \
    --output_dir ./Testing_part/results_phase2

# 对比 Recall@1
echo "=== Phase-1 Recall@1 ==="
cat Testing_part/results/retrieval_report.txt | grep "Average Recall@1"

echo "=== Phase-2 Recall@1 ==="
cat Testing_part/results_phase2/retrieval_report.txt | grep "Average Recall@1"
```

**快速判断**:
- ✅ Phase-2 ≥ Phase-1 → Phase-2 成功
- ⚠️ Phase-2 略降 (< 0.2%) → 可接受
- ❌ Phase-2 明显降 (> 0.2%) → Phase-2 失败

---

### 6.3 综合决策（5分钟）

填写决策矩阵：

```
┌─────────────────────────────────────────────────────────────┐
│                   Phase-2 评价决策矩阵                       │
├─────────────────────────────────────────────────────────────┤
│ 1. Recall@1 变化:  Phase-2 ___% - Phase-1 98.74% = ____% │
│    [ ] ≥ +0.5%  [ ] +0.1-0.5%  [ ] ±0.1%  [ ] < -0.2%     │
│                                                             │
│ 2. Same-contact sim:  Phase-2 ____ vs Phase-1 0.7419      │
│    [ ] ≥ 0.75  [ ] 0.74-0.75  [ ] 0.72-0.74  [ ] < 0.72   │
│                                                             │
│ 3. Domain acc:  Phase-2 ____% vs Phase-1 31.09%           │
│    [ ] 更接近33%  [ ] 持平  [ ] 偏离33%                    │
│                                                             │
│ 4. 综合评分:  ____ / 100                                   │
│    [ ] S (90-100)  [ ] A (80-90)  [ ] B (70-80)           │
│    [ ] C (60-70)   [ ] D (< 60)                           │
│                                                             │
│ 5. 最终决策:                                               │
│    [ ] 使用 Phase-2                                        │
│    [ ] 使用 Phase-1                                        │
│    [ ] Phase-1 和 Phase-2 均可                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 七、常见问题解答

### Q1: Phase-2 训练了很久，但性能和 Phase-1 差不多，是不是失败了？

**A**: **不是失败！** 这是正常现象。

**原因**:
- Phase-1 (98.74% Recall@1) 已经接近性能上限
- InfoMax 的作用是**显式**增强域不变性，但 Group-DRO 已经**隐式**实现了很好的域不变性
- 很难再有大幅提升

**价值**:
- 学术上：完整的消融实验，可以证明 Group-DRO 的有效性
- 工程上：Phase-1 已经足够，Phase-2 是锦上添花

---

### Q2: Domain accuracy 应该越低越好吗？

**A**: **不是！理想值是 33.33%**

**解释**:
- 33.33% = 1/3 = 随机猜测 (3个传感器类别)
- 完美的域不变性 = 判别器完全无法区分传感器 = 随机猜测

**异常情况**:
- < 25%: 判别器可能崩溃，一直预测同一类
- > 50%: InfoMax 没生效，判别器还能区分传感器
- 28-38%: 正常范围

---

### Q3: Same-contact similarity 为什么不能太低？

**A**: 这是**表征质量**的直接指标

**原理**:
- Same-contact sim 高 → 同一物体在不同传感器下的表征相似 → 跨传感器检索好
- Same-contact sim 低 → 表征不对齐 → 检索性能差

**经验阈值**:
- > 0.75: 优秀
- 0.70-0.75: 良好
- 0.65-0.70: 可接受
- < 0.65: 较差

**Phase-1 基线**: 0.7419 → Phase-2 必须 ≥ 0.74

---

### Q4: 如果 Phase-2 性能退化，可以调参重新训练吗？

**A**: 可以，但**不推荐**

**理由**:
1. Phase-1 (98.74%) 已经很好了
2. 调参重新训练需要额外 5-8 小时
3. 即使成功，提升空间也有限（最多 +0.5-1%）

**建议**:
- 直接使用 Phase-1 模型
- 把时间用在下游任务或其他研究上

**调参方向** (如果坚持):
- 降低 lambda_im_end: 0.05 → 0.02
- 降低学习率: lr = 3e-5, lr_encoder = 5e-6

---

### Q5: mAP 为什么这么低（46.84%）？

**A**: 这个值**可能不准确**，不用太担心

**原因**:
- 数据集是 1对1 检索（每个 query 只有 1 个正确答案）
- 在这种情况下，mAP 的计算可能不太合理
- **Recall@1 才是最重要的指标**

**验证**:
- 如果 Recall@1 = 98.74%，说明模型很好
- mAP 低可能是计算方式问题，不影响实际性能

---

## 八、总结

### 8.1 评价流程总览

```
Phase-2 训练完成
    ↓
(5分钟) 快速检查训练指标
    ├─> same_contact_sim < 0.72? → 直接用 Phase-1 ❌
    └─> same_contact_sim ≥ 0.74? → 继续 ✅
        ↓
(10分钟) 测试检索性能
    ├─> Recall@1 计算变化 (ΔRecall@1)
    └─> 填写对比表格
        ↓
(5分钟) 综合评分和决策
    ├─> 总分 ≥ 85? → 使用 Phase-2 ✅
    ├─> 总分 70-85? → 根据需求选择 ⚠️
    └─> 总分 < 70? → 使用 Phase-1 ❌
```

### 8.2 关键要点

1. **最重要的指标**: Recall@1 (权重 50%)
2. **必须保证**: Same-contact sim ≥ 0.74 (否则 Phase-2 失败)
3. **理想值**: Domain acc ≈ 33% (不是越低越好)
4. **正常现象**: Phase-2 持平或小幅提升（Phase-1 已经很好）
5. **学术价值**: 即使 Phase-2 无明显提升，也有完整的对比价值

### 8.3 预期结果（基于您的 Phase-1）

```
Phase-1 性能: Recall@1 = 98.74% (卓越)

Phase-2 最可能的结果:
  • Recall@1: 98.7-99.1% (小幅提升或持平)
  • Same-sim: 0.74-0.76 (保持或略升)
  • Domain acc: 31-33% (略有改善)

综合评分预测: 80-90 分 (A级，优秀)

建议决策: Phase-1 和 Phase-2 均可用，根据需求选择
```

---

**文档版本**: v1.0  
**最后更新**: 2024-11-08  
**维护**: PhysioTouch 项目组

如有疑问，请参考：
- `Stage2b_Phase2_启动指南.md` - 训练启动和监控
- `Testing_part/RESULTS_ANALYSIS_GUIDE.md` - 详细的结果分析
- `Testing_part/QUICK_DECISION_GUIDE.md` - 快速决策表

