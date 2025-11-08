# Stage-2b Phase-2 训练启动指南

## 📊 Phase-1 基线性能

在开始 Phase-2 之前，先记录 Phase-1 的基线：

```
Phase-1 最终性能 (Baseline):
├─ Average Recall@1:  98.74%  ✅ 卓越
├─ Average Recall@5:  99.77%  ✅ 接近完美
├─ NN Accuracy:       99.61%  ✅ 极优
├─ Same-contact sim:  0.74    ✅ (训练指标)
└─ Domain accuracy:   31.09%  ✅ (训练指标)

模型: log/stage2b_phase1/best.pth
Epoch: 54
```

**Phase-2 目标**: 
- Recall@1 提升到 99%+ (目标 +0.26-1%)
- Domain accuracy 降低到更接近 33% (随机猜测)
- 保持 Same-contact similarity 不下降

---

## 🚀 启动 Phase-2 训练

### 方法 1: 一键启动 (推荐)

```bash
cd /home/shipeng/PhysioTouch

# 直接运行 Phase-2 训练脚本
bash scripts/train_stage2b_phase2.sh
```

**这将会**:
- 从 Phase-1 最佳模型 (`log/stage2b_phase1/best.pth`) 继续训练
- 逐步引入 InfoMax loss (从 0 到 0.2)
- 训练 50 epochs
- 保存到 `log/stage2b_phase2/`

---

### 方法 2: 后台运行 (推荐用于长时间训练)

```bash
cd /home/shipeng/PhysioTouch

# 使用 tmux 在后台运行
tmux new -s stage2b_phase2

# 在 tmux 会话中运行
bash scripts/train_stage2b_phase2.sh

# 退出 tmux: Ctrl+B, 然后按 D
# 重新连接: tmux attach -t stage2b_phase2
```

---

### 方法 3: 自定义参数启动

如果您想调整参数：

```bash
cd /home/shipeng/PhysioTouch

torchrun --nproc_per_node=2 --master_port=29501 Stage2_main.py \
    --stage 2b \
    --resume log/stage2b_phase1/best.pth \
    --output_dir log/stage2b_phase2 \
    --data_path ./Tacquad/ \
    --batch_size 32 \
    --epochs 50 \
    --warmup_epochs 5 \
    --lr 5e-5 \
    --lr_encoder 1e-5 \
    --weight_decay 0.05 \
    --projection_dim 128 \
    --freeze_blocks 8 \
    --lambda_mp 1.0 \
    --lambda_im_start 0.0 \
    --lambda_im_end 0.2 \
    --group_dro_eta 0.001 \
    --early_stopping_patience 15 \
    --save_freq 5
```

---

## 📋 Phase-2 训练参数说明

### 关键变化（相对于 Phase-1）

| 参数 | Phase-1 | Phase-2 | 说明 |
|------|---------|---------|------|
| `--resume` | - | `log/stage2b_phase1/best.pth` | 从 Phase-1 继续 |
| `--lambda_im_start` | 0.0 | 0.0 | InfoMax 起始权重 |
| `--lambda_im_end` | 0.0 | **0.2** | InfoMax 结束权重 |
| `--epochs` | 77 | **50** | 训练轮数 (较少) |
| `--lr` | 1e-4 | **5e-5** | 更小的学习率 |
| `--lr_encoder` | 3e-5 | **1e-5** | 更小的编码器学习率 |

**为什么学习率更小？**
- Phase-1 模型已经很好，需要**微调**而非大幅改变
- 避免破坏已有的良好表征

**为什么 InfoMax 权重是 0.2？**
- 0.2 是保守的值，平衡域不变性和表征质量
- 太大（如 0.5）可能导致表征退化

---

## ⏱️ 训练时长预估

**预计总时长**: 5-8 小时 (50 epochs)

- 每个 epoch: 约 6-10 分钟
- Early stopping 可能在 30-40 epoch 停止
- 如果性能不提升，会自动提前终止

**建议**:
- 在晚上或周末开始训练
- 使用 tmux 后台运行
- 定期检查（每 1-2 小时）

---

## 📊 训练监控要点

### 关键指标监控

#### 1. Same-Contact Similarity (最重要)

**期望趋势**: 📈 **持续上升或保持稳定**

```bash
# 监控命令
tail -f log/stage2b_phase2.log | grep "val_same_contact_sim"
```

**期望值**:
- 初始: ~0.74 (Phase-1 的值)
- 目标: ≥0.75 (提升或至少保持)
- ⚠️ 警告: 如果降到 <0.72，可能 InfoMax 过强

#### 2. Domain Accuracy

**期望趋势**: 📉 **逐渐降低到 ~33%**

```bash
# 监控命令
tail -f log/stage2b_phase2.log | grep "val_domain_acc"
```

**期望值**:
- 初始: ~31% (Phase-1 的值)
- 目标: 30-33% (更接近随机猜测)
- ✅ 理想: ~33% (完美的域不变性)

#### 3. InfoMax Loss

**期望趋势**: 📈 **逐渐增大 (这是正常的)**

```bash
# 监控命令
tail -f log/stage2b_phase2.log | grep "loss_im"
```

**说明**:
- InfoMax loss 越大 → 判别器越难区分传感器 → 域不变性越好
- 不用担心这个 loss 增大

#### 4. Multi-Positive InfoNCE Loss

**期望趋势**: 📉 **保持稳定或略降**

```bash
# 监控命令
tail -f log/stage2b_phase2.log | grep "loss_mp"
```

**期望值**:
- 应保持在较低水平 (~0.1-0.2)
- ⚠️ 警告: 如果突然增大 (>0.3)，可能训练不稳定

---

## 🎯 成功标准

### Phase-2 被认为"成功"的条件

**核心标准** (必须满足):
1. ✅ `val_same_contact_sim` ≥ 0.74 (不退化)
2. ✅ `val_diff_contact_sim` < 0.05 (保持低)
3. ✅ `val_domain_acc` 在 30-35% (域不变性)

**额外加分** (有则更好):
4. ⭐ `val_same_contact_sim` > 0.75 (有提升)
5. ⭐ `val_domain_acc` 更接近 33%

### Phase-2 之后的测试

训练完成后，**必须重新测试**：

```bash
cd /home/shipeng/PhysioTouch

# 测试 Phase-2 模型
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase2/best.pth \
    --output_dir ./Testing_part/results_phase2
```

**期望**:
- Recall@1: 98.74% → 99%+ (+0.26-1%)
- 或至少保持 98.74% 不下降

---

## ⚠️ 风险和应对

### 可能遇到的问题

#### 问题 1: Same-Contact Similarity 下降

**症状**:
```
Epoch 10: val_same_contact_sim = 0.72  ← 比 Phase-1 (0.74) 低
```

**原因**: InfoMax 过强，破坏了表征质量

**应对**:
1. 立即停止训练 (Ctrl+C)
2. 降低 InfoMax 权重，重新开始:
   ```bash
   # 修改 train_stage2b_phase2.sh 中的参数
   --lambda_im_end 0.1  # 从 0.2 改为 0.1
   ```
3. 重新启动 Phase-2

---

#### 问题 2: Loss 爆炸

**症状**:
```
Epoch 5: loss_mp = 2.5  ← 突然增大
```

**原因**: 学习率太大或 InfoMax 引入不稳定

**应对**:
1. 停止训练
2. 降低学习率:
   ```bash
   --lr 3e-5          # 从 5e-5 改为 3e-5
   --lr_encoder 5e-6  # 从 1e-5 改为 5e-6
   ```
3. 重新启动

---

#### 问题 3: 性能无提升

**症状**:
```
训练 50 epochs，val_same_contact_sim 一直在 0.74 左右波动
```

**原因**: Phase-1 已经接近上限，InfoMax 无法带来额外收益

**应对**:
1. 这是**正常的**，不是失败！
2. 说明 Phase-1 的 Group-DRO 已经隐式学到了域不变性
3. 使用 Phase-1 模型作为最终模型即可

**结论**: Phase-2 不是必须的，Phase-1 已经足够好

---

## 📈 实时监控脚本

创建一个监控脚本，方便查看训练状态：

```bash
cat > monitor_phase2.sh << 'EOF'
#!/bin/bash

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         Stage-2b Phase-2 训练监控                            ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

LOG_FILE="log/stage2b_phase2.log"

if [ ! -f "$LOG_FILE" ]; then
    echo "❌ 训练日志不存在: $LOG_FILE"
    echo "   训练可能还没开始，或日志路径不正确"
    exit 1
fi

echo "📊 最近 5 个 Epoch 的关键指标:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# 提取最近5个epoch的验证指标
tail -200 "$LOG_FILE" | grep "Validation Stats" -A 10 | tail -55 | grep -E "(Epoch|same_contact_sim|diff_contact_sim|domain_acc|loss)" | tail -25

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "🔍 判断标准:"
echo "   ✅ val_same_contact_sim ≥ 0.74  (不退化)"
echo "   ✅ val_diff_contact_sim < 0.05  (保持低)"
echo "   ✅ val_domain_acc ≈ 30-35%      (域不变性)"
echo ""
echo "💡 持续监控: watch -n 60 bash monitor_phase2.sh"
echo ""
EOF

chmod +x monitor_phase2.sh
```

**使用**:
```bash
# 查看一次
bash monitor_phase2.sh

# 每分钟自动刷新
watch -n 60 bash monitor_phase2.sh
```

---

## 📝 训练完成后的对比分析

Phase-2 完成后，需要进行详细对比：

### 1. 训练指标对比

```bash
# Phase-1 最佳 epoch 指标
echo "=== Phase-1 (Epoch 54) ==="
grep "Epoch 54" log/stage2b_phase1.log -A 10 | grep -E "(same_contact_sim|diff_contact_sim|domain_acc)"

# Phase-2 最佳 epoch 指标
echo "=== Phase-2 (Best Epoch) ==="
grep "Best" log/stage2b_phase2.log -A 10 | grep -E "(same_contact_sim|diff_contact_sim|domain_acc)"
```

### 2. 测试性能对比

| 指标 | Phase-1 | Phase-2 | 变化 | 评价 |
|------|---------|---------|------|------|
| Recall@1 | 98.74% | ___% | +___% | |
| Recall@5 | 99.77% | ___% | +___% | |
| NN Accuracy | 99.61% | ___% | +___% | |
| Same-sim (test) | 0.74 | ___ | +___ | |
| Domain Acc (train) | 31.09% | ___% | ___% | |

### 3. 决策矩阵

根据对比结果：

**情况 A: Phase-2 有明显提升**
- Recall@1 提升 ≥ 0.5%
- Same-contact sim 提升
- → ✅ **使用 Phase-2 模型**

**情况 B: Phase-2 小幅提升**
- Recall@1 提升 0.1-0.5%
- 其他指标持平
- → ⚠️ **根据需求选择**
  - 追求极致性能 → Phase-2
  - 追求稳定简洁 → Phase-1

**情况 C: Phase-2 无提升**
- Recall@1 持平或下降
- → ✅ **使用 Phase-1 模型**
- 说明 Group-DRO 已经足够

**情况 D: Phase-2 性能退化**
- Recall@1 下降 > 0.5%
- Same-contact sim 下降
- → ❌ **放弃 Phase-2**
- 原因：InfoMax 过强

---

## 🎯 预期和建议

### 我的预测

基于您的 Phase-1 卓越表现 (98.74%)：

**最可能的情况**: 
- Phase-2 **小幅提升或持平** (Recall@1: 98.7-99.1%)
- Domain accuracy 略降 (29-31%)

**原因**:
- Phase-1 已经接近性能上限
- Group-DRO 已经隐式实现了部分域不变性
- InfoMax 的额外收益有限

### 学术价值

即使 Phase-2 没有明显提升，这个实验仍然有价值：

1. **消融实验**: 证明 Group-DRO 的有效性
2. **上限探索**: 证明 Phase-1 已经接近理论上限
3. **完整性**: 完整的两阶段训练流程

### 时间投入建议

- ✅ **值得做**: 如果是学术研究/论文发表
- ⚠️ **可选**: 如果是工程应用，Phase-1 已经足够
- ❌ **不推荐**: 如果时间紧张，收益不大

---

## ✅ 启动前检查清单

在运行 `train_stage2b_phase2.sh` 之前：

- [ ] Phase-1 训练已完成
- [ ] Phase-1 最佳模型存在: `log/stage2b_phase1/best.pth`
- [ ] Phase-1 测试结果已保存
- [ ] 磁盘空间充足 (需要 ~10GB)
- [ ] 有 5-8 小时的训练时间
- [ ] 已创建监控脚本
- [ ] 已了解风险和应对方案

---

## 🚀 立即开始

**推荐命令**:

```bash
cd /home/shipeng/PhysioTouch

# 1. 创建监控脚本
cat > monitor_phase2.sh << 'EOF'
#!/bin/bash
LOG_FILE="log/stage2b_phase2.log"
if [ ! -f "$LOG_FILE" ]; then
    echo "❌ 训练还没开始"
    exit 1
fi
echo "📊 最近 5 个 Epoch 的关键指标:"
tail -200 "$LOG_FILE" | grep "Validation Stats" -A 10 | tail -55 | grep -E "(Epoch|same_contact_sim|diff_contact_sim|domain_acc)" | tail -25
EOF
chmod +x monitor_phase2.sh

# 2. 启动 tmux 会话
tmux new -s stage2b_phase2

# 3. 在 tmux 中运行训练 (在 tmux 里执行)
bash scripts/train_stage2b_phase2.sh

# 4. 退出 tmux: Ctrl+B, 然后按 D

# 5. 在另一个终端监控
watch -n 60 bash monitor_phase2.sh
```

---

## 📚 相关文档

- **参数详细说明**: `阶段2-b参数说明.md`
- **Phase-1 诊断报告**: `ReadMe/Stage2b_训练崩溃诊断报告.md`
- **测试结果分析**: `Testing_part/RESULTS_ANALYSIS_GUIDE.md`

---

**祝训练顺利！期待看到 Phase-2 的结果！** 🚀

如果遇到任何问题，随时查看这个指南或咨询！

