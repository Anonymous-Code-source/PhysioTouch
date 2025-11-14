# Stage-2b 执行指南

**版本**: v2.0 (修复版)  
**状态**: 准备就绪 ✅  
**预计训练时间**: Phase 1 (~16小时) + Phase 2 (~20小时) = ~36小时

---

## 📋 执行清单

在开始前，请确保：

- [x] ✅ 已修复 Group-DRO 的 `group_label` 传递问题
- [x] ✅ 已创建 Phase 1 训练脚本 (`scripts/train_stage2b_phase1.sh`)
- [x] ✅ 已创建 Phase 2 训练脚本 (`scripts/train_stage2b_phase2.sh`)
- [x] ✅ 已创建监控脚本 (`scripts/monitor_training.sh`)
- [ ] ⏳ **准备启动训练**

---

## 🚀 执行步骤

### Step 1: 清理环境

```bash
cd /home/shipeng/PhysioTouch

# 1. 停止所有旧的训练进程
pkill -f "Stage2_main.py"

# 2. 清理端口和进程
bash scripts/cleanup_all.sh

# 3. 确认GPU状态
nvidia-smi

# 4. 确认conda环境
conda activate anytouch
python --version  # 应该显示 Python 3.x
```

---

### Step 2: 启动 Phase 1 训练

#### 2.1 创建tmux会话

```bash
# 创建新的tmux会话
tmux new -s Stage2b-P1
```

#### 2.2 启动训练

```bash
# 在tmux中执行
cd /home/shipeng/PhysioTouch
bash scripts/train_stage2b_phase1.sh
```

#### 2.3 退出tmux（训练继续）

```
按键: Ctrl+B, 然后按 D
```

训练会在后台持续运行。

---

### Step 3: 监控 Phase 1 训练

#### 3.1 使用监控脚本（推荐）

```bash
# 每2-3小时运行一次
bash scripts/monitor_training.sh phase1
```

**输出示例**：
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Phase 1: Group-DRO 平衡训练 - 实时监控
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 当前状态: Epoch 52

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📈 最新训练指标 (Epoch 52)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   Averaged stats: lr: 0.000090  loss: 0.0234  loss_mp: 0.0228
   [Group-DRO] Fine: 0.0324 | Indoor: 0.0198 | Outdoor: 0.0203
   [Group-DRO] Loss Gap: 0.0126
   [Group-DRO] Weights - Fine: 0.415 | Indoor: 0.292 | Outdoor: 0.293

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️  健康检查
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ 权重平衡: Fine权重正常 (0.415)
✅ 损失正常: loss_mp = 0.0228
```

#### 3.2 查看实时日志

```bash
# 查看最新100行
tail -n 100 log/stage2b_phase1.log

# 实时追踪（Ctrl+C退出）
tail -f log/stage2b_phase1.log
```

#### 3.3 重新连接tmux

```bash
# 查看所有tmux会话
tmux ls

# 连接到训练会话
tmux attach -t Stage2b-P1

# 退出: Ctrl+B, D
```

#### 3.4 查看Wandb（推荐）

打开浏览器：
```
https://wandb.ai/YOUR_USERNAME/PhysioTouch-Stage2/runs/...
```

重点关注：
- `train/group_weight_fine` - 应该在 0.35-0.50 平稳变化
- `train/group_loss_gap` - 应该逐渐减小到 < 0.05
- `train/loss_mp` - 应该稳定下降
- `val/loss_mp` - 应该稳定下降

---

### Step 4: 决策点 - 是否继续Phase 2

#### 4.1 等待 Phase 1 完成

Phase 1 会训练到 Epoch 77，预计需要 **~16小时**。

#### 4.2 检查 Phase 1 结果

```bash
# 查看最终结果
tail -n 50 log/stage2b_phase1.log | grep -A 10 "Epoch 77 Training Summary"

# 查看最佳验证损失
grep "Best val loss:" log/stage2b_phase1.log
```

#### 4.3 成功标准

| 指标 | 目标 | 决策 |
|------|------|------|
| `group_weight_fine` | 0.40-0.50 | ✅ 继续Phase 2 |
| `group_weight_fine` | > 0.60 | ❌ eta太大，降到0.0005重新训练 |
| `group_loss_gap` | < 0.05 | ✅ 继续Phase 2 |
| `group_loss_gap` | > 0.10 | ⚠️ 可继续但需警惕 |
| `val/loss_mp` | 0.15-0.35 | ✅ 继续Phase 2 |
| `val/loss_mp` | > 0.50 | ❌ 可能过拟合，检查模型 |
| `val/same_contact_sim` | > 0.65 | ✅ 继续Phase 2 |
| `val/same_contact_sim` | < 0.60 | ⚠️ 性能不佳，需评估 |

**如果所有指标都 ✅ → 进入 Phase 2**

---

### Step 5: 启动 Phase 2 训练

#### 5.1 确认 Phase 1 成功

```bash
# 检查 best checkpoint 是否存在
ls -lh log/stage2b_phase1/best.pth

# 查看 Phase 1 最终指标
bash scripts/monitor_training.sh phase1
```

#### 5.2 创建新的tmux会话

```bash
tmux new -s Stage2b-P2
```

#### 5.3 启动训练

```bash
cd /home/shipeng/PhysioTouch
bash scripts/train_stage2b_phase2.sh
```

**脚本会显示 Phase 1 的最终结果并要求确认**，按 Enter 继续。

#### 5.4 退出tmux

```
按键: Ctrl+B, 然后按 D
```

---

### Step 6: 监控 Phase 2 训练

#### 6.1 使用监控脚本

```bash
bash scripts/monitor_training.sh phase2
```

#### 6.2 重点关注新指标

Phase 2 会引入 InfoMax，需要额外关注：

| 指标 | 起点 (Epoch 78) | 终点 (Epoch 117) | 含义 |
|------|-----------------|------------------|------|
| `train/domain_acc` | 0.33 | 0.45-0.55 | 域判别器准确率（越接近0.5越好）|
| `train/loss_im` | 0.0 | 0.01-0.03 | InfoMax损失（KL散度）|
| `train/lambda_im` | 0.0 | 0.05 | InfoMax权重（渐进增长）|
| `train/group_loss_gap` | < 0.05 | < 0.08 | 保持组平衡 |

#### 6.3 Phase 2 预计时间

- 训练 40 个 epoch (78 → 117)
- 预计耗时：**~20小时**

---

### Step 7: Phase 2 完成后

#### 7.1 查看最终结果

```bash
# 查看完整总结
tail -n 100 log/stage2b_phase2.log

# 查看最佳验证损失
grep "Best val loss:" log/stage2b_phase2.log

# 查看domain_acc演化
grep "domain_acc:" log/stage2b_phase2.log | tail -n 20
```

#### 7.2 成功标准

| 指标 | 目标 | 状态 |
|------|------|------|
| `val/same_contact_sim` | > 0.70 | 🎯 核心目标 |
| `val/domain_acc` | 0.45-0.55 | 域不变性 |
| `val/loss_mp` | 0.15-0.30 | 性能良好 |
| `train/group_loss_gap` | < 0.08 | 保持平衡 |

#### 7.3 保存最终模型

```bash
# 最佳模型
ls -lh log/stage2b_phase2/best.pth

# 最后checkpoint
ls -lh log/stage2b_phase2/last.pth
```

---

## 🔍 故障排查

### 问题 1: Phase 1 训练时 group_weight_fine > 0.60

**原因**: `group_dro_eta` 仍然太大

**解决**:
```bash
# 1. 停止训练
tmux attach -t Stage2b-P1
Ctrl+C  # 停止训练
exit    # 退出tmux

# 2. 修改 eta
vim scripts/train_stage2b_phase1.sh
# 将 --group_dro_eta 0.001 改为 --group_dro_eta 0.0005

# 3. 清理旧checkpoint
rm -rf log/stage2b_phase1

# 4. 重新启动
tmux new -s Stage2b-P1
bash scripts/train_stage2b_phase1.sh
```

---

### 问题 2: Phase 1 损失爆炸 (loss_mp > 0.30)

**可能原因**:
1. 学习率太高
2. 数据问题
3. 模型初始化问题

**解决**:
```bash
# 1. 检查数据
python -c "
from dataloader.build_dataloaders import build_stage2_dataloader
loader = build_stage2_dataloader(stage='2b', split='train', batch_size=8)
batch = next(iter(loader))
print('group_label' in batch)  # 应该输出 True
print(batch['group_label'].unique())  # 应该输出 [0, 1, 2]
"

# 2. 降低学习率
vim scripts/train_stage2b_phase1.sh
# --lr 1e-4 → --lr 5e-5
# --lr_encoder 3e-5 → --lr_encoder 1e-5

# 3. 重新训练
```

---

### 问题 3: GPU内存不足

**解决**:
```bash
# 降低 batch_size
vim scripts/train_stage2b_phase1.sh
# --batch_size 32 → --batch_size 24
# 并增加 --accum_iter 1 → --accum_iter 2
```

---

### 问题 4: Phase 2 时 domain_acc 不变化

**原因**: InfoMax 未生效

**检查**:
```bash
# 查看 lambda_im 是否在增长
grep "Lambda_im:" log/stage2b_phase2.log | tail -n 10

# 查看 loss_im 是否非零
grep "loss_im:" log/stage2b_phase2.log | tail -n 10
```

如果都是 0，检查代码中 `lambda_im` 的调度是否正确。

---

## 📊 预期训练曲线

### Phase 1 (Epoch 47-77)

```
train/loss_mp:
  Epoch 47: 0.050 |████████████
  Epoch 52: 0.035 |████████▌
  Epoch 57: 0.028 |██████▉
  Epoch 62: 0.024 |█████▉
  Epoch 67: 0.021 |█████▎
  Epoch 72: 0.019 |████▊
  Epoch 77: 0.018 |████▌       ← 目标

train/group_weight_fine:
  Epoch 47: 0.376 |███████████▎
  Epoch 52: 0.415 |████████████▌
  Epoch 57: 0.435 |█████████████
  Epoch 62: 0.445 |█████████████▍
  Epoch 67: 0.450 |█████████████▌  ← 稳定
  Epoch 72: 0.448 |█████████████▍
  Epoch 77: 0.450 |█████████████▌
```

### Phase 2 (Epoch 78-117)

```
train/domain_acc:
  Epoch 78: 0.330 |██████▉
  Epoch 88: 0.380 |███████▉
  Epoch 98: 0.420 |████████▊
  Epoch 108: 0.460 |█████████▍
  Epoch 117: 0.490 |█████████▉  ← 接近随机

val/same_contact_sim:
  Epoch 78: 0.670 |████████████████▊
  Epoch 88: 0.690 |█████████████████▍
  Epoch 98: 0.710 |██████████████████
  Epoch 108: 0.725 |██████████████████▎
  Epoch 117: 0.740 |██████████████████▋ ← 目标
```

---

## 🎉 完成标志

当你看到：

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Phase 2 训练完成！
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ 成功标准：
  - domain_acc: 0.45-0.55 ✅
  - val_same_contact_sim: > 0.70 ✅
  - group_loss_gap: < 0.08 ✅

🎉 Stage-2 训练全部完成！
```

**恭喜！Stage-2b 训练成功！** 🎊

---

## 📚 相关文档

- **诊断报告**: `ReadMe/Stage2b_训练崩溃诊断报告.md`
- **修复方案**: `ReadMe/Stage2b_立即修复方案.md`
- **参数说明**: `ReadMe/阶段2-b参数说明.md`
- **训练内容**: `ReadMe/阶段2-b训练内容说明.md`

---

## 💡 快速命令参考

```bash
# 启动 Phase 1
tmux new -s Stage2b-P1
bash scripts/train_stage2b_phase1.sh

# 监控训练
bash scripts/monitor_training.sh phase1

# 连接tmux
tmux attach -t Stage2b-P1

# 查看GPU
watch -n 1 nvidia-smi

# 查看日志
tail -f log/stage2b_phase1.log

# 停止训练
pkill -f "Stage2_main.py"
```

---

**文档版本**: v2.0  
**创建时间**: 2025-11-07  
**适用场景**: Group-DRO修复后的两阶段训练  
**预计成功率**: ⭐⭐⭐⭐⭐

