# Stage-2b 训练崩溃诊断报告

**日期**: 2025-11-07  
**训练状态**: ❌ **灾难性失败**  
**问题**: 损失爆炸 + Group-DRO失衡 + 学习能力崩溃

---

## 🔴 核心问题总结

### 观察到的异常

| 指标 | Epoch 47 | Epoch 55 | 变化 | 状态 |
|------|----------|----------|------|------|
| **train/loss_mp** | 0.0007 | 3.5029 | **+5000倍** | 🔴 爆炸 |
| **val/loss_mp** | 1.09 | 9.38 | **+8.6倍** | 🔴 爆炸 |
| **loss_fine** | 0.0397 | 3.4130 | **+86倍** | 🔴 爆炸 |
| **loss_indoor** | 0.0075 | 2.4127 | **+322倍** | 🔴 爆炸 |
| **loss_outdoor** | 0.0081 | 1.8812 | **+232倍** | 🔴 爆炸 |
| **group_weight_fine** | 0.376 | **0.997** | 极端失衡 | 🔴 失控 |
| **group_weight_indoor** | 0.311 | **0.003** | 几乎为0 | 🔴 失控 |
| **group_weight_outdoor** | 0.313 | **0.000** | 完全为0 | 🔴 失控 |
| **same_contact_sim** | 0.8084 | 0.3834 | **-53%** | 🔴 崩溃 |
| **discriminability** | 0.8309 | 0.4125 | **-50%** | 🔴 崩溃 |

---

## 🔍 根本原因分析

### 问题 1: Group-DRO 失衡导致的死循环 ⚠️ **最关键**

#### 机制解释

```python
# Group-DRO 权重更新公式
w_i ← w_i * exp(η * loss_i)  # η = 0.01

# Fine组损失高 → 权重增加 → 更多关注Fine组
# Indoor/Outdoor组损失低 → 权重降低 → 忽略这两组
```

#### 问题演化

```
Epoch 47:
  Losses:  Fine: 0.0397 | Indoor: 0.0075 | Outdoor: 0.0081
  Weights: Fine: 0.376  | Indoor: 0.311  | Outdoor: 0.313  ← 平衡
  问题：Fine组损失是Indoor/Outdoor的5倍！

Epoch 51:
  Losses:  Fine: 0.8334 | Indoor: 0.4010 | Outdoor: 0.3151
  Weights: Fine: 0.888  | Indoor: 0.070  | Outdoor: 0.042  ← 开始失衡
  问题：Fine组权重占主导

Epoch 55:
  Losses:  Fine: 3.4130 | Indoor: 2.4127 | Outdoor: 1.8812
  Weights: Fine: 0.997  | Indoor: 0.003  | Outdoor: 0.000  ← 完全失衡
  问题：模型几乎只优化Fine组，Indoor/Outdoor被忽略
```

**根本问题**：Fine数据集本身就更难学习（细粒度数据），导致损失天然较高。Group-DRO机制不断增加Fine组权重，形成恶性循环：

1. Fine组损失高 → 权重增加
2. 权重增加 → 更多样本来自Fine → 梯度更多来自Fine
3. 梯度来自Fine → Indoor/Outdoor被忽略
4. Indoor/Outdoor被忽略 → 它们的损失也开始增长
5. 所有组损失都增长 → Fine增长最快 → 权重继续增加
6. **恶性循环**

---

### 问题 2: 从 best.pth 恢复的陷阱

#### Stage-2a 结束状态

```
Epoch 46 (Stage-2a best):
  train/loss_mp: 0.01704
  val/loss_mp:   0.10994  ← 非常好
  lambda_im: 0.0 (Stage-2a不使用InfoMax)
  Group-DRO: 未启用
```

#### Stage-2b 开始状态

```
Epoch 47 (Stage-2b 第1个epoch):
  train/loss_mp: 0.0007  ← 训练损失极低（可能已过拟合）
  val/loss_mp:   1.09    ← 验证损失突增10倍！
  lambda_im: 0.0 → 0.1 (开始增长)
  Group-DRO: 启用 (eta=0.01)
```

**问题分析**：

1. **训练-验证差距巨大**：
   - train: 0.0007
   - val: 1.09
   - gap: **1.089** (过拟合)

2. **新机制引入的冲击**：
   - Group-DRO从0开始启用（权重更新机制）
   - InfoMax-Share从0开始增长（域判别器梯度）
   - 这两个新机制同时作用，扰乱了已经过拟合的模型

3. **学习率问题**：
   - Epoch 47: lr = 0.000040
   - Epoch 48: lr = 0.000030
   - Epoch 55: lr = 0.000005
   - 学习率在快速衰减，但模型正在尝试学习两个全新的目标（域不变性 + 组鲁棒性）

---

### 问题 3: InfoMax-Share 的时机问题

#### Lambda_im 调度

```
Epoch 47: lambda_im = 0.0 / 0.1   (0%)     
Epoch 48: lambda_im = 0.1 / 0.1   (100%)  ← 突然达到最大值
Epoch 49+: lambda_im = 0.1        (保持)
```

**问题**：
- Epoch 47 → 48 之间，`lambda_im`从0跳到0.1（最大值）
- 这意味着域判别器的损失突然以全强度加入
- 模型没有时间适应这个新的优化目标

从log看：
```
Epoch 47: loss_im = 0.0005
Epoch 48: loss_im = 0.0003
```

虽然`loss_im`本身不大，但它的梯度会传播到整个编码器，破坏了原有的特征空间。

---

### 问题 4: Fine 数据集的特殊性

#### 三个数据集的差异

| 数据集 | 样本数 | 物体数 | 难度 | 初始损失 (Epoch 47) |
|--------|--------|--------|------|---------------------|
| **Fine** | 5,177 | 30 | 🔴 高 | 0.0397 |
| **Indoor** | 10,421 | 100 | 🟡 中 | 0.0075 |
| **Outdoor** | 5,376 | 50 | 🟢 低 | 0.0081 |

**为什么Fine更难？**

1. **细粒度数据**：物体纹理更精细，传感器间差异更明显
2. **样本少**：只有30个物体，泛化能力弱
3. **过拟合严重**：
   - Fine训练损失: 0.0397
   - Fine验证损失: ~1.5+（估计，因为验证集包含所有组）
   - 过拟合gap可能>1.0

**Group-DRO的反作用**：
- Group-DRO看到Fine损失高，增加权重
- 但Fine损失高是因为**本质上更难**，不是因为训练不够
- 增加Fine权重 → 模型过度关注Fine → 在Fine上过拟合更严重
- 同时Indoor/Outdoor被忽略 → 它们的表现也恶化
- 最终所有组的损失都爆炸

---

## 🚨 为什么会触发"早停"假象？

从log看：
```
Best val loss: 1.4965 (epoch 48)
```

用户感觉"一开始就触发早停"，但实际上：
- 训练继续到了epoch 59（完成了13个epoch）
- 没有真正触发早停（可能patience设置较大或未启用）
- 但**实际上应该在epoch 48就停止**，因为之后验证损失一直在增长

验证损失演化：
```
Epoch 47: 1.09
Epoch 48: 1.50  ← best保存
Epoch 49: 4.19
Epoch 50: 4.65
Epoch 51: 7.37
Epoch 52: 7.76
Epoch 53: 9.38
```

**虽然训练继续了，但epoch 48之后的所有训练都是无效的，只是在把模型训练坏。**

---

## 💡 解决方案

### 方案 1: 重新设计训练策略 ⭐ **推荐**

#### A. 从 Stage-2a 的 last.pth 恢复（而不是 best.pth）

**理由**：
- `best.pth`可能已经在验证集上过拟合
- `last.pth`（epoch 49）经历了更多正则化，泛化能力可能更好
- 但需要检查`last.pth`的验证损失

#### B. 降低 Group-DRO 的激进程度

```bash
--group_dro_eta 0.001   # 从0.01降低到0.001（降低10倍）
```

**理由**：
- `eta=0.01`太大，导致权重更新过于激进
- `eta=0.001`会让权重调整更平滑

**效果预期**：
```
eta=0.01 (旧):
  Epoch 51: [0.888, 0.070, 0.042]  ← 5个epoch就失衡

eta=0.001 (新):
  Epoch 51: [0.45, 0.30, 0.25]     ← 更平滑的调整
  Epoch 75: [0.60, 0.25, 0.15]     ← 50个epoch后才逐渐倾斜
```

#### C. 使用渐进式 Lambda_im 调度

```bash
--lambda_im_start 0.0
--lambda_im_end 0.05    # 从0.1降低到0.05
```

**并添加更长的Warmup**：
```bash
--warmup_epochs 10      # 从5增加到10
```

**调度策略**：
```python
# 前10个epoch: lambda_im = 0.0
# Epoch 10-60: lambda_im线性从0.0增长到0.05
```

**理由**：
- 给模型更多时间适应Group-DRO
- 然后再逐渐引入域不变性约束

#### D. 降低学习率，增加训练时长

```bash
--lr 1e-4              # 从2e-4降低到1e-4
--lr_encoder 3e-5      # 从5e-5降低到3e-5
--epochs 120           # 从87增加到120（从epoch 47到167）
```

**理由**：
- 更低的学习率 → 更稳定的训练
- 更长的训练 → 有足够时间收敛

---

### 方案 2: 分阶段训练 Group-DRO ⭐ **最稳妥**

#### 阶段划分

```
Stage-2b-phase1 (Epoch 47-77, 30 epochs):
  ├─ 目标：适应Group-DRO机制
  ├─ Group-DRO: 启用 (eta=0.001)
  ├─ InfoMax: 禁用 (lambda_im=0.0)
  ├─ 学习率: 1e-4 / 3e-5
  └─ 期望：组间损失差距缩小到0.05以内

Stage-2b-phase2 (Epoch 78-117, 40 epochs):
  ├─ 目标：学习域不变性
  ├─ Group-DRO: 继续 (eta=0.001)
  ├─ InfoMax: 启用 (lambda_im: 0.0 → 0.05)
  ├─ 学习率: 5e-5 / 1e-5
  └─ 期望：domain_acc → 0.50
```

**实施步骤**：

**Phase 1 训练**：
```bash
torchrun --nproc_per_node=4 --master_port=29500 Stage2_main.py \
    --stage 2b \
    --data_sources Fine Indoor Outdoor \
    --batch_size 32 \
    --epochs 77 \
    --resume ./log/stage2a_mixed/best.pth \
    --lr 1e-4 \
    --lr_encoder 3e-5 \
    --lambda_im_start 0.0 \
    --lambda_im_end 0.0 \  # 不使用InfoMax
    --use_group_dro \
    --group_dro_eta 0.001 \  # 降低eta
    --warmup_epochs 10 \
    --output_dir ./log/stage2b_phase1 \
    --wandb_name stage2b_phase1_group_dro_only
```

**Phase 2 训练**（从Phase 1的best.pth继续）：
```bash
torchrun --nproc_per_node=4 --master_port=29500 Stage2_main.py \
    --stage 2b \
    --data_sources Fine Indoor Outdoor \
    --batch_size 32 \
    --epochs 117 \
    --resume ./log/stage2b_phase1/best.pth \
    --lr 5e-5 \
    --lr_encoder 1e-5 \
    --lambda_im_start 0.0 \
    --lambda_im_end 0.05 \
    --use_group_dro \
    --group_dro_eta 0.001 \
    --warmup_epochs 10 \
    --output_dir ./log/stage2b_phase2 \
    --wandb_name stage2b_phase2_with_infomax
```

---

### 方案 3: 使用组均衡采样（不依赖Group-DRO权重）

#### 修改思路

**当前**：
```python
# 使用Group-DRO权重动态调整损失
loss = w_fine * loss_fine + w_indoor * loss_indoor + w_outdoor * loss_outdoor
```

**改为**：
```python
# 确保每个batch包含均衡的组样本
# Batch composition: [Fine: 33%, Indoor: 33%, Outdoor: 33%]
sampler = BalancedGroupSampler(dataset, samples_per_group=10)
```

**优点**：
- 避免权重失控
- 保证每个组都得到充分训练

**缺点**：
- 需要修改DataLoader代码

---

### 方案 4: Fine数据集预处理/数据增强

#### 为什么Fine难？

Fine数据集样本少、难度高。可能需要：

1. **更强的数据增强**（仅针对Fine）：
```python
if data_type == 'fine':
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        # ... 更多增强
    ])
```

2. **Mixup/CutMix**（Fine组）：
```python
if group_id == 0:  # Fine
    apply_mixup(images, alpha=0.2)
```

---

## 📊 推荐方案对比

| 方案 | 难度 | 稳定性 | 效果预期 | 训练时间 | 推荐指数 |
|------|------|--------|----------|----------|----------|
| **方案2：分阶段训练** | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 长 | ⭐⭐⭐⭐⭐ |
| **方案1：调整超参** | ⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 中 | ⭐⭐⭐⭐ |
| **方案3：均衡采样** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 中 | ⭐⭐⭐ |
| **方案4：数据增强** | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | 中 | ⭐⭐ |

---

## 🎯 立即行动：推荐方案

### 方案 1 + 方案 2 的组合 ⭐⭐⭐⭐⭐

#### 第1步：调整超参（快速验证）

**修改 `scripts/train_stage2b_mixed.sh`**：

```bash
#!/bin/bash
cd /home/shipeng/PhysioTouch
export CUDA_VISIBLE_DEVICES=0,1,2,3

source /home/shipeng/anaconda3/etc/profile.d/conda.sh
conda activate anytouch

torchrun --nproc_per_node=4 --master_port=29500 Stage2_main.py \
    --stage 2b \
    --data_sources Fine Indoor Outdoor \
    --data_root_fine ./Tacquad/ \
    --data_root_indoor ./Tacquad/ \
    --data_root_outdoor ./Tacquad/ \
    --batch_size 32 \
    --accum_iter 1 \
    --epochs 77 \
    --resume ./log/stage2a_mixed/best.pth \
    --freeze_blocks 8 \
    --temperature 0.07 \
    --lr 1e-4 \
    --lr_encoder 3e-5 \
    --lambda_im_start 0.0 \
    --lambda_im_end 0.0 \
    --use_group_dro \
    --group_dro_eta 0.001 \
    --warmup_epochs 10 \
    --weight_decay 0.1 \
    --num_workers 16 \
    --train_split_ratio 0.9 \
    --random_seed 0 \
    --output_dir ./log/stage2b_phase1_stable \
    --log_dir ./log/stage2b_phase1_stable \
    --save_freq 5 \
    --eval_freq 2 \
    --patience 10 \
    --wandb_project PhysioTouch-Stage2 \
    --wandb_name stage2b_phase1_stable_group_dro \
    2>&1 | tee ./log/stage2b_phase1_stable.log
```

**关键修改**：
1. ✅ `--group_dro_eta 0.001`（从0.01降低到0.001）
2. ✅ `--lambda_im_end 0.0`（Phase 1不使用InfoMax）
3. ✅ `--lr 1e-4`（降低学习率）
4. ✅ `--lr_encoder 3e-5`（降低编码器学习率）
5. ✅ `--warmup_epochs 10`（增加warmup）
6. ✅ `--epochs 77`（Phase 1训练30个epoch）
7. ✅ `--patience 10`（早停patience）

#### 第2步：监控关键指标

**前5个epoch内必须观察**：

| 指标 | 期望范围 | 警报阈值 |
|------|----------|----------|
| `train/loss_fine` | 0.03-0.08 | > 0.15 |
| `train/loss_indoor` | 0.01-0.04 | > 0.08 |
| `train/loss_outdoor` | 0.01-0.04 | > 0.08 |
| `train/group_weight_fine` | 0.36-0.45 | > 0.55 |
| `train/group_weight_indoor` | 0.28-0.35 | < 0.20 |
| `train/group_weight_outdoor` | 0.28-0.35 | < 0.20 |
| `train/group_loss_gap` | 0.02-0.06 | > 0.10 |
| `train/loss_mp` | 0.02-0.06 | > 0.15 |
| `val/loss_mp` | 0.10-0.30 | > 0.50 |

**如果Epoch 52 (Phase 1的第5个epoch)看到**：
- ✅ `group_weight_fine < 0.50` → 继续训练
- ✅ `loss_mp < 0.15` → 继续训练
- ✅ `val_loss < 0.50` → 继续训练

**如果看到**：
- ❌ `group_weight_fine > 0.55` → 停止，进一步降低eta到0.0005
- ❌ `loss_mp > 0.15` → 停止，检查数据或模型
- ❌ `val_loss > 0.50` → 停止，检查过拟合

#### 第3步：Phase 1 成功后，启动 Phase 2

**创建 `scripts/train_stage2b_phase2.sh`**：

```bash
#!/bin/bash
cd /home/shipeng/PhysioTouch
export CUDA_VISIBLE_DEVICES=0,1,2,3

source /home/shipeng/anaconda3/etc/profile.d/conda.sh
conda activate anytouch

torchrun --nproc_per_node=4 --master_port=29500 Stage2_main.py \
    --stage 2b \
    --data_sources Fine Indoor Outdoor \
    --data_root_fine ./Tacquad/ \
    --data_root_indoor ./Tacquad/ \
    --data_root_outdoor ./Tacquad/ \
    --batch_size 32 \
    --accum_iter 1 \
    --epochs 117 \
    --resume ./log/stage2b_phase1_stable/best.pth \
    --freeze_blocks 8 \
    --temperature 0.07 \
    --lr 5e-5 \
    --lr_encoder 1e-5 \
    --lambda_im_start 0.0 \
    --lambda_im_end 0.05 \
    --use_group_dro \
    --group_dro_eta 0.001 \
    --warmup_epochs 10 \
    --weight_decay 0.1 \
    --num_workers 16 \
    --train_split_ratio 0.9 \
    --random_seed 0 \
    --output_dir ./log/stage2b_phase2_infomax \
    --log_dir ./log/stage2b_phase2_infomax \
    --save_freq 5 \
    --eval_freq 2 \
    --patience 10 \
    --wandb_project PhysioTouch-Stage2 \
    --wandb_name stage2b_phase2_with_infomax \
    2>&1 | tee ./log/stage2b_phase2_infomax.log
```

---

## 📝 执行清单

### 清理旧训练

```bash
# 1. 停止所有相关进程
pkill -f "Stage2_main.py"

# 2. 清理端口
bash scripts/cleanup_all.sh

# 3. 检查GPU状态
nvidia-smi
```

### 启动Phase 1训练

```bash
# 1. 修改训练脚本（按照上述第1步）
vim scripts/train_stage2b_mixed.sh

# 2. 在tmux中启动
tmux new -s Stage2b-Phase1
bash scripts/train_stage2b_mixed.sh

# 3. 退出tmux（训练继续）
Ctrl+B, D

# 4. 监控Wandb
# 查看 PhysioTouch-Stage2/stage2b_phase1_stable_group_dro
```

### 监控和决策

```bash
# 每2-3小时检查一次
tmux attach -t Stage2b-Phase1

# 查看最新日志
tail -n 50 log/stage2b_phase1_stable.log

# 检查关键指标
grep "group_weight" log/stage2b_phase1_stable.log | tail -n 10
```

---

## 🎓 经验总结

### 关键教训

1. **Group-DRO不是万能的**：
   - 如果数据集本身难度差异大，Group-DRO可能加剧问题
   - 需要配合其他机制（如均衡采样、不同学习率）

2. **超参数敏感性**：
   - `group_dro_eta = 0.01`可能对许多任务都太大
   - 建议从0.001或更小开始

3. **渐进式引入新机制**：
   - 不要在一个stage同时引入多个新机制
   - Group-DRO和InfoMax应该分开逐步引入

4. **监控早期信号**：
   - 前5个epoch的趋势比最终结果更重要
   - 如果前5个epoch出现失衡迹象，立即停止

5. **数据集特性优先**：
   - 在设计训练策略前，先理解各数据集的特性
   - Fine数据集需要特殊处理（更多正则化、更强增强）

---

## 🔗 相关文档

- `阶段2-b训练内容说明.md` - Stage-2b训练目标和方法
- `阶段2-b参数说明.md` - Stage-2b参数监控指南
- `log/stage2b_improved.log` - 失败训练的完整日志
- `log/stage2a_mixed.log` - Stage-2a的成功训练日志

---

**报告完成时间**: 2025-11-07  
**诊断作者**: PhysioTouch Team  
**下一步行动**: 立即执行推荐方案，启动Phase 1训练

