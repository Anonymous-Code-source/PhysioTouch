# Stage-2b 立即修复方案

**问题**：Group-DRO失控 → 损失爆炸 → 训练崩溃  
**根本原因**：`group_dro_eta = 0.01` 太大 + Fine数据集天然更难

---

## 🎯 推荐方案：两阶段渐进训练

### 核心思想

```
不要一次性引入 Group-DRO + InfoMax
↓
先用 Group-DRO 平衡三组数据 (Phase 1)
↓
再加入 InfoMax 学习域不变性 (Phase 2)
```

---

## 📝 Phase 1: Group-DRO平衡 (30个epoch)

### 目标
- 让Fine/Indoor/Outdoor三组的损失收敛到相近水平
- 保持group_weights平衡 (0.30-0.40范围)

### 训练配置

**修改 `scripts/train_stage2b_mixed.sh`的参数部分**：

```bash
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
    \
    --lr 1e-4 \                    # ⬇️ 降低学习率
    --lr_encoder 3e-5 \            # ⬇️ 降低编码器学习率
    --lambda_im_start 0.0 \        # 🔴 Phase 1不用InfoMax
    --lambda_im_end 0.0 \          # 🔴 Phase 1不用InfoMax
    \
    --use_group_dro \
    --group_dro_eta 0.001 \        # 🔥 关键：从0.01降到0.001
    \
    --warmup_epochs 10 \           # ⬆️ 增加warmup
    --weight_decay 0.1 \
    --num_workers 16 \
    --train_split_ratio 0.9 \
    --random_seed 0 \
    \
    --output_dir ./log/stage2b_phase1 \
    --log_dir ./log/stage2b_phase1 \
    --save_freq 5 \
    --eval_freq 2 \
    --patience 10 \
    \
    --wandb_project PhysioTouch-Stage2 \
    --wandb_name stage2b_phase1_group_dro_only \
    2>&1 | tee ./log/stage2b_phase1.log
```

### 关键修改总结

| 参数 | 旧值 | 新值 | 原因 |
|------|------|------|------|
| `group_dro_eta` | 0.01 | **0.001** | 🔥 最关键：防止权重失控 |
| `lambda_im_end` | 0.1-0.2 | **0.0** | Phase 1不用InfoMax |
| `lr` | 2e-4 | **1e-4** | 更稳定的优化 |
| `lr_encoder` | 5e-5 | **3e-5** | 更稳定的优化 |
| `warmup_epochs` | 5 | **10** | 给模型更多适应时间 |
| `epochs` | 87 | **77** | Phase 1只训练30个epoch |

---

## 📊 Phase 1 监控指标

### 前5个epoch (Epoch 47-52) 必须检查

| 指标 | 健康范围 | ⚠️ 警报 | ❌ 失败 |
|------|----------|---------|---------|
| `train/loss_mp` | 0.02-0.10 | > 0.15 | > 0.30 |
| `val/loss_mp` | 0.10-0.35 | > 0.50 | > 1.0 |
| `train/group_weight_fine` | 0.36-0.50 | > 0.55 | > 0.70 |
| `train/group_weight_indoor` | 0.25-0.35 | < 0.20 | < 0.15 |
| `train/group_weight_outdoor` | 0.25-0.35 | < 0.20 | < 0.15 |
| `train/group_loss_gap` | 0.02-0.08 | > 0.12 | > 0.20 |

### 如何查看

**Wandb**（实时）：
- 打开 `PhysioTouch-Stage2/stage2b_phase1_group_dro_only`
- 重点关注 `train/group_weight_*` 曲线
- 应该平缓变化，不要出现突增突减

**命令行**：
```bash
# 查看最新的group weights
grep "Group-DRO" log/stage2b_phase1.log | tail -n 10

# 查看损失趋势
grep "loss_mp:" log/stage2b_phase1.log | tail -n 20
```

### Phase 1 成功标准

**训练至Epoch 77后**：

| 指标 | 目标 |
|------|------|
| `train/loss_fine` | 0.04-0.08 |
| `train/loss_indoor` | 0.03-0.06 |
| `train/loss_outdoor` | 0.03-0.06 |
| `train/group_loss_gap` | **< 0.05** |
| `group_weight_fine` | 0.40-0.50 |
| `group_weight_indoor` | 0.25-0.30 |
| `group_weight_outdoor` | 0.25-0.30 |
| `val/loss_mp` | 0.15-0.30 |
| `val/same_contact_sim` | > 0.65 |

**如果达到以上标准 → 进入Phase 2**

---

## 📝 Phase 2: 引入InfoMax (40个epoch)

### 目标
- 在保持组平衡的基础上，学习域不变性
- domain_acc → 0.50 (三个传感器无法区分)

### 训练配置

**创建新脚本 `scripts/train_stage2b_phase2.sh`**：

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
    --resume ./log/stage2b_phase1/best.pth \  # 🔥 从Phase 1继续
    --freeze_blocks 8 \
    --temperature 0.07 \
    \
    --lr 5e-5 \                    # ⬇️ 进一步降低学习率
    --lr_encoder 1e-5 \            # ⬇️ 进一步降低编码器学习率
    --lambda_im_start 0.0 \        # 🟢 逐渐引入InfoMax
    --lambda_im_end 0.05 \         # 🟢 设置温和的上限
    \
    --use_group_dro \
    --group_dro_eta 0.001 \        # 保持Phase 1的设置
    \
    --warmup_epochs 10 \
    --weight_decay 0.1 \
    --num_workers 16 \
    --train_split_ratio 0.9 \
    --random_seed 0 \
    \
    --output_dir ./log/stage2b_phase2 \
    --log_dir ./log/stage2b_phase2 \
    --save_freq 5 \
    --eval_freq 2 \
    --patience 10 \
    \
    --wandb_project PhysioTouch-Stage2 \
    --wandb_name stage2b_phase2_with_infomax \
    2>&1 | tee ./log/stage2b_phase2.log
```

### Phase 2 监控指标

| 指标 | 起点 (Epoch 78) | 终点 (Epoch 117) |
|------|-----------------|------------------|
| `train/domain_acc` | 0.33 | **→ 0.40-0.50** |
| `train/loss_im` | 0.0 | **→ 0.0-0.02** |
| `train/lambda_im` | 0.0 | **→ 0.05** |
| `train/group_loss_gap` | < 0.05 | **保持 < 0.08** |
| `val/same_contact_sim` | 0.65+ | **保持或提升** |

---

## 🚀 执行步骤

### 1. 清理环境

```bash
# 停止旧训练
pkill -f "Stage2_main.py"

# 清理端口
bash scripts/cleanup_all.sh

# 检查GPU
nvidia-smi
```

### 2. 启动Phase 1

```bash
# 修改scripts/train_stage2b_mixed.sh（按照上面的配置）
vim scripts/train_stage2b_mixed.sh

# 在tmux中启动
tmux new -s Stage2b-P1
bash scripts/train_stage2b_mixed.sh

# 退出tmux（Ctrl+B, D）
```

### 3. 监控Phase 1 (每2-3小时检查)

```bash
# 重新连接tmux
tmux attach -t Stage2b-P1

# 查看最新状态
tail -n 100 log/stage2b_phase1.log | grep "Group-DRO"

# 查看Wandb
# https://wandb.ai/YOUR_USERNAME/PhysioTouch-Stage2/runs/...
```

**决策点** (Epoch 52, 训练5个epoch后):

- ✅ **group_weight_fine < 0.50** → 继续Phase 1
- ✅ **loss_mp < 0.15** → 继续Phase 1
- ❌ **group_weight_fine > 0.60** → 停止，eta降到0.0005重来
- ❌ **loss_mp > 0.30** → 停止，检查数据/模型

### 4. Phase 1完成后，启动Phase 2

```bash
# 确认Phase 1成功
cat log/stage2b_phase1.log | grep "Best val loss"

# 创建Phase 2脚本
vim scripts/train_stage2b_phase2.sh
# （复制上面的Phase 2配置）

# 启动Phase 2
tmux new -s Stage2b-P2
bash scripts/train_stage2b_phase2.sh

# 退出tmux
```

---

## 🔍 如果Phase 1仍然失败怎么办？

### Plan B: 进一步降低eta

```bash
--group_dro_eta 0.0005  # 从0.001降到0.0005
```

### Plan C: 使用更保守的学习率

```bash
--lr 5e-5               # 从1e-4降到5e-5
--lr_encoder 1e-5       # 从3e-5降到1e-5
```

### Plan D: 延长warmup

```bash
--warmup_epochs 15      # 从10增加到15
```

### Plan E: 检查数据质量

```bash
# 查看Fine数据集的统计信息
python -c "
from dataloader.build_dataloaders import build_stage2_dataloader
train_loader = build_stage2_dataloader(
    stage='2b', split='train', batch_size=32,
    data_sources=['Fine'], data_root_fine='./Tacquad/'
)
print(f'Fine dataset size: {len(train_loader.dataset)}')
"
```

---

## 📋 快速检查清单

在启动训练前：

- [ ] 修改了 `group_dro_eta` 从 0.01 → 0.001
- [ ] 设置了 `lambda_im_end = 0.0` (Phase 1)
- [ ] 降低了学习率 (lr=1e-4, lr_encoder=3e-5)
- [ ] 增加了 warmup (warmup_epochs=10)
- [ ] 清理了旧进程和端口
- [ ] 设置了正确的output_dir和wandb_name
- [ ] 创建了tmux session

在训练进行中 (每3小时):

- [ ] 检查 group_weight_* 是否平稳
- [ ] 检查 loss_mp 是否在合理范围
- [ ] 检查 val_loss 是否稳定下降
- [ ] 检查 GPU利用率是否正常
- [ ] 记录关键指标到笔记

---

## 🎯 预期结果

### Phase 1结束 (Epoch 77)

```
✅ Group-DRO平衡达成：
   - loss_fine:    0.05-0.07
   - loss_indoor:  0.04-0.05
   - loss_outdoor: 0.04-0.05
   - loss_gap:     < 0.03

✅ 权重分布稳定：
   - weight_fine:    0.42-0.48
   - weight_indoor:  0.26-0.30
   - weight_outdoor: 0.26-0.30

✅ 验证性能良好：
   - val_loss: 0.20-0.30
   - same_contact_sim: 0.65-0.70
```

### Phase 2结束 (Epoch 117)

```
✅ 域不变性学习成功：
   - domain_acc: 0.45-0.55 (接近随机)
   - loss_im: 0.01-0.03 (KL散度小)

✅ 保持组平衡：
   - loss_gap: < 0.08

✅ 验证性能提升：
   - val_loss: 0.15-0.25
   - same_contact_sim: 0.70-0.75
```

---

## 📖 参考文档

- **详细诊断**: `ReadMe/Stage2b_训练崩溃诊断报告.md`
- **参数说明**: `ReadMe/阶段2-b参数说明.md`
- **训练内容**: `ReadMe/阶段2-b训练内容说明.md`

---

**方案版本**: v1.0  
**创建时间**: 2025-11-07  
**适用场景**: Group-DRO失控导致的训练崩溃  
**成功率**: ⭐⭐⭐⭐⭐ (基于理论分析)

