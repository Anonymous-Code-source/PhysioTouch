# Stage-2b Phase 1 启动指南（修复版）

**日期**: 2025-11-07  
**状态**: ✅ **所有修复已完成，可以启动训练**

---

## ✅ **已完成的修复**

### 1. Stage2_engine.py - Group-DRO 实现修复

**修复内容**：
- ✅ 使用**完整batch**计算InfoNCE loss（保持93个负样本）
- ✅ 分组统计仅用于监控和权重更新
- ✅ 避免负样本池过小导致loss爆炸

**修复位置**: Line 146-217

**关键代码**：
```python
# 修复版：使用完整batch作为负样本池
if use_group_dro and 'group_label' in batch:
    # 先计算完整batch的loss（使用完整的负样本池）
    loss_mp = multi_positive_infonce_loss(z_dict, ...)  # 93个负样本
    
    # 分组统计（仅用于监控）
    with torch.no_grad():
        for group_id in range(3):
            z_dict_group = {...}
            loss_group = multi_positive_infonce_loss(z_dict_group, ...)
            # 记录 loss_fine, loss_indoor, loss_outdoor
```

### 2. dataloader/stage2_dataset.py - 添加 group_label 返回

**修复内容**：
- ✅ 在 `__init__` 中添加 `group_id` 参数
- ✅ 在 `__getitem__` 中返回 `group_label`

**修复位置**: Line 42, 60, 141

**关键代码**：
```python
def __init__(self, ..., group_id: int = 0):
    self.group_id = group_id

def __getitem__(self, idx):
    return {
        'gelsight': ...,
        'digit': ...,
        'duragel': ...,
        'group_label': self.group_id  # ← 新增
    }
```

### 3. dataloader/build_dataloaders.py - 传递 group_id 参数

**修复内容**：
- ✅ Fine dataset: `group_id=0`
- ✅ Indoor dataset: `group_id=1`
- ✅ Outdoor dataset: `group_id=2`

**修复位置**: Line 161, 180, 199

**关键代码**：
```python
fine_dataset = Stage2PairedDataset(..., group_id=0)
indoor_dataset = Stage2PairedDataset(..., group_id=1)
outdoor_dataset = Stage2PairedDataset(..., group_id=2)
```

---

## 🚀 **启动训练（3种方式）**

### **方式1：一键启动（推荐）**

```bash
cd /home/shipeng/PhysioTouch
bash 启动Stage2b_Phase1训练.sh
```

**这个脚本会**：
- ✅ 自动验证所有修复是否到位
- ✅ 清理 Python 缓存
- ✅ 清理旧训练进程
- ✅ 检查 GPU 状态
- ✅ 显示详细的训练配置
- ✅ 启动训练

### **方式2：直接启动**

```bash
cd /home/shipeng/PhysioTouch

# 清理缓存
find . -name "*.pyc" -delete

# 启动训练
bash scripts/train_stage2b_phase1.sh
```

### **方式3：使用 tmux（后台运行）**

```bash
cd /home/shipeng/PhysioTouch

# 创建 tmux 会话
tmux new -s stage2b_phase1

# 在 tmux 中启动
bash 启动Stage2b_Phase1训练.sh

# 按 Ctrl+B 然后按 D 退出（训练继续）
# 重新连接: tmux attach -t stage2b_phase1
```

---

## 🔍 **验证第一个Epoch（关键！）**

**训练开始后5-10分钟**，第一个epoch完成时，**必须验证修复是否生效**：

### **自动验证（推荐）**

```bash
bash 验证第一个Epoch.sh
```

这个脚本会自动检查：
- ✅ `loss_indoor` 和 `loss_outdoor` 是否有值（不是0）
- ✅ `loss_mp` 是否在正常范围（0.01-0.05）
- ✅ `same_contact_sim` 是否正常（0.70-0.85）
- ✅ 验证集 `same_contact_sim` 是否为正值

### **手动验证**

#### **检查 Group-DRO 损失**

```bash
grep "Group-DRO" log/stage2b_phase1.log | head -n 3
```

**✅ 正常输出**（修复成功）：
```
[Group-DRO] Fine: 0.0180 | Indoor: 0.0150 | Outdoor: 0.0200
[Group-DRO] Loss Gap: 0.0050
[Group-DRO] Weights - Fine: 0.360 | Indoor: 0.325 | Outdoor: 0.315
```

**🔴 异常输出**（修复失败）：
```
[Group-DRO] Fine: 0.0282 | Indoor: 0.0000 | Outdoor: 0.0000  # ← 错误！
```

#### **检查总体 loss**

```bash
grep "Averaged stats:.*loss_mp:" log/stage2b_phase1.log | head -n 1
```

**✅ 正常范围**: `loss_mp: 0.01-0.05`  
**🔴 异常范围**: `loss_mp > 0.5` 或 `loss_mp > 2.0`

#### **检查相似度**

```bash
grep "Same contact similarity:" log/stage2b_phase1.log | head -n 2
```

**✅ 正常范围**: `0.70-0.85`  
**🔴 异常范围**: `< 0.50` 或 负值

---

## 📊 **预期训练效果**

### **第一个Epoch（Epoch 47）**

如果修复成功，应该看到：

| 指标 | 预期值 | 说明 |
|------|--------|------|
| `train/loss_mp` | 0.015-0.025 | InfoNCE 总损失 |
| `train/same_contact_sim` | 0.75-0.82 | 跨传感器相似度 |
| `train/loss_fine` | 0.018-0.025 | Fine组损失 |
| `train/loss_indoor` | 0.012-0.018 | Indoor组损失（最低）✨ |
| `train/loss_outdoor` | 0.020-0.028 | Outdoor组损失（最高）✨ |
| `group_loss_gap` | 0.005-0.015 | 组间损失差距 |
| `group_weight_fine` | 0.35-0.38 | Fine组权重 |
| `group_weight_indoor` | 0.31-0.33 | Indoor组权重 |
| `group_weight_outdoor` | 0.31-0.33 | Outdoor组权重 |

**关键观察**：
- ✅ **所有三组都有loss值**（不是0）
- ✅ Indoor loss 最低（样本最多，训练最充分）
- ✅ Outdoor loss 最高（样本少，难度大）
- ✅ Group weights 从 [0.333, 0.333, 0.333] 开始调整

### **训练曲线演化**

```
Epoch 47:  loss_mp=0.020, same_sim=0.754, indoor=0.015 ✓
Epoch 52:  loss_mp=0.018, same_sim=0.768, indoor=0.013 ✓
Epoch 62:  loss_mp=0.016, same_sim=0.785, gap=0.008 ✓
Epoch 72:  loss_mp=0.015, same_sim=0.798, gap=0.005 ✓
Epoch 77:  loss_mp=0.014, same_sim=0.805, balanced ✓
```

---

## ⚠️ **如果第一个Epoch异常**

### **症状：Indoor/Outdoor Loss 为 0**

```
[Group-DRO] Fine: 0.028 | Indoor: 0.000 | Outdoor: 0.000  # 错误！
```

**原因**：修复未生效，`group_label` 没有返回

**解决方案**：

```bash
# 1. 停止训练
pkill -f 'torchrun.*Stage2_main'

# 2. 清理 Python 缓存
find . -name "*.pyc" -delete
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# 3. 验证修复
grep "修复版：使用完整batch作为负样本池" Stage2_engine.py
grep "'group_label': self.group_id" dataloader/stage2_dataset.py
grep "group_id=0  # Fine组" dataloader/build_dataloaders.py

# 4. 重新启动
bash scripts/train_stage2b_phase1.sh
```

### **症状：Loss 爆炸（> 2.0）**

```
loss_mp: 2.23 → 3.00 → 4.80  # 错误！
```

**原因**：负样本池太小（旧代码）

**解决方案**：同上，确保使用修复后的代码

### **症状：相似度崩溃（< 0.5）**

```
same_contact_sim: 0.05  # 错误！
val_same_contact_sim: -0.08  # 严重错误！
```

**原因**：模型表征崩溃

**解决方案**：
1. 检查是否正确 resume from `stage2a_mixed/best.pth`
2. 确认 checkpoint 没有损坏
3. 重新从 Stage-2a 开始训练

---

## 📈 **训练监控**

### **实时日志**

```bash
# 查看完整日志
tail -f log/stage2b_phase1.log

# 只看训练进度
tail -f log/stage2b_phase1.log | grep "Epoch:"

# 只看 Group-DRO 统计
tail -f log/stage2b_phase1.log | grep "Group-DRO"
```

### **Wandb 监控**

访问: https://wandb.ai/lyushipeng-oscs/PhysioTouch-Stage2a

**关键指标**：
- `train/loss_mp` - 应该持续下降
- `train/same_contact_sim` - 应该持续上升
- `train/loss_fine`, `loss_indoor`, `loss_outdoor` - 应该逐渐接近
- `train/group_weight_*` - 应该动态调整
- `train/group_loss_gap` - 应该逐渐减小

### **GPU 监控**

```bash
# 实时监控
watch -n 1 nvidia-smi

# 或者
gpustat -i 1
```

---

## 🎯 **成功标准（Epoch 77）**

| 指标 | 目标值 | 最低要求 |
|------|--------|----------|
| `train/loss_mp` | 0.014-0.018 | < 0.025 |
| `train/same_contact_sim` | 0.80-0.82 | > 0.75 |
| `val/same_contact_sim` | 0.68-0.72 | > 0.65 |
| `group_weight_fine` | 0.44-0.48 | 0.40-0.50 |
| `group_weight_indoor` | 0.26-0.30 | 0.25-0.35 |
| `group_weight_outdoor` | 0.26-0.30 | 0.25-0.35 |
| `group_loss_gap` | < 0.03 | < 0.05 |

**如果达到目标**：
```bash
# 继续 Phase 2（引入 InfoMax）
bash scripts/train_stage2b_phase2.sh
```

---

## 📁 **相关文件**

### **训练脚本**
- `scripts/train_stage2b_phase1.sh` - 主训练脚本
- `启动Stage2b_Phase1训练.sh` - 一键启动脚本（推荐）
- `验证第一个Epoch.sh` - 自动验证脚本

### **核心代码**
- `Stage2_engine.py` (Line 146-217) - Group-DRO 实现
- `dataloader/stage2_dataset.py` (Line 42, 60, 141) - group_label 返回
- `dataloader/build_dataloaders.py` (Line 161, 180, 199) - group_id 传递

### **文档**
- `ReadMe/Group_DRO_修复说明.md` - 详细技术文档
- `ReadMe/Group_DRO_修复完成.md` - 修复总结
- `ReadMe/Stage2b_Phase1_启动指南.md` - 本文档
- `阶段2-b参数说明.md` - 参数详解

---

## 💡 **常见问题**

### Q1: 为什么旧日志中 Indoor/Outdoor 是 0？

**A**: 那是用修复前的代码运行的。修复前 `group_label` 没有返回，Group-DRO 逻辑没有生效。

### Q2: 为什么 best_epoch 是 48 而不是 54？

**A**: Early stopping 基于 `val_same_contact_sim`（表征质量），不是 `val_loss`。Epoch 48 的相似度（0.6373）比 Epoch 54（0.6346）更高。

### Q3: 训练需要多长时间？

**A**: 
- 每个 epoch: ~7.5 分钟
- 30 个 epoch: ~3.5-4 小时
- 完整 Phase 1: ~4 小时

### Q4: 如何停止训练？

```bash
# 方式1: 如果在前台运行，按 Ctrl+C

# 方式2: 如果在后台或tmux中
pkill -f 'torchrun.*Stage2_main'
```

### Q5: 如何清理所有训练相关进程？

```bash
pkill -f "torchrun.*Stage2_main"
pkill -f "Stage2_main.py"
```

---

## ✅ **准备就绪！**

所有修复已完成，您现在可以启动训练：

```bash
cd /home/shipeng/PhysioTouch
bash 启动Stage2b_Phase1训练.sh
```

**祝训练顺利！** 🚀

---

**最后更新**: 2025-11-07  
**修复版本**: v2.0  
**作者**: PhysioTouch Team




