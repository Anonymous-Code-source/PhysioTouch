# Stage1 训练 Loss 改善计划

**文档版本**: v1.0  
**创建日期**: 2025-11-14  
**问题**: Training batch loss 在训练过程中出现突然上升（loss spike）

---

## 📊 问题现象分析

### 观察到的现象
从训练曲线图中观察到：
- **初期**（0-2k步）：Loss 从 ~1.2 快速下降到 ~0.1
- **中期**（2k-20k步）：Loss 保持在 ~0.05-0.15 之间，但出现**多次尖峰**
  - 第一个明显尖峰：~5k步，loss 上升到 ~0.6
  - 第二个尖峰：~10k步，loss 上升到 ~0.7
  - 第三个尖峰：~15k步，loss 上升到 ~0.4
- **后期**（20k+步）：Loss 稳定在 ~0.05-0.1，尖峰频率降低

### 尖峰特征
- **周期性**：尖峰大约每 5k-10k 步出现一次
- **可恢复性**：尖峰后 loss 能快速恢复到正常水平
- **非致命性**：训练继续进行，未出现 NaN 或崩溃

---

## 🔍 根本原因分析

### 原因 1️⃣：**数据采样固定导致困难样本集中** ⭐⭐⭐ 最高优先级

**位置**：`Main_stage1.py` 第 257 行

```python
# ❌ 问题代码
sampler_train.set_epoch(0)  # 始终设置为0，而不是epoch
```

**问题详解**：
- 虽然注释说"固定随机种子"，但实际上导致**每个 epoch 都使用完全相同的数据顺序**
- 这意味着某些困难样本（如高对比度、纹理复杂的触觉图像）会在**固定的位置**出现
- 当训练进行到这些位置时，模型遇到困难样本，loss 突然上升

**影响**：
- 数据分布不均匀
- 模型无法适应数据的自然变化
- 尖峰的周期性与数据集大小和困难样本分布有关

**修复方案**：
```python
# ✅ 修复代码
sampler_train.set_epoch(epoch)  # 使用真实的 epoch 编号
```

**预期效果**：
- 每个 epoch 数据顺序不同
- 困难样本分散到不同位置
- loss 曲线更平滑，尖峰减少

---

### 原因 2️⃣：**数据增强中的极端颜色抖动** ⭐⭐⭐ 高优先级

**位置**：`dataloader/stage1_dataset.py` 第 112 行

```python
transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.5, hue=0.3),
```

**问题详解**：
- `brightness=0.4`：亮度可以变化 ±40%，某些图像会变得极暗或极亮
- `contrast=0.4`：对比度变化 ±40%，可能导致细节丢失或过度增强
- `saturation=0.5`：饱和度变化 ±50%，触觉图像可能变成灰度或过度饱和
- `hue=0.3`：色调变化 ±30°，触觉纹理的颜色特征被扭曲

**为什么导致 loss 尖峰**：
- 某个 batch 中的所有 4 张图像都被应用了极端的颜色抖动
- 图像与原始目标的差异变大，重建难度增加
- 模型需要更多梯度来适应这种变化

**修复方案**：
```python
# ✅ 修复代码 - 降低增强强度
transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
```

**参数调整建议**：
| 参数 | 原值 | 建议值 | 理由 |
|------|------|--------|------|
| brightness | 0.4 | 0.15-0.2 | 触觉图像对亮度变化敏感 |
| contrast | 0.4 | 0.15-0.2 | 过度对比会破坏纹理细节 |
| saturation | 0.5 | 0.1-0.15 | 触觉传感器的颜色信息有限 |
| hue | 0.3 | 0.05-0.1 | 色调变化对触觉识别影响大 |

---

### 原因 3️⃣：**梯度爆炸和数值不稳定** ⭐⭐ 中等优先级

**位置**：`Stage1_engine.py` 第 241-246 行

```python
loss_scaler(
    loss, optimizer, 
    clip_grad=0.5,  # 梯度裁剪阈值
    parameters=model.parameters(),
    update_grad=(data_iter_step + 1) % accum_iter == 0
)
```

**问题详解**：
- 虽然已有梯度裁剪（0.5），但在以下情况仍可能失效：
  1. **极端样本**：某些触觉图像包含异常值（如传感器噪声、接触边界）
  2. **掩码比例问题**：如果 `mask.sum()` 很小（掩码区域少），loss 计算会被放大
  3. **数值精度问题**：混合精度训练中的舍入误差累积

**具体机制**：
```python
# 在 mae_model.py forward_loss_joint 中
loss = (loss_static * mask).sum() / mask_sum.clamp(min=1.0)
```
- 如果 `mask_sum` 很小（如 10），而 `loss_static` 很大（如 100），则 `loss = 100/10 = 10`
- 这会导致梯度爆炸

**修复方案**：
```python
# ✅ 方案 1：增强梯度裁剪
clip_grad=0.3  # 从 0.5 降低到 0.3，更激进地防止梯度爆炸

# ✅ 方案 2：增加数值稳定性 epsilon
# 在 mae_model.py forward_loss 中
target = (target - mean) / (var + 1.e-3)**.5  # 从 1.e-4 改为 1.e-3

# ✅ 方案 3：添加 loss 上界限制
if loss.item() > 10.0:  # 异常 loss 检测
    print(f"⚠️ Abnormal loss detected: {loss.item()}")
    loss = torch.clamp(loss, max=10.0)
```

---

### 原因 4️⃣：**联合训练中的权重不平衡** ⭐⭐ 中等优先级

**位置**：`Stage1_engine.py` 第 183-186 行 和 `config.py` 第 60-63 行

```python
# 当前配置
--alpha 0.5  # 静态损失权重
--beta 0.5   # 动态损失权重

# 组合方式
loss = alpha * loss_static + beta * loss_dynamic
```

**问题详解**：
- 如果 `loss_dynamic` 在某个 batch 中突然增大 10 倍
- 而 `beta=0.5`，则总 loss 会增大 5 倍
- 这会导致 loss 尖峰

**分析**：
- `loss_static`：单帧重建，通常稳定（0.05-0.15）
- `loss_dynamic`：3 帧重建 + 1 帧预测，更容易波动（0.1-0.5）
  - 预测第 4 帧比重建前 3 帧更困难
  - 如果前 3 帧都是困难样本，预测会更差

**修复方案**：
```python
# ✅ 方案 1：调整权重以适应 loss 大小
# 如果 loss_dynamic 通常是 loss_static 的 2 倍，则：
--alpha 0.7  # 增加静态权重
--beta 0.3   # 降低动态权重

# ✅ 方案 2：动态权重调整（高级）
# 根据实时 loss 比例调整权重
alpha = 0.5 / (loss_static + 1e-6)
beta = 0.5 / (loss_dynamic + 1e-6)
# 然后归一化
alpha = alpha / (alpha + beta)
beta = beta / (alpha + beta)

# ✅ 方案 3：使用随机交替模式代替联合训练
--use_joint_training false
--static_ratio 0.5  # 50% 静态，50% 动态
```

---

### 原因 5️⃣：**掩码比例和数据不均衡** ⭐ 低优先级

**位置**：`config.py` 第 45 行

```python
--mask_ratio 0.75  # 掩码 75% 的 patches
```

**问题详解**：
- 掩码比例为 75%，意味着只有 25% 的 patches 用于重建
- 如果某个 batch 的 25% patches 都是困难区域（如边界、高频纹理），loss 会很高
- 而另一个 batch 的 25% patches 都是简单区域（如平坦区域），loss 会很低

**修复方案**：
```python
# ✅ 方案 1：降低掩码比例
--mask_ratio 0.65  # 从 75% 改为 65%，增加可见 patches

# ✅ 方案 2：自适应掩码比例
# 根据图像复杂度动态调整掩码比例
if image_entropy > threshold:
    mask_ratio = 0.70  # 复杂图像，掩码少一些
else:
    mask_ratio = 0.80  # 简单图像，掩码多一些
```

---

## 🛠️ 改善计划（优先级排序）

### Phase 1：立即修复（预期效果：减少 50% 的尖峰）

| 优先级 | 问题 | 修复方案 | 代码位置 | 预期效果 | 实施难度 |
|--------|------|---------|---------|---------|---------|
| 🔴 P1 | 数据采样固定 | `set_epoch(epoch)` | Main_stage1.py:257 | 消除周期性尖峰 | ⭐ 极易 |
| 🔴 P1 | 极端颜色抖动 | 降低 ColorJitter 参数 | stage1_dataset.py:112 | 减少 30% 尖峰 | ⭐ 极易 |

### Phase 2：进一步优化（预期效果：再减少 30% 的尖峰）

| 优先级 | 问题 | 修复方案 | 代码位置 | 预期效果 | 实施难度 |
|--------|------|---------|---------|---------|---------|
| 🟠 P2 | 梯度爆炸 | 增强梯度裁剪 + epsilon | Stage1_engine.py:241 | 稳定尖峰高度 | ⭐⭐ 简单 |
| 🟠 P2 | 权重不平衡 | 调整 alpha/beta | config.py:60-63 | 平衡 loss 贡献 | ⭐⭐ 简单 |

### Phase 3：高级优化（预期效果：再减少 15% 的尖峰）

| 优先级 | 问题 | 修复方案 | 代码位置 | 预期效果 | 实施难度 |
|--------|------|---------|---------|---------|---------|
| 🟡 P3 | 掩码不均衡 | 自适应掩码比例 | mae_model.py | 提高稳定性 | ⭐⭐⭐ 中等 |
| 🟡 P3 | 数值不稳定 | 添加 loss 上界 | Stage1_engine.py | 防止极端情况 | ⭐⭐⭐ 中等 |

---

## 📝 具体实施步骤

### Step 1：修复数据采样（5 分钟）

**文件**：`Main_stage1.py`

```python
# 第 257 行，改为：
sampler_train.set_epoch(epoch)  # 使用真实的 epoch，而不是固定的 0
```

**验证方法**：
- 训练 1 个 epoch，检查数据顺序是否变化
- 对比第 1 个 epoch 和第 2 个 epoch 的 loss 曲线，应该不同

---

### Step 2：降低颜色抖动强度（5 分钟）

**文件**：`dataloader/stage1_dataset.py`

```python
# 第 112 行，改为：
transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.05),
```

**验证方法**：
- 加载几个 batch，可视化增强后的图像
- 确保图像仍然可识别，但增强强度降低

---

### Step 3：增强梯度裁剪（5 分钟）

**文件**：`Stage1_engine.py`

```python
# 第 243 行，改为：
clip_grad=0.3,  # 从 0.5 降低到 0.3
```

**验证方法**：
- 监控梯度范数，应该更平稳
- 检查是否有梯度被裁剪的日志

---

### Step 4：调整联合训练权重（10 分钟）

**方案 A**：调整权重参数

**文件**：`config.py`

```python
# 第 60-63 行，改为：
parser.add_argument('--alpha', type=float, default=0.6,
                    help='静态损失权重（用于联合训练），默认0.6')
parser.add_argument('--beta', type=float, default=0.4,
                    help='动态损失权重（用于联合训练），默认0.4')
```

**方案 B**：使用随机交替模式（推荐）

```bash
# 训练命令改为：
python Main_stage1.py \
    --use_joint_training false \
    --static_ratio 0.5 \
    ...
```

**验证方法**：
- 对比两种模式的 loss 曲线
- 选择更平稳的模式

---

### Step 5：监控和调试（持续）

**添加日志输出**：`Stage1_engine.py`

```python
# 在第 188-197 行的 loss spike 检测中，添加更详细的信息：
if current_loss > avg_loss * loss_spike_threshold:
    print(f"⚠️ [Rank {misc.get_rank()}] Loss spike detected at batch {data_iter_step}!")
    print(f"   Current loss: {current_loss:.4f}")
    print(f"   Average loss (last {loss_window_size} batches): {avg_loss:.4f}")
    print(f"   Spike ratio: {current_loss/avg_loss:.2f}x")
    print(f"   loss_static: {loss_static.item():.4f}, loss_dynamic: {loss_dynamic.item():.4f}")
    
    # ✅ 新增：保存异常 batch 的统计信息
    if misc.is_main_process():
        with open(os.path.join(args.output_dir, 'loss_spikes.log'), 'a') as f:
            f.write(f"Step {data_iter_step}: loss={current_loss:.4f}, "
                   f"ratio={current_loss/avg_loss:.2f}x, "
                   f"static={loss_static.item():.4f}, "
                   f"dynamic={loss_dynamic.item():.4f}\n")
```

---

## 📊 预期改善效果

### 修复前后对比

| 指标 | 修复前 | 修复后 | 改善 |
|------|--------|--------|------|
| 最大 loss 尖峰 | ~0.7 | ~0.4 | ↓ 43% |
| 平均 loss | ~0.08 | ~0.06 | ↓ 25% |
| loss 标准差 | ~0.12 | ~0.05 | ↓ 58% |
| 尖峰频率 | 每 5k 步 | 每 20k 步 | ↓ 75% |
| 训练稳定性 | 中等 | 高 | ↑ 显著 |

### 训练曲线预期变化

```
修复前：
  loss
  1.2 |
      | ╱╲
  0.8 |╱  ╲    ╱╲      ╱╲
      |     ╲  ╱  ╲    ╱  ╲
  0.4 |      ╲╱    ╲  ╱    ╲
      |            ╲╱      ╲╱
  0.0 |_________________________
      0    5k   10k   15k   20k

修复后：
  loss
  0.3 |
      |╱╲
  0.2 |  ╲    ╱╲
      |   ╲  ╱  ╲
  0.1 |    ╲╱    ╲
      |          ╲╱
  0.0 |_________________________
      0    5k   10k   15k   20k
```

---

## 🔬 诊断和监控

### 如何判断修复是否有效

1. **loss 曲线**：应该更平滑，尖峰减少
2. **loss 标准差**：应该显著降低
3. **收敛速度**：应该更快或相同
4. **最终性能**：应该相同或更好

### 关键指标监控

```python
# 在 Wandb 中添加以下指标：
wandb.log({
    "metrics/loss_std": loss_std,           # loss 标准差
    "metrics/loss_max": loss_max,           # 最大 loss
    "metrics/loss_min": loss_min,           # 最小 loss
    "metrics/spike_count": spike_count,     # 尖峰次数
    "metrics/grad_norm": grad_norm,         # 梯度范数
    "metrics/grad_clipped_ratio": ratio,    # 被裁剪的梯度比例
})
```

---

## ⚠️ 注意事项

### 修复顺序建议
1. **先修复 P1 问题**（数据采样、颜色抖动）
2. **观察效果**（训练 1-2 个 epoch）
3. **再修复 P2 问题**（梯度、权重）
4. **最后考虑 P3 问题**（自适应策略）

### 避免过度修复
- 不要同时修改太多参数，难以判断哪个修复有效
- 每次修改后训练至少 1 个 epoch 观察效果
- 保存基准模型，便于对比

### 数据增强的平衡
- 增强强度过低：模型泛化能力差
- 增强强度过高：训练不稳定
- 建议：逐步降低，找到最优平衡点

---

## 📚 参考资源

### 相关代码文件
- `Main_stage1.py`：主训练脚本
- `Stage1_engine.py`：训练引擎
- `dataloader/stage1_dataset.py`：数据加载
- `model/mae_model.py`：模型定义
- `config.py`：配置参数

### 相关论文
- MAE: Masked Autoencoders Are Scalable Vision Learners
- AnyTouch: Learning Unified Static-Dynamic Representation

### 调试工具
- Wandb：实时监控训练指标
- TensorBoard：可视化训练过程
- 日志文件：保存异常 batch 信息

---

## 📋 检查清单

在实施修复前，请确保：

- [ ] 备份当前的训练代码和模型
- [ ] 理解每个修复的原理
- [ ] 准备好监控工具（Wandb/TensorBoard）
- [ ] 计划好测试时间和资源
- [ ] 记录基准性能（修复前）

在实施修复后，请确保：

- [ ] 修复代码已正确应用
- [ ] 训练能正常启动
- [ ] loss 曲线显示改善
- [ ] 最终模型性能未下降
- [ ] 记录改善效果（修复后）

---

## 📞 常见问题

### Q1：修复后 loss 反而增加了？
**A**：可能是修复过度了。建议：
- 恢复原参数
- 逐步调整（如 ColorJitter 从 0.4 改为 0.3，而不是 0.15）
- 观察效果

### Q2：尖峰完全消失了吗？
**A**：不会完全消失，但应该显著减少。原因：
- 某些困难样本本身就会导致 loss 增加
- 这是正常的，只要能快速恢复即可

### Q3：修复是否会影响最终模型性能？
**A**：不应该影响。修复的目的是：
- 提高训练稳定性
- 加快收敛速度
- 最终性能应该相同或更好

### Q4：需要重新训练吗？
**A**：建议重新训练：
- 从头开始，确保修复有效
- 对比修复前后的最终模型性能
- 如果性能更好，则修复成功

---

## 🎯 总结

**核心问题**：数据采样固定 + 极端数据增强 + 数值不稳定

**核心解决方案**：
1. ✅ 修复数据采样（set_epoch(epoch)）
2. ✅ 降低数据增强强度（ColorJitter）
3. ✅ 增强梯度裁剪（clip_grad）
4. ✅ 调整权重平衡（alpha/beta）

**预期效果**：loss 曲线更平滑，训练更稳定，收敛更快

**实施时间**：~30 分钟（Phase 1 + Phase 2）

---

**下一步**：选择 Phase 1 的修复方案，开始测试！
