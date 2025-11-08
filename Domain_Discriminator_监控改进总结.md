# Domain Discriminator 详细监控改进总结

**版本**: v2.0  
**日期**: 2025-11-07  
**改进目标**: 解决域判别器崩溃检测盲区

---

## 🎯 问题背景

### 发现的潜在风险

用户提出了一个非常重要的问题：

```
疑惑点：
  数据分布 = 1/3 传感器1 + 1/3 传感器2 + 1/3 传感器3
  domain_acc ≈ 1/3 (0.33)

会不会出现极端情况：
  判别器完全有偏，都完全预测对某一类，也造成1/3的结果？
```

### 问题分析

**两种情况，相同的 domain_acc = 33%**：

| 情况 | domain_acc | GelSight Acc | DIGIT Acc | DuraGel Acc | 诊断 |
|------|-----------|-------------|-----------|-------------|------|
| **真随机** | 33% | 33% | 33% | 33% | ✅ 健康 |
| **判别器崩溃** | 33% | 100% | 0% | 0% | ❌ 崩溃 |

**结论**: 仅监控整体 `domain_acc` 无法区分这两种情况！

---

## ✅ 解决方案

### 新增指标体系

| 指标 | 含义 | 作用 | 优先级 |
|------|------|------|--------|
| `domain_acc_gelsight` | GelSight识别率 | Per-class监控 | ⭐⭐⭐⭐⭐ |
| `domain_acc_digit` | DIGIT识别率 | Per-class监控 | ⭐⭐⭐⭐⭐ |
| `domain_acc_duragel` | DuraGel识别率 | Per-class监控 | ⭐⭐⭐⭐⭐ |
| `domain_acc_std` | Per-class acc标准差 | **崩溃检测（最重要）** | ⭐⭐⭐⭐⭐ |
| `domain_pred_ratio_0` | 预测为GelSight的比例 | 预测分布监控 | ⭐⭐⭐⭐ |
| `domain_pred_ratio_1` | 预测为DIGIT的比例 | 预测分布监控 | ⭐⭐⭐⭐ |
| `domain_pred_ratio_2` | 预测为DuraGel的比例 | 预测分布监控 | ⭐⭐⭐⭐ |
| `domain_entropy` | 预测分布熵 | 均匀度量化 | ⭐⭐⭐ |
| `domain_collapse_ratio` | 崩溃batch比例 | 整体健康度 | ⭐⭐⭐⭐⭐ |

---

## 📝 代码修改清单

### 1. `losses/infomax_share.py` ✅

**新增函数**: `compute_domain_metrics_detailed()`

```python
返回值：
{
    'domain_acc': float,  # 整体准确率（向后兼容）
    'domain_acc_gelsight': float,
    'domain_acc_digit': float,
    'domain_acc_duragel': float,
    'domain_acc_std': float,
    'domain_pred_ratio_0': float,
    'domain_pred_ratio_1': float,
    'domain_pred_ratio_2': float,
    'domain_entropy': float,
    'domain_is_collapsed': bool
}
```

**关键逻辑**：
- 分别计算每个传感器的识别准确率
- 计算标准差检测崩溃
- 统计预测分布
- 计算熵
- 综合判断是否崩溃

### 2. `Stage2_engine.py` ✅

**修改位置**：
- Line 27-31: 导入新函数
- Line 99-108: 添加详细指标累积变量
- Line 304-331: 训练循环中使用详细指标
- Line 410-437: 打印详细指标
- Line 452-471: 返回详细指标

- Line 531-540: 验证函数累积变量
- Line 578-604: 验证循环中使用详细指标
- Line 621-645: 验证打印详细指标
- Line 651-691: 验证返回详细指标

**新增输出示例**：
```
📊 Epoch 50 Training Summary:
   Domain probe accuracy: 33.20%
   [Domain Detailed] GelSight: 32.50% | DIGIT: 33.10% | DuraGel: 34.00%
   [Domain Detailed] Std: 0.0076 | Entropy: 1.0982 (max=1.099)
   [Domain Detailed] Pred Ratios: [0.330, 0.335, 0.335]
```

### 3. `Stage2_main.py` ✅

**修改位置**: Line 313-337

**新增功能**：
- 域判别器崩溃检测和告警
- 分级告警（Critical > 50%, Warning > 10%）

**告警输出示例**：
```
🚨🚨🚨 CRITICAL WARNING: Domain Discriminator Collapse! 🚨🚨🚨
   Collapse detected in 75.0% of validation batches!
   Per-class acc: GelSight=95.0%, DIGIT=5.0%, DuraGel=0.0%
   Std=0.4898 (should be < 0.05)
   Recommendation: Consider reducing lambda_im or stopping training
   Training may be producing degenerate representations!
```

### 4. `阶段2-b参数说明.md` ✅

**新增章节**（Line 185-453）：
- `domain_acc_gelsight/digit/duragel` - Per-Class准确率
- `domain_acc_std` - 标准差（崩溃检测）
- `domain_pred_ratio_0/1/2` - 预测分布
- `domain_entropy` - 预测熵
- `domain_collapse_ratio` - 崩溃比例

**新增内容**：
- 详细计算公式
- 期望值范围
- Wandb路径
- 异常检测规则
- 告警阈值

---

## 🔍 崩溃检测逻辑

### 检测标准

```python
判别器崩溃条件（任一满足）:
  1. domain_acc_std > 0.4
  2. 任一 domain_pred_ratio > 0.8
```

### 分级告警

| 级别 | 条件 | 输出 | 建议 |
|------|------|------|------|
| **Critical** | collapse_ratio > 0.5 | 🚨🚨🚨 | 降低lambda_im或停止训练 |
| **Warning** | collapse_ratio > 0.1 | ⚠️ | 密切监控 |
| **Normal** | collapse_ratio < 0.1 | - | 继续训练 |

---

## 📊 Wandb 新增指标路径

### 训练集

```
train/domain_acc_gelsight
train/domain_acc_digit
train/domain_acc_duragel
train/domain_acc_std
train/domain_pred_ratio_0
train/domain_pred_ratio_1
train/domain_pred_ratio_2
train/domain_entropy
train/domain_collapse_ratio
```

### 验证集

```
val/domain_acc_gelsight
val/domain_acc_digit
val/domain_acc_duragel
val/domain_acc_std
val/domain_pred_ratio_0
val/domain_pred_ratio_1
val/domain_pred_ratio_2
val/domain_entropy
val/domain_collapse_ratio
```

---

## 📈 监控策略

### 每个 Epoch 必查

- [ ] `val/domain_acc` 是否接近 33%
- [ ] `val/domain_acc_std` 是否 < 0.05  **← 最重要！**
- [ ] 三个 per-class acc 是否均衡

### 每 5 个 Epoch 检查

- [ ] `domain_entropy` 是否 > 1.05
- [ ] 预测分布是否均匀（都在 0.30-0.40）
- [ ] `domain_collapse_ratio` 是否 = 0

### 异常立即响应

| 异常 | 响应 |
|------|------|
| `domain_acc_std > 0.4` | 🚨 立即停止训练 |
| `collapse_ratio > 0.5` | 🚨 立即停止训练 |
| 任一 `per_class_acc > 0.9` | 🚨 立即停止训练 |
| 任一 `pred_ratio > 0.8` | 🚨 立即停止训练 |

---

## 🎯 预期效果

### 训练健康状态

```
Epoch 50 验证集：
  domain_acc: 33.2%  ← 接近随机
  domain_acc_gelsight: 32.5%  ← 均衡
  domain_acc_digit: 33.1%
  domain_acc_duragel: 34.0%
  domain_acc_std: 0.0076  ← 很小！
  domain_pred_ratio_0: 0.330  ← 均匀
  domain_pred_ratio_1: 0.335
  domain_pred_ratio_2: 0.335
  domain_entropy: 1.0982  ← 接近最大值 1.099
  domain_collapse_ratio: 0.0  ← 无崩溃
```

### 训练崩溃状态（会被检测到）

```
Epoch 50 验证集：
  domain_acc: 33.3%  ← 看起来正常！
  domain_acc_gelsight: 100.0%  ← 异常！
  domain_acc_digit: 0.0%
  domain_acc_duragel: 0.0%
  domain_acc_std: 0.5774  ← 🚨 崩溃！
  domain_pred_ratio_0: 1.0  ← 异常！
  domain_pred_ratio_1: 0.0
  domain_pred_ratio_2: 0.0
  domain_entropy: 0.0  ← 异常！
  domain_collapse_ratio: 1.0  ← 🚨 100%崩溃！

告警输出：
  🚨🚨🚨 CRITICAL WARNING: Domain Discriminator Collapse!
```

---

## ✅ 验证清单

训练前验证：

- [x] `losses/infomax_share.py` 新函数添加完成
- [x] `Stage2_engine.py` 训练函数修改完成
- [x] `Stage2_engine.py` 验证函数修改完成
- [x] `Stage2_main.py` 告警逻辑添加完成
- [x] `阶段2-b参数说明.md` 文档更新完成
- [ ] 代码 Linter 检查通过
- [ ] 运行 1 个 epoch 测试新指标输出
- [ ] 验证 Wandb 日志正确记录

---

## 🚀 下一步

1. **代码检查**：运行 linter 确保无语法错误
2. **测试运行**：运行 1-2 个 epoch 验证新指标输出
3. **Wandb 验证**：确认所有新指标都正确记录到 Wandb
4. **启动训练**：使用 `scripts/train_stage2b_phase1.sh` 启动完整训练

---

## 📖 相关文档

| 文档 | 描述 |
|------|------|
| `阶段2-b参数说明.md` | 完整的参数和指标说明（已更新 v2.0）|
| `Domain_Discriminator_监控改进总结.md` | 本文档 |
| `ReadMe/Best_Model_Selection_改进说明.md` | Best Model 选择改进 |
| `ReadMe/Group_DRO_修复说明.md` | Group-DRO 修复文档 |

---

**改进完成日期**: 2025-11-07  
**改进完成人**: AI Assistant  
**用户反馈**: 关键洞察，发现潜在盲区 ⭐⭐⭐⭐⭐

