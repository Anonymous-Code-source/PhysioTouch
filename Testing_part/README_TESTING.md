# 🧪 Stage-2b Phase-1 模型测试套件

本测试套件用于评估 Stage-2b Phase-1 训练出的模型质量，帮助您决定是否需要进行 Phase-2 训练。

---

## 📋 目录

- [测试内容](#测试内容)
- [快速开始](#快速开始)
- [详细使用说明](#详细使用说明)
- [结果解读](#结果解读)
- [决策指南](#决策指南)

---

## 🎯 测试内容

### **测试 1: 表征质量可视化**

**目的**: 直观检查模型学习的表征空间质量

**方法**:
- 使用 t-SNE 将高维表征投影到 2D 空间
- 可视化同一触摸在不同传感器下是否聚在一起
- 可视化不同触摸是否分开

**输出**:
- `tsne_visualization.png`: 4个子图的可视化
  - 按传感器类型着色
  - 按数据组着色
  - 按触摸ID着色
  - 跨传感器聚类高亮显示
- `representation_quality_report.txt`: 定量指标报告

**关键指标**:
- **Distance Ratio (差异/相同)**: 越高越好，表明不同触摸被推得更远
- **Silhouette Score**: > 0.5 表示强聚类
- **Nearest Neighbor Accuracy**: 最近邻是否是同一触摸
- **Cross-Sensor Similarity**: 同一触摸在不同传感器下的相似度

---

### **测试 2: 跨传感器检索**

**目的**: 定量评估域不变性的实际效果

**方法**:
- 用一个传感器的图像作为查询（Query）
- 在另一个传感器的图像库中检索（Gallery）
- 计算检索准确率

**输出**:
- `retrieval_results.png`: 4个子图的可视化
  - Recall@K 对比
  - mAP 对比
  - Recall@1 热力图
  - 各传感器平均性能
- `retrieval_report.txt`: 详细检索结果报告

**关键指标**:
- **Recall@1**: 最相似的候选是否正确（最重要！）
- **Recall@5**: 前5个候选中是否有正确答案
- **Recall@10**: 前10个候选中是否有正确答案
- **mAP (mean Average Precision)**: 综合检索质量指标

---

## 🚀 快速开始

### **方法 1: 一键运行所有测试（推荐）**

```bash
cd /home/shipeng/PhysioTouch
bash Testing_part/run_all_tests.sh
```

这将自动运行所有测试，并将结果保存到 `Testing_part/results/` 目录。

预计运行时间: **5-10 分钟** (取决于 GPU)

---

### **方法 2: 单独运行测试**

#### **只运行表征质量测试**

```bash
python Testing_part/test_representation_quality.py \
    --model_path ./log/stage2b_phase1/best.pth \
    --data_path ./Tacquad/ \
    --batch_size 32 \
    --max_samples 500 \
    --output_dir ./Testing_part/results \
    --save_features
```

**参数说明**:
- `--model_path`: 模型检查点路径
- `--data_path`: 数据路径
- `--batch_size`: 批大小
- `--max_samples`: 最大样本数（控制测试速度）
- `--output_dir`: 结果输出目录
- `--save_features`: 是否保存提取的特征

---

#### **只运行跨传感器检索测试**

```bash
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase1/best.pth \
    --data_path ./Tacquad/ \
    --batch_size 32 \
    --output_dir ./Testing_part/results
```

**参数说明**: 同上

---

## 📊 详细使用说明

### **环境要求**

- Python 3.8+
- PyTorch 1.10+
- sklearn
- matplotlib
- seaborn
- tqdm

所有依赖已在主环境中安装，无需额外配置。

---

### **自定义测试参数**

#### **调整测试样本数量**

如果您想加快测试速度（牺牲完整性）：

```bash
# 只使用 200 个触摸样本
python Testing_part/test_representation_quality.py \
    --max_samples 200 \
    --output_dir ./Testing_part/results_quick
```

#### **更改批大小**

如果遇到内存不足：

```bash
# 减小批大小
python Testing_part/test_cross_sensor_retrieval.py \
    --batch_size 16 \
    --output_dir ./Testing_part/results
```

#### **测试不同的模型**

```bash
# 测试 Phase-2 模型（如果已训练）
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase2/best.pth \
    --output_dir ./Testing_part/results_phase2
```

---

## 🔍 结果解读

### **测试 1: 表征质量可视化**

#### **查看可视化**

```bash
# 在本地打开图片（如果有图形界面）
xdg-open Testing_part/results/tsne_visualization.png

# 或者通过 SSH 传输到本地查看
# scp user@server:/path/to/tsne_visualization.png .
```

#### **理想的可视化结果**

**好的结果**:
- ✅ 同一触摸的3个传感器样本（不同颜色的标记）聚在一起
- ✅ 不同触摸的样本分散在空间的不同区域
- ✅ 没有明显的传感器类型聚类（表明域不变性好）

**不好的结果**:
- ❌ 同一触摸的不同传感器样本分散很远
- ❌ 有明显的传感器类型聚类（3个大团）
- ❌ 所有样本聚在一起（表征崩溃）

#### **阅读文本报告**

```bash
cat Testing_part/results/representation_quality_report.txt
```

**关键指标解读**:

```
distance_ratio: 2.5
→ 不同触摸的距离是同触摸距离的 2.5 倍
→ > 2.0 是好的，> 3.0 是优秀的

silhouette_score: 0.45
→ 聚类质量中等偏好
→ > 0.5 是好的，> 0.7 是优秀的

nearest_neighbor_accuracy: 0.85
→ 85% 的样本最近邻是同一触摸
→ > 80% 是好的，> 90% 是优秀的

GelSight-DIGIT similarity: 0.7419
→ 同一触摸在不同传感器下的平均相似度
→ 这应该与训练时的 same_contact_sim 一致
→ > 0.7 是好的，> 0.75 是优秀的
```

---

### **测试 2: 跨传感器检索**

#### **查看可视化**

```bash
xdg-open Testing_part/results/retrieval_results.png
```

#### **理想的检索结果**

**优秀 (Excellent)**: Recall@1 > 90%
- ✅ 当前模型已经非常好
- ✅ 无需 Phase-2 训练

**良好 (Good)**: Recall@1 = 80-90%
- ✅ 当前模型质量不错
- ⚠️  Phase-2 可选，取决于应用需求

**可接受 (Acceptable)**: Recall@1 = 70-80%
- ⚠️  当前模型基本可用
- ⚠️  建议进行 Phase-2 改进

**需改进 (Needs Improvement)**: Recall@1 < 70%
- ❌ 域不变性较弱
- ❌ 强烈建议进行 Phase-2

#### **阅读文本报告**

```bash
cat Testing_part/results/retrieval_report.txt
```

**关键信息**:

```
gelsight_to_digit
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Recall@1:  87.50%  ← 最重要！用 GelSight 查询，87.5% 能找对 DIGIT 图像
Recall@5:  95.00%
Recall@10: 98.00%
mAP:       92.30%
```

**各传感器对比**:
- 注意哪些传感器对的检索效果最差
- 可能某些传感器确实更难对齐（如 DuraGel）

---

## 🎯 决策指南

根据测试结果，决定是否需要 Phase-2 训练：

### **决策流程图**

```
开始测试
   ↓
┌─────────────────────────────┐
│ Recall@1 >= 90%?            │
└────────┬────────────────────┘
         │
    ┌────┴────┐
   是         否
    │          │
    ↓          ↓
 ✅ 使用    ┌───────────────────┐
 当前模型   │ Recall@1 >= 80%?  │
            └────┬──────────────┘
                 │
            ┌────┴────┐
           是         否
            │          │
            ↓          ↓
       ┌─────────┐  ┌──────────┐
       │应用需求  │  │ Recall@1  │
       │要求高？  │  │ >= 70%?  │
       └────┬────┘  └─────┬────┘
            │             │
       ┌────┴────┐   ┌────┴────┐
      是         否   是        否
       │          │   │          │
       ↓          ↓   ↓          ↓
    Phase-2   ✅使用  Phase-2  ❌ Phase-2
    训练      当前    训练     必须训练
```

---

### **具体建议**

#### **场景 1: Recall@1 > 90%**

```
✅✅✅ 优秀！
行动:
  1. 直接使用 ./log/stage2b_phase1/best.pth
  2. 跳过 Phase-2，节省 7-8 小时训练时间
  3. 进入下游任务或应用开发

原因:
  - 90% 检索准确率已经非常高
  - Phase-2 可能只提升 1-2%
  - 不值得花费额外的训练时间
```

---

#### **场景 2: Recall@1 = 80-90%**

```
✅✅ 良好
行动:
  根据您的应用需求决定

选项 A: 直接使用 (推荐)
  - 如果下游任务对域不变性要求不严格
  - 如果计算资源紧张
  - 如果时间紧迫

选项 B: 进行保守的 Phase-2
  - lambda_im_end = 0.05 (降低，不要 0.1)
  - epochs = 30 (减少)
  - 密切监控 same_contact_sim 不能下降
```

---

#### **场景 3: Recall@1 = 70-80%**

```
✅ 可接受，但建议改进
行动:
  建议进行 Phase-2 训练

Phase-2 配置:
  --lambda_im_end 0.05
  --epochs 40
  --lr 5e-5
  --early_stopping_patience 5

预期改善:
  - Recall@1: 70-80% → 80-85%
  - domain_acc: 31% → 33%
```

---

#### **场景 4: Recall@1 < 70%**

```
⚠️  需要改进
行动:
  必须进行 Phase-2 训练

可能的原因:
  1. Phase-1 训练时间不够
  2. Group-DRO 参数需要调整
  3. 数据质量问题

建议:
  1. 先检查 Phase-1 训练日志
  2. 确认 Group-DRO 权重是否平衡
  3. 进行标准 Phase-2 训练
  4. 如果 Phase-2 后仍 < 70%，需要重新审视整个训练策略
```

---

## 📊 性能基准

基于 Stage-2b Phase-1 的预期性能：

| 指标 | 最低标准 | 良好 | 优秀 |
|------|---------|------|------|
| **Recall@1** | 70% | 85% | 90% |
| **Recall@5** | 85% | 95% | 98% |
| **mAP** | 75% | 88% | 93% |
| **Same Contact Sim** | 0.65 | 0.72 | 0.75 |
| **Diff Contact Sim** | < 0.10 | < 0.05 | < 0.03 |
| **Distance Ratio** | 2.0 | 2.5 | 3.0 |
| **NN Accuracy** | 75% | 85% | 90% |

---

## 🐛 故障排除

### **问题 1: 找不到模型文件**

```bash
❌ Error: Model checkpoint not found at: ./log/stage2b_phase1/best.pth
```

**解决方案**:
```bash
# 检查模型是否存在
ls -lh ./log/stage2b_phase1/best.pth

# 如果不存在，检查训练是否完成
ls -lh ./log/stage2b_phase1/

# 或者指定正确的路径
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase1/last.pth
```

---

### **问题 2: CUDA 内存不足**

```bash
RuntimeError: CUDA out of memory
```

**解决方案**:
```bash
# 减小批大小
python Testing_part/test_cross_sensor_retrieval.py \
    --batch_size 16  # 或者更小
```

---

### **问题 3: 没有图形界面无法查看图片**

**解决方案**:

```bash
# 方法 1: 通过 SSH 传输到本地
scp -r user@server:/home/shipeng/PhysioTouch/Testing_part/results ./

# 方法 2: 使用 Jupyter Notebook
jupyter notebook Testing_part/

# 方法 3: 只查看文本报告
cat Testing_part/results/representation_quality_report.txt
cat Testing_part/results/retrieval_report.txt
```

---

### **问题 4: 导入错误**

```bash
ModuleNotFoundError: No module named 'model.stage2_model'
```

**解决方案**:
```bash
# 确保在项目根目录运行
cd /home/shipeng/PhysioTouch
python Testing_part/test_cross_sensor_retrieval.py ...
```

---

## 📝 输出文件说明

测试完成后，`Testing_part/results/` 目录包含：

```
Testing_part/results/
├── tsne_visualization.png              # t-SNE 可视化 (约 5 MB)
├── retrieval_results.png               # 检索结果可视化 (约 3 MB)
├── representation_quality_report.txt   # 表征质量文本报告
├── retrieval_report.txt                # 检索结果文本报告
├── representation_quality_results.pkl  # 详细结果 (Python pickle)
├── retrieval_results.pkl               # 详细结果 (Python pickle)
└── extracted_features.pkl              # 提取的特征 (约 100 MB)
```

### **文件大小估计**

- PNG 图片: ~5-10 MB 总计
- TXT 报告: ~10 KB 总计
- PKL 文件: ~100-200 MB 总计（如果保存特征）

### **磁盘空间要求**

- 最小: ~20 MB（不保存特征）
- 完整: ~200 MB（保存所有）

---

## 🔄 重复测试

如果您修改了模型或参数，可以重复运行测试：

```bash
# 方法 1: 清空旧结果
rm -rf Testing_part/results/*
bash Testing_part/run_all_tests.sh

# 方法 2: 保存到新目录
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase2/best.pth \
    --output_dir ./Testing_part/results_phase2
```

---

## 📚 更多信息

### **相关文档**

- `阶段2-b参数说明.md`: Stage-2b 训练参数详细说明
- `ReadMe/Stage2b_Phase1_启动指南.md`: Phase-1 训练指南
- `ReadMe/Group_DRO_修复说明.md`: Group-DRO 实现细节

### **代码结构**

```
Testing_part/
├── test_representation_quality.py   # 表征质量测试脚本
├── test_cross_sensor_retrieval.py   # 跨传感器检索测试脚本
├── run_all_tests.sh                 # 一键运行脚本
├── README_TESTING.md                # 本文档
└── results/                         # 测试结果目录
```

---

## 💡 使用技巧

### **快速检查性能**

如果您只想快速了解模型性能，不需要详细可视化：

```bash
# 快速检索测试（只看文字输出）
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase1/best.pth \
    --batch_size 32 \
    --output_dir ./Testing_part/results_quick

# 查看最后几行输出即可得到总体 Recall@1
```

### **对比不同模型**

```bash
# 测试 Phase-1
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase1/best.pth \
    --output_dir ./Testing_part/results_phase1

# 测试 Phase-2
python Testing_part/test_cross_sensor_retrieval.py \
    --model_path ./log/stage2b_phase2/best.pth \
    --output_dir ./Testing_part/results_phase2

# 对比结果
diff Testing_part/results_phase1/retrieval_report.txt \
     Testing_part/results_phase2/retrieval_report.txt
```

---

## ✅ 总结

这个测试套件提供了全面的模型评估工具，帮助您：

1. ✅ **可视化检查**: 直观看到表征空间的质量
2. ✅ **定量评估**: 获得可靠的检索性能指标
3. ✅ **明确决策**: 根据结果决定是否需要 Phase-2
4. ✅ **节省时间**: 避免不必要的训练

**记住**: 最重要的指标是 **Recall@1**，它直接反映了跨传感器域不变性的质量！

---

**如有问题，请查看日志输出或联系开发者。** 🚀

