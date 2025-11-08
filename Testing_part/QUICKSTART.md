# 🚀 快速开始指南

5 分钟完成 Stage-2b Phase-1 模型测试！

---

## ⚡ 最快方法（一键运行）

```bash
cd /home/shipeng/PhysioTouch
bash Testing_part/run_all_tests.sh
```

等待 5-10 分钟... ☕

---

## 📊 查看结果

### **方法 1: 快速摘要**

```bash
bash Testing_part/view_results.sh
```

会自动显示：
- ✅ 关键性能指标
- ✅ 是否需要 Phase-2 的建议
- ✅ 文件列表

### **方法 2: 详细报告**

```bash
# 表征质量报告
cat Testing_part/results/representation_quality_report.txt

# 检索性能报告
cat Testing_part/results/retrieval_report.txt
```

### **方法 3: 可视化图表**

```bash
# 传输到本地查看
scp -r user@server:/home/shipeng/PhysioTouch/Testing_part/results/*.png ./

# 或者在服务器上用 Python 查看
python -c "
from PIL import Image
import matplotlib.pyplot as plt
img = Image.open('Testing_part/results/tsne_visualization.png')
plt.imshow(img)
plt.show()
"
```

---

## 🎯 根据结果做决定

### **如果 Recall@1 > 90%** ✅✅✅

```bash
# 太好了！直接使用当前模型
# 无需 Phase-2
```

### **如果 Recall@1 = 80-90%** ✅✅

```bash
# 不错！根据需求决定
# Phase-2 是可选的
```

### **如果 Recall@1 = 70-80%** ✅

```bash
# 可用，但建议改进
# 推荐 Phase-2
bash scripts/train_stage2b_phase2.sh
```

### **如果 Recall@1 < 70%** ⚠️

```bash
# 需要改进
# 必须 Phase-2
bash scripts/train_stage2b_phase2.sh
```

---

## ❓ 常见问题

**Q: 测试需要多久？**
A: 5-10 分钟（取决于 GPU）

**Q: 会影响训练吗？**
A: 不会，这是只读测试

**Q: 可以重复运行吗？**
A: 可以，随时运行

**Q: 结果保存在哪？**
A: `Testing_part/results/` 目录

---

## 📚 更多信息

详细文档：[README_TESTING.md](README_TESTING.md)

---

**就这么简单！现在开始测试吧！** 🚀

