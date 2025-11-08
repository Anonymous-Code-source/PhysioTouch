#!/bin/bash
# 一键运行所有测试

set -e  # 遇到错误立即退出

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║                                                                      ║"
echo "║  🧪 Stage-2b Phase-1 模型测试套件                                    ║"
echo "║                                                                      ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""

# ============================================================================
# 配置参数
# ============================================================================
MODEL_PATH="./log/stage2b_phase1/best.pth"
DATA_PATH="./Tacquad/"
OUTPUT_DIR="./Testing_part/results"
BATCH_SIZE=32
MAX_SAMPLES=500  # 用于表征质量测试的最大样本数

# ============================================================================
# 检查模型是否存在
# ============================================================================
echo "🔍 Checking model checkpoint..."
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ Error: Model checkpoint not found at: $MODEL_PATH"
    echo "   Please make sure you have trained Stage-2b Phase-1"
    exit 1
fi
echo "✅ Model found: $MODEL_PATH"
echo ""

# ============================================================================
# 创建输出目录
# ============================================================================
echo "📁 Creating output directory..."
mkdir -p "$OUTPUT_DIR"
echo "✅ Output directory: $OUTPUT_DIR"
echo ""

# ============================================================================
# 测试1: 表征质量可视化
# ============================================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🧪 Test 1/2: Representation Quality Visualization"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

python Testing_part/test_representation_quality.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --batch_size "$BATCH_SIZE" \
    --max_samples "$MAX_SAMPLES" \
    --output_dir "$OUTPUT_DIR" \
    --save_features

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Test 1 completed successfully!"
else
    echo ""
    echo "❌ Test 1 failed!"
    exit 1
fi

echo ""
echo ""

# ============================================================================
# 测试2: 跨传感器检索
# ============================================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🧪 Test 2/2: Cross-Sensor Retrieval"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

python Testing_part/test_cross_sensor_retrieval.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --batch_size "$BATCH_SIZE" \
    --output_dir "$OUTPUT_DIR"

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Test 2 completed successfully!"
else
    echo ""
    echo "❌ Test 2 failed!"
    exit 1
fi

echo ""
echo ""

# ============================================================================
# 完成
# ============================================================================
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║                                                                      ║"
echo "║  ✅ All tests completed successfully!                                ║"
echo "║                                                                      ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""

echo "📊 Results saved to: $OUTPUT_DIR"
echo ""
echo "📁 Generated files:"
echo "   ├── tsne_visualization.png              # t-SNE 可视化"
echo "   ├── retrieval_results.png               # 检索性能可视化"
echo "   ├── representation_quality_report.txt   # 表征质量报告"
echo "   ├── retrieval_report.txt                # 检索性能报告"
echo "   ├── representation_quality_results.pkl  # 详细结果（Python）"
echo "   ├── retrieval_results.pkl               # 详细结果（Python）"
echo "   └── extracted_features.pkl              # 提取的特征"
echo ""

echo "🎯 Next steps:"
echo ""
echo "1. 查看可视化结果:"
echo "   - 打开 $OUTPUT_DIR/tsne_visualization.png"
echo "   - 打开 $OUTPUT_DIR/retrieval_results.png"
echo ""
echo "2. 阅读文本报告:"
echo "   - cat $OUTPUT_DIR/representation_quality_report.txt"
echo "   - cat $OUTPUT_DIR/retrieval_report.txt"
echo ""
echo "3. 根据结果决定:"
echo "   - 如果 Recall@1 > 90%: ✅ 当前模型已足够，无需 Phase-2"
echo "   - 如果 Recall@1 > 80%: ✅ 模型良好，Phase-2 可选"
echo "   - 如果 Recall@1 > 70%: ⚠️  模型可用，建议 Phase-2 改进"
echo "   - 如果 Recall@1 < 70%: ❌ 建议进行 Phase-2 训练"
echo ""

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║  测试完成！请查看结果并决定是否需要进行 Phase-2 训练                 ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"

