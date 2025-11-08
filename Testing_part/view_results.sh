#!/bin/bash
# 快速查看测试结果摘要

RESULTS_DIR="./Testing_part/results"

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║                                                                      ║"
echo "║  📊 Stage-2b Phase-1 测试结果摘要                                    ║"
echo "║                                                                      ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""

# ============================================================================
# 检查结果是否存在
# ============================================================================
if [ ! -d "$RESULTS_DIR" ]; then
    echo "❌ Error: Results directory not found: $RESULTS_DIR"
    echo "   Please run tests first:"
    echo "   bash Testing_part/run_all_tests.sh"
    exit 1
fi

# ============================================================================
# 表征质量报告
# ============================================================================
if [ -f "$RESULTS_DIR/representation_quality_report.txt" ]; then
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📊 Representation Quality Metrics"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    cat "$RESULTS_DIR/representation_quality_report.txt"
    echo ""
else
    echo "⚠️  Representation quality report not found"
    echo ""
fi

# ============================================================================
# 检索结果报告
# ============================================================================
if [ -f "$RESULTS_DIR/retrieval_report.txt" ]; then
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "🔍 Cross-Sensor Retrieval Results"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    # 提取总体性能
    if grep -q "Overall Average Performance" "$RESULTS_DIR/retrieval_report.txt"; then
        echo "🎯 Overall Performance:"
        echo ""
        grep -A 3 "Overall Average Performance" "$RESULTS_DIR/retrieval_report.txt" | tail -n 3
        echo ""
        
        # 提取 Recall@1 并给出建议
        RECALL1=$(grep "Average Recall@1" "$RESULTS_DIR/retrieval_report.txt" | awk '{print $3}' | sed 's/%//')
        
        if [ -n "$RECALL1" ]; then
            RECALL1_NUM=$(echo "$RECALL1" | awk '{print int($1)}')
            
            echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            echo "💡 Recommendation"
            echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            echo ""
            
            if [ "$RECALL1_NUM" -ge 90 ]; then
                echo "✅✅✅ EXCELLENT (Recall@1 = ${RECALL1}%)"
                echo ""
                echo "   行动建议:"
                echo "   • 当前模型质量优秀"
                echo "   • 无需进行 Phase-2 训练"
                echo "   • 可以直接使用 ./log/stage2b_phase1/best.pth"
                echo "   • 建议进入下游任务测试"
                echo ""
            elif [ "$RECALL1_NUM" -ge 80 ]; then
                echo "✅✅ GOOD (Recall@1 = ${RECALL1}%)"
                echo ""
                echo "   行动建议:"
                echo "   • 当前模型质量良好"
                echo "   • Phase-2 是可选的"
                echo "   • 如果应用需求不严格，可以直接使用"
                echo "   • 如果追求完美，可以进行保守的 Phase-2:"
                echo "     bash scripts/train_stage2b_phase2.sh  # 需要调整参数"
                echo ""
            elif [ "$RECALL1_NUM" -ge 70 ]; then
                echo "✅ ACCEPTABLE (Recall@1 = ${RECALL1}%)"
                echo ""
                echo "   行动建议:"
                echo "   • 当前模型基本可用"
                echo "   • 建议进行 Phase-2 训练以改善性能"
                echo "   • 预期改善: ${RECALL1}% → 80-85%"
                echo "   • 运行命令:"
                echo "     bash scripts/train_stage2b_phase2.sh"
                echo ""
            else
                echo "⚠️  NEEDS IMPROVEMENT (Recall@1 = ${RECALL1}%)"
                echo ""
                echo "   行动建议:"
                echo "   • 域不变性较弱，需要改进"
                echo "   • 强烈建议进行 Phase-2 训练"
                echo "   • 检查 Phase-1 训练日志是否正常"
                echo "   • 运行命令:"
                echo "     bash scripts/train_stage2b_phase2.sh"
                echo ""
            fi
        fi
    else
        cat "$RESULTS_DIR/retrieval_report.txt"
        echo ""
    fi
else
    echo "⚠️  Retrieval report not found"
    echo ""
fi

# ============================================================================
# 可视化文件
# ============================================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📁 Visualization Files"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

if [ -f "$RESULTS_DIR/tsne_visualization.png" ]; then
    echo "✅ t-SNE Visualization: $RESULTS_DIR/tsne_visualization.png"
else
    echo "❌ t-SNE Visualization: Not found"
fi

if [ -f "$RESULTS_DIR/retrieval_results.png" ]; then
    echo "✅ Retrieval Results:   $RESULTS_DIR/retrieval_results.png"
else
    echo "❌ Retrieval Results:   Not found"
fi

echo ""
echo "💡 To view images, transfer them to your local machine:"
echo "   scp -r user@server:$PWD/$RESULTS_DIR/*.png ./"
echo ""

# ============================================================================
# 文件列表
# ============================================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📂 All Result Files"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
ls -lh "$RESULTS_DIR" 2>/dev/null | tail -n +2 | awk '{printf "   %-10s %s\n", $5, $9}'
echo ""

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║  查看完成！根据建议决定是否进行 Phase-2 训练                         ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"

