#!/bin/bash

# ============================================================================
# Stage-2b Phase 1 启动脚本（修复版）
# ============================================================================
# 
# 日期: 2025-11-07
# 修复内容:
#   1. Group-DRO实现：使用完整batch作为负样本池
#   2. DataLoader：正确返回group_label
#   3. 清理环境和缓存
# 
# ============================================================================

cd /home/shipeng/PhysioTouch

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Stage-2b Phase 1 训练启动（修复版）"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# ============================================================================
# Step 1: 验证修复
# ============================================================================
echo "🔍 Step 1: 验证所有修复是否到位..."
echo ""

all_good=true

# 检查 Stage2_engine.py
if grep -q "修复版：使用完整batch作为负样本池" Stage2_engine.py; then
    echo "  ✅ Stage2_engine.py - Group-DRO修复已生效"
else
    echo "  ❌ Stage2_engine.py - Group-DRO修复未找到"
    all_good=false
fi

# 检查 stage2_dataset.py
if grep -q "'group_label': self.group_id" dataloader/stage2_dataset.py; then
    echo "  ✅ stage2_dataset.py - group_label返回已添加"
else
    echo "  ❌ stage2_dataset.py - group_label返回未添加"
    all_good=false
fi

# 检查 build_dataloaders.py
if grep -q "group_id=0  # Fine组" dataloader/build_dataloaders.py; then
    echo "  ✅ build_dataloaders.py - group_id参数已传递"
else
    echo "  ❌ build_dataloaders.py - group_id参数未传递"
    all_good=false
fi

echo ""

if [ "$all_good" = false ]; then
    echo "❌ 修复未完成，请检查代码！"
    exit 1
fi

echo "✅ 所有修复已到位！"
echo ""

# ============================================================================
# Step 2: 清理环境
# ============================================================================
echo "🧹 Step 2: 清理环境..."
echo ""

# 清理 Python 缓存
echo "  清理 Python 缓存文件..."
find . -type f -name "*.pyc" -delete 2>/dev/null
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
echo "  ✅ Python 缓存已清理"

# 清理旧的训练进程
echo "  清理旧的训练进程..."
pkill -f "torchrun.*Stage2_main" 2>/dev/null || true
pkill -f "Stage2_main.py" 2>/dev/null || true
sleep 2
echo "  ✅ 旧进程已清理"

# 清理旧的训练输出（可选）
if [ -d "./log/stage2b_phase1" ]; then
    echo ""
    echo "  ⚠️  发现旧的训练输出目录: ./log/stage2b_phase1"
    echo "  建议备份或删除，以避免混淆"
    echo "  备份命令: mv ./log/stage2b_phase1 ./log/stage2b_phase1_old_$(date +%Y%m%d_%H%M%S)"
    echo ""
    read -p "  是否自动备份旧目录？(y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        backup_dir="./log/stage2b_phase1_old_$(date +%Y%m%d_%H%M%S)"
        mv ./log/stage2b_phase1 "$backup_dir"
        echo "  ✅ 已备份到: $backup_dir"
    fi
fi

echo ""

# ============================================================================
# Step 3: 检查 GPU 状态
# ============================================================================
echo "🔍 Step 3: 检查 GPU 状态..."
echo ""

nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{printf "  GPU %s: %s\n", $1, $2; printf "    使用率: %s%%, 显存: %sMB / %sMB\n", $3, $4, $5}'

echo ""

# ============================================================================
# Step 4: 显示训练配置
# ============================================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  训练配置"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "🎯 训练目标："
echo "  - 阶段: Stage-2b Phase 1 (Group-DRO平衡)"
echo "  - 目标: 平衡 Fine/Indoor/Outdoor 三组数据"
echo "  - 策略: Group-DRO（不使用InfoMax）"
echo ""
echo "🔧 核心修复（2025-11-07）："
echo "  ✅ Group-DRO实现: 使用完整batch作为负样本池（93个）"
echo "  ✅ DataLoader: 正确返回group_label"
echo "  ✅ 负样本数: 5-15个 → 93个（避免loss爆炸）"
echo ""
echo "📊 训练参数："
echo "  GPU: 4张 (0,1,2,3)"
echo "  Batch Size: 32 per GPU × 4 = 128 total"
echo "  Epochs: 47 → 77 (训练30个epoch)"
echo "  学习率: 1e-4 (投影头), 3e-5 (编码器)"
echo "  Group-DRO eta: 0.001"
echo "  InfoMax: 禁用（Phase 1）"
echo "  Early Stopping: 15 epochs"
echo ""
echo "🔍 第一个Epoch关键检查（Epoch 47）："
echo "  ⚠️  必须满足以下条件，否则说明修复失败："
echo "    - train/loss_mp: 0.01-0.05（不是 2.0+）"
echo "    - train/same_contact_sim: 0.70-0.85（不是 0.05）"
echo "    - loss_fine: 0.015-0.025（不是 0）"
echo "    - loss_indoor: 0.012-0.020（不是 0）✨ 关键！"
echo "    - loss_outdoor: 0.018-0.028（不是 0）✨ 关键！"
echo "    - group_loss_gap: 0.005-0.015（不是 0）"
echo ""
echo "📈 预期训练曲线："
echo "  Epoch 47: loss_mp~0.020, same_sim~0.75, indoor最低"
echo "  Epoch 52: loss_mp~0.018, same_sim~0.76, 组间平衡"
echo "  Epoch 62: loss_mp~0.016, same_sim~0.78, 继续优化"
echo "  Epoch 77: loss_mp~0.014, same_sim~0.80, 达到目标"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# ============================================================================
# Step 5: 确认启动
# ============================================================================
read -p "按 Enter 继续启动训练，Ctrl+C 取消: "
echo ""

# ============================================================================
# Step 6: 启动训练
# ============================================================================
echo "🚀 Step 6: 启动训练..."
echo ""
echo "  训练日志: ./log/stage2b_phase1.log"
echo "  实时监控: tail -f ./log/stage2b_phase1.log"
echo "  Wandb: https://wandb.ai/lyushipeng-oscs/PhysioTouch-Stage2a"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# 启动训练
bash scripts/train_stage2b_phase1.sh

# ============================================================================
# 训练完成
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  训练已结束"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "📊 快速检查第一个Epoch（Epoch 47）："
echo ""
echo "1. 检查 loss_indoor 和 loss_outdoor 是否有值："
echo "   grep 'Group-DRO.*Indoor' ./log/stage2b_phase1.log | head -n 3"
echo ""
echo "2. 检查 loss_mp 范围："
echo "   grep 'loss_mp:' ./log/stage2b_phase1.log | head -n 5"
echo ""
echo "3. 检查 same_contact_sim："
echo "   grep 'Same contact similarity:' ./log/stage2b_phase1.log | head -n 3"
echo ""
echo "✅ 如果第一个epoch正常，说明修复成功！"
echo "🔴 如果第一个epoch异常，请查看 ReadMe/Group_DRO_修复说明.md"
echo ""

