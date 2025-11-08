#!/bin/bash

# ============================================================================
# 快速验证第一个Epoch（Epoch 47）的训练是否正常
# ============================================================================

cd /home/shipeng/PhysioTouch

LOG_FILE="./log/stage2b_phase1.log"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  验证 Stage-2b Phase 1 第一个Epoch（Epoch 47）"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

if [ ! -f "$LOG_FILE" ]; then
    echo "❌ 日志文件不存在: $LOG_FILE"
    echo "   请先启动训练: bash scripts/train_stage2b_phase1.sh"
    exit 1
fi

# ============================================================================
# 检查 1: Group-DRO 损失
# ============================================================================
echo "🔍 检查 1: Group-DRO 三组损失值"
echo ""

group_dro_line=$(grep "Group-DRO.*Fine:.*Indoor:.*Outdoor:" "$LOG_FILE" | head -n 1)

if [ -z "$group_dro_line" ]; then
    echo "  ⚠️  未找到 Group-DRO 统计信息"
    echo "  等待第一个epoch完成..."
else
    echo "  $group_dro_line"
    echo ""
    
    # 提取数值
    loss_fine=$(echo "$group_dro_line" | grep -oP 'Fine: \K[0-9.]+')
    loss_indoor=$(echo "$group_dro_line" | grep -oP 'Indoor: \K[0-9.]+')
    loss_outdoor=$(echo "$group_dro_line" | grep -oP 'Outdoor: \K[0-9.]+')
    
    # 检查是否正常
    all_good=true
    
    if [ "$loss_indoor" = "0.0000" ] || [ "$loss_outdoor" = "0.0000" ]; then
        echo "  🔴 异常：Indoor或Outdoor的loss为0！"
        echo "     loss_fine: $loss_fine"
        echo "     loss_indoor: $loss_indoor ❌"
        echo "     loss_outdoor: $loss_outdoor ❌"
        echo ""
        echo "  ❌ 修复未生效！Group-DRO没有正确工作！"
        all_good=false
    else
        echo "  ✅ 正常：所有三组都有loss值"
        echo "     loss_fine: $loss_fine"
        echo "     loss_indoor: $loss_indoor ✓"
        echo "     loss_outdoor: $loss_outdoor ✓"
        
        # 检查数值范围
        loss_fine_int=$(echo "$loss_fine" | awk '{print int($1*1000)}')
        loss_indoor_int=$(echo "$loss_indoor" | awk '{print int($1*1000)}')
        loss_outdoor_int=$(echo "$loss_outdoor" | awk '{print int($1*1000)}')
        
        if [ "$loss_fine_int" -ge 10 ] && [ "$loss_fine_int" -le 50 ]; then
            echo "     loss_fine 在合理范围 (0.010-0.050) ✓"
        else
            echo "     ⚠️  loss_fine 可能异常（期望 0.010-0.050）"
            all_good=false
        fi
        
        if [ "$loss_indoor_int" -ge 10 ] && [ "$loss_indoor_int" -le 50 ]; then
            echo "     loss_indoor 在合理范围 (0.010-0.050) ✓"
        else
            echo "     ⚠️  loss_indoor 可能异常（期望 0.010-0.050）"
            all_good=false
        fi
        
        if [ "$loss_outdoor_int" -ge 10 ] && [ "$loss_outdoor_int" -le 50 ]; then
            echo "     loss_outdoor 在合理范围 (0.010-0.050) ✓"
        else
            echo "     ⚠️  loss_outdoor 可能异常（期望 0.010-0.050）"
            all_good=false
        fi
    fi
fi

echo ""

# ============================================================================
# 检查 2: 总体 loss_mp
# ============================================================================
echo "🔍 检查 2: 总体 loss_mp"
echo ""

loss_mp_line=$(grep "Averaged stats:.*loss_mp:" "$LOG_FILE" | head -n 1)

if [ -z "$loss_mp_line" ]; then
    echo "  ⚠️  未找到 loss_mp 统计信息"
    echo "  等待第一个epoch完成..."
else
    echo "  $loss_mp_line"
    echo ""
    
    loss_mp=$(echo "$loss_mp_line" | grep -oP 'loss_mp: \K[0-9.]+')
    loss_mp_int=$(echo "$loss_mp" | awk '{print int($1*1000)}')
    
    if [ "$loss_mp_int" -ge 10 ] && [ "$loss_mp_int" -le 50 ]; then
        echo "  ✅ loss_mp 在正常范围: $loss_mp (期望 0.010-0.050)"
    elif [ "$loss_mp_int" -gt 500 ]; then
        echo "  🔴 loss_mp 异常高: $loss_mp (期望 0.010-0.050)"
        echo "     可能是修复未生效或训练崩溃！"
        all_good=false
    else
        echo "  ⚠️  loss_mp 值: $loss_mp（略低于期望）"
    fi
fi

echo ""

# ============================================================================
# 检查 3: same_contact_sim
# ============================================================================
echo "🔍 检查 3: same_contact_sim"
echo ""

sim_line=$(grep "Same contact similarity:" "$LOG_FILE" | head -n 1)

if [ -z "$sim_line" ]; then
    echo "  ⚠️  未找到 same_contact_sim 统计信息"
    echo "  等待第一个epoch完成..."
else
    echo "  $sim_line"
    echo ""
    
    same_sim=$(echo "$sim_line" | grep -oP 'similarity: \K[0-9.]+')
    same_sim_int=$(echo "$same_sim" | awk '{print int($1*1000)}')
    
    if [ "$same_sim_int" -ge 700 ] && [ "$same_sim_int" -le 850 ]; then
        echo "  ✅ same_contact_sim 在正常范围: $same_sim (期望 0.70-0.85)"
    elif [ "$same_sim_int" -lt 500 ]; then
        echo "  🔴 same_contact_sim 异常低: $same_sim (期望 0.70-0.85)"
        echo "     模型表征质量严重下降！"
        all_good=false
    else
        echo "  ⚠️  same_contact_sim 值: $same_sim（略低于期望）"
    fi
fi

echo ""

# ============================================================================
# 检查 4: 验证集
# ============================================================================
echo "🔍 检查 4: 验证集 same_contact_sim"
echo ""

val_sim_line=$(grep "Validation Summary:" -A 5 "$LOG_FILE" | grep "Same contact similarity:" | head -n 1)

if [ -z "$val_sim_line" ]; then
    echo "  ⚠️  未找到验证集统计信息"
    echo "  等待第一个epoch完成..."
else
    echo "  $val_sim_line"
    echo ""
    
    val_sim=$(echo "$val_sim_line" | grep -oP 'similarity: \K[0-9.-]+')
    
    # 检查是否为负值
    if [[ "$val_sim" == -* ]]; then
        echo "  🔴 验证集 same_contact_sim 为负值: $val_sim"
        echo "     这是严重异常！模型完全崩溃！"
        all_good=false
    elif [ "$(echo "$val_sim < 0.6" | bc)" -eq 1 ]; then
        echo "  ⚠️  验证集 same_contact_sim 偏低: $val_sim (期望 > 0.60)"
    else
        echo "  ✅ 验证集 same_contact_sim 正常: $val_sim"
    fi
fi

echo ""

# ============================================================================
# 总结
# ============================================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ "$all_good" = true ]; then
    echo "  ✅ 第一个Epoch检查通过！修复成功！"
    echo ""
    echo "  训练正在正常进行，可以继续等待完成。"
    echo ""
    echo "  实时监控: tail -f $LOG_FILE"
    echo "  Wandb监控: https://wandb.ai/lyushipeng-oscs/PhysioTouch-Stage2a"
else
    echo "  🔴 第一个Epoch检查失败！"
    echo ""
    echo "  建议操作："
    echo "  1. 停止当前训练: pkill -f 'torchrun.*Stage2_main'"
    echo "  2. 清理Python缓存: find . -name '*.pyc' -delete"
    echo "  3. 检查修复: grep '修复版' Stage2_engine.py"
    echo "  4. 重新启动: bash scripts/train_stage2b_phase1.sh"
    echo ""
    echo "  详细诊断: cat ReadMe/Group_DRO_修复说明.md"
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""




