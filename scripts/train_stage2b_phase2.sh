#!/bin/bash

# ============================================================================
# Stage-2b Phase 2 训练脚本（引入InfoMax域不变性）
# ============================================================================
# 
# 目标：在组平衡的基础上，学习域不变性
# 前提：Phase 1 已完成，三组损失已平衡
# 策略：渐进式引入 InfoMax-Share Loss
# 
# 预期效果（Epoch 117）：
#   - domain_acc: 0.45-0.55 (域判别器被欺骗)
#   - loss_im: 0.01-0.03 (KL散度小)
#   - 保持 group_loss_gap < 0.08
#   - val_same_contact_sim: 0.70-0.75
# 
# ⚠️ 重要：只有 Phase 1 成功后才运行此脚本！
# 
# ============================================================================

cd /home/shipeng/PhysioTouch
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 激活conda环境
source /home/shipeng/anaconda3/etc/profile.d/conda.sh
conda activate anytouch

# 检查 Phase 1 checkpoint 是否存在
if [ ! -f "./log/stage2b_phase1/best.pth" ]; then
    echo "❌ 错误: Phase 1 checkpoint 不存在！"
    echo "   请先运行: bash scripts/train_stage2b_phase1.sh"
    exit 1
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Stage-2b Phase 2: 域不变性学习"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "🎯 训练目标："
echo "  学习域不变性 (让模型无法区分GelSight/DIGIT/DuraGel)"
echo "  保持组平衡 (group_loss_gap < 0.08)"
echo "  提升泛化性能"
echo ""
echo "🔧 配置："
echo "  ✅ 从 Phase 1 best checkpoint 恢复"
echo "  ✅ InfoMax: 0.0 → 0.05 (渐进式引入)"
echo "  ✅ 学习率: 5e-5 / 1e-5 (进一步降低)"
echo "  ✅ Group-DRO eta: 0.001 (保持)"
echo ""
echo "📊 训练配置："
echo "  GPU: 4 cards"
echo "  Batch size: 32 per GPU × 4 = 128 total"
echo "  Epochs: 78 → 117 (训练40个epoch)"
echo "  学习率: 5e-5 (投影头), 1e-5 (编码器)"
echo "  Lambda_im: 0.0 → 0.05"
echo ""
echo "🔍 监控重点："
echo "  - domain_acc 逐渐增加到 0.45-0.55"
echo "  - loss_im 保持在 0.01-0.03"
echo "  - group_loss_gap 不超过 0.08"
echo "  - same_contact_sim 保持或提升"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# 显示 Phase 1 的最终结果
echo "📊 Phase 1 最终结果："
grep "Best val loss:" ./log/stage2b_phase1.log | tail -n 1
grep "Group-DRO" ./log/stage2b_phase1.log | tail -n 1
echo ""
echo "按 Enter 继续，或 Ctrl+C 取消..."
read

torchrun --nproc_per_node=4 --master_port=29500 Stage2_main.py \
    --stage 2b \
    --data_sources Fine Indoor Outdoor \
    --data_root_fine ./Tacquad/ \
    --data_root_indoor ./Tacquad/ \
    --data_root_outdoor ./Tacquad/ \
    --batch_size 32 \
    --accum_iter 1 \
    --epochs 130 \
    --resume ./log/stage2b_phase1/best.pth \
    --freeze_blocks 8 \
    --temperature 0.07 \
    --lr 5e-5 \
    --lr_encoder 1e-5 \
    --lambda_im_start 0.0 \
    --lambda_im_end 0.05 \
    --use_group_dro \
    --group_dro_eta 0.001 \
    --warmup_epochs 10 \
    --weight_decay 0.1 \
    --num_workers 16 \
    --train_split_ratio 0.9 \
    --random_seed 0 \
    --output_dir ./log/stage2b_phase2 \
    --log_dir ./log/stage2b_phase2 \
    --save_freq 5 \
    --eval_freq 2 \
    --early_stopping_patience 15 \
    --wandb_project PhysioTouch-Stage2a \
    --wandb_name stage2b_phase2_domain_invariance \
    2>&1 | tee ./log/stage2b_phase2.log

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Phase 2 训练完成！"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "📊 检查结果："
echo "  1. 查看日志: tail -n 100 ./log/stage2b_phase2.log"
echo "  2. 查看Wandb: PhysioTouch-Stage2/stage2b_phase2_domain_invariance"
echo "  3. 检查domain_acc: grep 'domain_acc' ./log/stage2b_phase2.log | tail -n 10"
echo ""
echo "✅ 成功标准："
echo "  - domain_acc: 0.45-0.55"
echo "  - val_same_contact_sim: > 0.70"
echo "  - group_loss_gap: < 0.08"
echo ""
echo "🎉 Stage-2 训练全部完成！"
echo ""

