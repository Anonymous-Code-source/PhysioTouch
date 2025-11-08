#!/bin/bash

# ============================================================================
# Stage-2b Phase 1 训练脚本（Group-DRO平衡）- 修复版
# ============================================================================
# 
# 🔧 核心修复：Group-DRO实现 (2025-11-07)
#   - 使用完整batch作为负样本池（保持31个负样本）
#   - 分组统计仅用于监控和权重更新
#   - 避免负样本池过小导致loss爆炸
# 
# 目标：平衡 Fine/Indoor/Outdoor 三组数据的损失
# 策略：只使用Group-DRO，不引入InfoMax
# 关键：group_dro_eta = 0.001（温和调整）
# 
# 预期效果（Epoch 77）：
#   - loss_mp: 0.015-0.025（不是2.0+）
#   - same_contact_sim: 0.75-0.82（不是0.05）
#   - group_weights 保持在 [0.25-0.50] 范围
#   - group_loss_gap < 0.05
#   - val_same_contact_sim: 0.65-0.72
# 
# ============================================================================

cd /home/shipeng/PhysioTouch
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 激活conda环境
source /home/shipeng/anaconda3/etc/profile.d/conda.sh
conda activate anytouch

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Stage-2b Phase 1: Group-DRO 平衡训练（修复版）"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "🎯 训练目标："
echo "  平衡 Fine/Indoor/Outdoor 三组数据"
echo "  组间损失差距 < 0.05"
echo "  避免 Group-DRO 权重失控"
echo ""
echo "🔧 核心修复（2025-11-07）："
echo "  ✅ Group-DRO实现修复: 使用完整batch作为负样本池"
echo "  ✅ 负样本数: 5-15 → 31 (避免loss爆炸)"
echo "  ✅ group_dro_eta: 0.001 (温和调整)"
echo "  ✅ lambda_im: 禁用 (Phase 1不用InfoMax)"
echo "  ✅ 学习率: 1e-4 / 3e-5 (保守策略)"
echo "  ✅ warmup: 10 epochs"
echo ""
echo "📊 训练配置："
echo "  GPU: 4 cards (0,1,2,3)"
echo "  Batch size: 32 per GPU × 4 = 128 total"
echo "  Epochs: 47 → 77 (训练30个epoch)"
echo "  学习率: 1e-4 (投影头), 3e-5 (编码器)"
echo "  Group-DRO eta: 0.001"
echo "  InfoMax: 禁用"
echo ""
echo "🔍 关键检查（Epoch 47，第一个epoch）："
echo "  ⚠️ 必须满足以下条件，否则说明修复失败："
echo "    - train/loss_mp: 0.01-0.05 (不是2.0+) ✓"
echo "    - train/same_contact_sim: 0.70-0.85 (不是0.05) ✓"
echo "    - val/same_contact_sim: 正值 (不是负值) ✓"
echo ""
echo "📈 预期训练曲线："
echo "  Epoch 47: loss_mp~0.020, same_contact_sim~0.75"
echo "  Epoch 52: loss_mp~0.018, same_contact_sim~0.76"
echo "  Epoch 62: loss_mp~0.016, same_contact_sim~0.78"
echo "  Epoch 77: loss_mp~0.014, same_contact_sim~0.80"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

torchrun --nproc_per_node=4 --master_port=29500 Stage2_main.py \
    --stage 2b \
    --data_sources Fine Indoor Outdoor \
    --data_root_fine ./Tacquad/ \
    --data_root_indoor ./Tacquad/ \
    --data_root_outdoor ./Tacquad/ \
    --batch_size 32 \
    --accum_iter 1 \
    --epochs 100 \
    --resume ./log/stage2a_mixed/best.pth \
    --freeze_blocks 8 \
    --temperature 0.07 \
    --lr 1e-4 \
    --lr_encoder 3e-5 \
    --lambda_im_start 0.0 \
    --lambda_im_end 0.0 \
    --use_group_dro \
    --group_dro_eta 0.001 \
    --warmup_epochs 10 \
    --weight_decay 0.1 \
    --num_workers 16 \
    --train_split_ratio 0.9 \
    --random_seed 0 \
    --output_dir ./log/stage2b_phase1 \
    --log_dir ./log/stage2b_phase1 \
    --save_freq 5 \
    --eval_freq 2 \
    --early_stopping_patience 15 \
    --wandb_project PhysioTouch-Stage2a \
    --wandb_name stage2b_phase1_group_dro_balance \
    2>&1 | tee ./log/stage2b_phase1.log

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Phase 1 训练完成！"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "📊 检查结果："
echo "  1. 查看日志: tail -n 100 ./log/stage2b_phase1.log"
echo "  2. 查看Wandb: PhysioTouch-Stage2a/stage2b_phase1_group_dro_balance"
echo "  3. 检查权重: grep 'Group-DRO' ./log/stage2b_phase1.log | tail -n 10"
echo "  4. 查看修复说明: cat ReadMe/Group_DRO_修复说明.md"
echo ""
echo "✅ 成功标准（修复后）："
echo "  - train/loss_mp: 0.015-0.025 (不是2.0+)"
echo "  - train/same_contact_sim: 0.75-0.82 (不是0.05)"
echo "  - val/same_contact_sim: 0.65-0.72 (正值)"
echo "  - group_weight_fine: 0.40-0.50"
echo "  - group_loss_gap: < 0.05"
echo ""
echo "⚠️ 如果第一个epoch就异常："
echo "  - loss_mp > 0.5 → 检查Python缓存: find . -name '*.pyc' -delete"
echo "  - same_contact_sim < 0.5 → 检查Group-DRO是否启用"
echo "  - val_same_contact_sim < 0 → 重新检查代码修复"
echo ""
echo "📝 下一步："
echo "  如果成功 → 运行 bash scripts/train_stage2b_phase2.sh"
echo "  如果失败 → 查看 ReadMe/Group_DRO_修复说明.md"
echo ""

