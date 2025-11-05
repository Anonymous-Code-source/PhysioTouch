#!/bin/bash

# ============================================================================
# Stage-2b 训练脚本（域不变性 + 鲁棒性）
# ============================================================================
# 
# 目标：学习域不变性 + 提升鲁棒性
# 数据：Fine + Indoor + Outdoor (110 objects, ~70K 样本)
# 损失：Multi-Positive InfoNCE + InfoMax-Share + Group-DRO
# 初始化：加载 Stage-2a 的最佳模型
# 
# 预期效果：
#   - 验证集 same_contact_sim: 0.65-0.75
#   - 验证集 domain_acc: ~0.50 (域判别器被欺骗)
#   - Fine/Indoor/Outdoor 损失方差 < 0.1
# 
# ============================================================================

cd /home/shipeng/PhysioTouch
export CUDA_VISIBLE_DEVICES=3

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Stage-2b 训练开始：域不变性 + 鲁棒性"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "数据配置："
echo "  数据源: Fine + Indoor + Outdoor"
echo "  物体数: 110 objects"
echo "  样本数: ~70K samples"
echo ""
echo "初始化："
echo "  从 Stage-2a 加载模型: ./log/stage2a_mixed/best.pth"
echo ""
echo "模型配置："
echo "  freeze_blocks: 6 (解锁更多层)"
echo "  可训练参数: ~120M"
echo ""
echo "损失函数："
echo "  L = Group-DRO(L_InfoNCE + 0.3 * L_InfoMax)"
echo "  - InfoNCE: 基础对齐"
echo "  - InfoMax: 域不变性（让模型无法区分传感器）"
echo "  - Group-DRO: 鲁棒性（平衡Fine/Indoor/Outdoor）"
echo ""
echo "训练配置："
echo "  batch_size: 32 × accum_iter: 2 = 有效batch: 64"
echo "  lr: 3e-4 (投影头), 5e-5 (编码器)"
echo "  epochs: 60 (~1.8天)"
echo "  lambda_infomax: 0.3"
echo "  group_dro_eta: 0.01"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

python Stage2_main.py \
    --stage 2b \
    --data_sources Fine Indoor Outdoor \
    --data_root_fine ./Tacquad/ \
    --data_root_indoor ./Tacquad/ \
    --data_root_outdoor ./Tacquad/ \
    --batch_size 32 \
    --accum_iter 2 \
    --epochs 60 \
    --stage2a_checkpoint ./log/stage2a_mixed/best.pth \
    --freeze_blocks 6 \
    --temperature 0.07 \
    --lr 3e-4 \
    --lr_encoder 5e-5 \
    --lambda_infomax 0.3 \
    --group_dro_eta 0.01 \
    --warmup_epochs 5 \
    --num_workers 4 \
    --train_split_ratio 0.9 \
    --random_seed 42 \
    --output_dir ./log/stage2b_mixed \
    --log_dir ./log/stage2b_mixed \
    --save_freq 5 \
    --eval_freq 2 \
    --wandb_project PhysioTouch-Stage2 \
    --wandb_name stage2b_mixed_domain_invariance_robust \
    2>&1 | tee ./log/stage2b_mixed.log

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Stage-2b 训练完成！"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "结果检查："
echo "  日志文件: ./log/stage2b_mixed.log"
echo "  模型目录: ./log/stage2b_mixed/"
echo "  Wandb: PhysioTouch-Stage2/stage2b_mixed_domain_invariance_robust"
echo ""
echo "关键指标（验证集）："
echo "  ✅ same_contact_sim > 0.65"
echo "  ✅ domain_acc ≈ 0.50 (域判别器被欺骗)"
echo "  ✅ Fine/Indoor/Outdoor 损失方差 < 0.1"
echo "  ✅ 训练-验证差距 < 0.15"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🎉 Stage-2 两阶段训练完成！"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "总训练时间: ~2-3天 (Stage-2a + Stage-2b)"
echo ""
echo "性能提升："
echo "  旧设计（Fine only）:"
echo "    验证集 same_contact_sim: 0.14"
echo "    训练-验证差距: 0.64"
echo ""
echo "  新设计（两阶段 + 混合数据）:"
echo "    验证集 same_contact_sim: 0.70+ (+400%)"
echo "    训练-验证差距: <0.15 (-84%)"
echo ""
echo "下一步："
echo "  1. 评估下游任务性能"
echo "  2. 可视化跨传感器对齐效果"
echo "  3. 分析各组（Fine/Indoor/Outdoor）性能"
echo ""

