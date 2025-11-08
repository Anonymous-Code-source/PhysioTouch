"""
config2.py - PhysioTouch Stage-2 跨传感器无感表征学习配置

功能:
- Stage-2a: 对齐预热训练（Multi-Positive InfoNCE）
- Stage-2b: InfoMax-Share 去域训练
- Stage-2c: Group-DRO 鲁棒性训练

版本: v1.0
日期: 2025-11-01
作者: PhysioTouch Team

与 Stage-1 (config.py) 的区别:
- Stage-1: 单传感器触觉视频MAE预训练（静态+动态重建）
- Stage-2: 跨传感器无感表征学习（对比学习+去域）
"""

import argparse
import os


def parse_args():
    """
    Stage-2 参数解析
    
    返回:
        argparse.ArgumentParser: 参数解析器
    """
    parser = argparse.ArgumentParser(
        description='PhysioTouch Stage-2 Training Configuration',
        add_help=True
    )

    # ====================================================================
    # 🎯 基础训练参数 (✅ 所有阶段通用)
    # ====================================================================
    parser.add_argument('--batch_size', default=64, type=int,
                        help='每个GPU的批次大小 (default: 64)')
    parser.add_argument('--epochs', default=60, type=int,
                        help='训练总轮数 (default: 60，各阶段可能不同)')
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='梯度累积步数，用于模拟更大的batch size (default: 1)')
    parser.add_argument('--device', default='cuda', type=str,
                        help='训练设备: cuda 或 cpu (default: cuda)')
    parser.add_argument('--seed', default=0, type=int,
                        help='随机种子，用于结果复现 (default: 0)')

    # ====================================================================
    # 🔄 Stage-2 特定参数 (✅ 核心差异化配置)
    # ====================================================================
    parser.add_argument('--stage', default='2a', type=str, 
                        choices=['2a', '2b', '2c'],
                        help='训练阶段: 2a (对齐预热), 2b (去域优化), 2c (Group-DRO)')
    
    # InfoMax-Share 损失权重配置
    parser.add_argument('--lambda_im', default=0.0, type=float,
                        help='InfoMax-Share 损失权重 (Stage-2a默认0.0，不使用去域)')
    parser.add_argument('--lambda_im_start', default=0.0, type=float,
                        help='Stage-2b 线性调度起始值 (default: 0.0, 改进: 延迟启动)')
    parser.add_argument('--lambda_im_end', default=0.10, type=float,
                        help='Stage-2b 线性调度终点值 (default: 0.10, 降低以保持判别性)')
    parser.add_argument('--lambda_im_warmup_ratio', default=0.3, type=float,
                        help='Lambda_im warmup阶段比例 (前N%%epoch不启用域不变性, default: 0.3)')
    parser.add_argument('--lambda_im_rampup_ratio', default=0.4, type=float,
                        help='Lambda_im rampup阶段比例 (中间N%%epoch渐进增加, default: 0.4)')
    
    # 对比学习参数
    parser.add_argument('--temperature', default=0.05, type=float,
                        help='InfoNCE 损失的温度参数τ，控制相似度的锐化程度 (default: 0.05, 降低以增强判别性)')
    parser.add_argument('--use_semi_hard_negatives', action='store_true', 
                        default=True,
                        help='是否使用半硬负样本采样策略，提升对比学习质量')
    parser.add_argument('--similarity_window_low', default=0.2, type=float,
                        help='半硬负样本的相似度下界 (default: 0.2)')
    parser.add_argument('--similarity_window_high', default=0.8, type=float,
                        help='半硬负样本的相似度上界 (default: 0.8)')
    
    # Group-DRO 参数 (Stage-2c 专用)
    parser.add_argument('--use_group_dro', action='store_true',
                        help='是否启用 Group-DRO 鲁棒性优化 (仅Stage-2c使用)')
    parser.add_argument('--group_dro_eta', default=0.01, type=float,
                        help='Group-DRO 学习率η，控制权重更新速度 (default: 0.01)')
    parser.add_argument('--group_dro_step_size', default=0.01, type=float,
                        help='Group-DRO 步长α (default: 0.01)')
    
    # 方差正则化参数 (防止特征坍缩)
    parser.add_argument('--use_variance_reg', action='store_true', default=True,
                        help='是否启用方差正则化，防止特征坍缩 (default: True)')
    parser.add_argument('--lambda_var', default=0.1, type=float,
                        help='方差正则化权重 (default: 0.1)')
    parser.add_argument('--target_std', default=0.15, type=float,
                        help='目标表征标准差 (健康范围: 0.10-0.20, default: 0.15)')

    # ====================================================================
    # 🤖 模型参数 (✅ Stage-2 模型配置)
    # ====================================================================
    parser.add_argument('--stage1_checkpoint', 
                        default='./log/joint_alpha0.75_beta0.25/best.pth',
                        type=str,
                        help='Stage-1 预训练编码器的检查点路径')
    parser.add_argument('--freeze_blocks', default=8, type=int,
                        help='冻结编码器的前N层 (ViT-B/16总共12层，默认冻结前8层)')
    parser.add_argument('--projection_dim', default=128, type=int,
                        help='Projection Head 输出维度 (768→128，用于对比学习)')
    parser.add_argument('--projection_hidden_dim', default=256, type=int,
                        help='Projection Head 隐藏层维度 (default: 256)')
    parser.add_argument('--discriminator_hidden_dim', default=64, type=int,
                        help='Domain Discriminator 隐藏层维度 (default: 64)')
    parser.add_argument('--discriminator_dropout', default=0.1, type=float,
                        help='Domain Discriminator Dropout 概率 (default: 0.1)')
    parser.add_argument('--num_sensors', default=3, type=int,
                        help='传感器数量 (GelSight, DIGIT, DuraGel = 3)')

    # ====================================================================
    # 📈 优化器参数 (✅ Stage-2 特定学习率策略)
    # ====================================================================
    # 学习率
    parser.add_argument('--lr', default=3e-4, type=float,
                        help='Projection Head 和 Discriminator 的学习率 (default: 3e-4)')
    parser.add_argument('--lr_encoder', default=1e-4, type=float,
                        help='Encoder 微调学习率 (更小，避免破坏预训练权重) (default: 1e-4)')
    parser.add_argument('--min_lr', default=1e-6, type=float,
                        help='Cosine 学习率调度的最小值 (default: 1e-6)')
    
    # 学习率调度
    parser.add_argument('--warmup_epochs', default=5, type=int,
                        help='学习率预热轮数 (default: 5)')
    parser.add_argument('--lr_schedule', default='cosine', type=str,
                        choices=['cosine', 'step', 'constant'],
                        help='学习率调度策略 (default: cosine)')
    
    # 正则化
    parser.add_argument('--weight_decay', default=0.05, type=float,
                        help='AdamW 权重衰减系数 (default: 0.05)')
    parser.add_argument('--clip_grad', default=1.0, type=float,
                        help='梯度裁剪最大范数，防止梯度爆炸 (default: 1.0)')

    # ====================================================================
    # 📊 数据加载参数 (✅ Stage-2 专用)
    # ====================================================================
    parser.add_argument('--data_path', 
                        default='/home/shipeng/PhysioTouch/data/TacQuad',
                        type=str,
                        help='TacQuad 数据集根目录路径 (单数据集模式，已弃用)')
    
    # 多数据集支持（新增，用于两阶段训练架构）
    parser.add_argument('--data_sources', 
                        default=['Fine'], 
                        type=str, 
                        nargs='+',
                        choices=['Fine', 'Indoor', 'Outdoor'],
                        help='数据源列表，支持多数据集混合训练 (例如: Fine Indoor Outdoor)')
    parser.add_argument('--data_root_fine', 
                        default='./Tacquad/',
                        type=str,
                        help='Fine数据集路径 (精细数据，30 objects)')
    parser.add_argument('--data_root_indoor', 
                        default='./Tacquad/',
                        type=str,
                        help='Indoor数据集路径 (室内数据，40 objects)')
    parser.add_argument('--data_root_outdoor', 
                        default='./Tacquad/',
                        type=str,
                        help='Outdoor数据集路径 (室外数据，40 objects)')
    
    parser.add_argument('--num_workers', default=8, type=int,
                        help='DataLoader 的工作进程数 (default: 8)')
    parser.add_argument('--pin_mem', action='store_true', default=True,
                        help='是否将数据固定在CPU内存，加速GPU传输')
    parser.add_argument('--augmentation', action='store_true', default=True,
                        help='是否启用数据增强 (ColorJitter等，不含RandomFlip)')
    parser.add_argument('--color_jitter_strength', default=0.4, type=float,
                        help='ColorJitter 强度 (default: 0.4)')
    parser.add_argument('--train_split_ratio', default=0.9, type=float,
                        help='训练集比例 (default: 0.9, 即90%% train, 10%% val)')
    parser.add_argument('--random_seed', default=42, type=int,
                        help='数据分割随机种子 (default: 42, 用于可复现性)')

    # ====================================================================
    # 💾 检查点和日志参数 (✅ Stage-2 专用路径)
    # ====================================================================
    parser.add_argument('--output_dir', default='./log/stage2a', type=str,
                        help='检查点和日志保存路径 (按阶段区分)')
    parser.add_argument('--log_dir', default='./log/stage2a', type=str,
                        help='TensorBoard/Wandb 日志保存路径')
    parser.add_argument('--resume', default='', type=str,
                        help='从检查点恢复训练的路径 (用于续训或阶段衔接)')
    parser.add_argument('--start_epoch', default=0, type=int,
                        help='起始epoch编号 (从检查点恢复时使用)')
    parser.add_argument('--save_freq', default=10, type=int,
                        help='每N个epoch保存一次带编号的检查点 (default: 10)')
    parser.add_argument('--eval_freq', default=5, type=int,
                        help='每N个epoch进行一次验证集评估 (default: 5)')
    parser.add_argument('--keep_last_n', default=2, type=int,
                        help='只保留最近N个带编号的检查点，节省磁盘空间 (default: 2)')
    parser.add_argument('--early_stopping_patience', default=15, type=int,
                        help='Early Stopping耐心值：N个epoch无改进则停止 (default: 15, 0表示禁用)')
    parser.add_argument('--early_stopping_min_delta', default=0.001, type=float,
                        help='Early Stopping最小改进阈值 (default: 0.001)')

    # ====================================================================
    # 📡 Wandb 参数 (✅ Stage-2 专用实验跟踪)
    # ====================================================================
    parser.add_argument('--wandb_project', default='PhysioTouch-Stage2', 
                        type=str,
                        help='Wandb 项目名称')
    parser.add_argument('--wandb_name', default=None, type=str,
                        help='Wandb 运行名称 (默认自动生成: 日期_stage)')
    parser.add_argument('--disable_wandb', action='store_true',
                        help='是否禁用 Wandb 日志记录')
    parser.add_argument('--wandb_tags', default=None, type=str, nargs='+',
                        help='Wandb 标签，用于实验分类 (例如: ablation, baseline)')

    # ====================================================================
    # 🌐 分布式训练参数 (✅ 多GPU训练支持)
    # ====================================================================
    parser.add_argument('--world_size', default=1, type=int,
                        help='分布式训练的总进程数 (单GPU=1)')
    parser.add_argument('--local_rank', default=-1, type=int,
                        help='分布式训练的本地rank (-1表示非分布式)')
    parser.add_argument('--dist_on_itp', action='store_true',
                        help='是否在ITP集群上进行分布式训练')
    parser.add_argument('--dist_url', default='env://', type=str,
                        help='分布式训练初始化URL (default: env://)')
    parser.add_argument('--distributed', action='store_true',
                        help='是否启用分布式训练 (多GPU时设置)')

    # ====================================================================
    # 🧪 调试和监控参数 (✅ Stage-2 特定)
    # ====================================================================
    parser.add_argument('--print_freq', default=20, type=int,
                        help='训练日志打印频率 (每N个iteration打印一次)')
    parser.add_argument('--monitor_gradient', action='store_true',
                        help='是否监控梯度范数和冲突（用于调试）')
    parser.add_argument('--debug_mode', action='store_true',
                        help='调试模式：只训练少量batch，快速验证流程')
    parser.add_argument('--visualize_freq', default=50, type=int,
                        help='可视化频率 (每N个epoch可视化一次t-SNE)')

    return parser


# ====================================================================
# 🔧 阶段特定的默认配置函数
# ====================================================================
def get_stage2a_defaults():
    """
    Stage-2a 默认配置：对齐预热
    
    目标: 学习跨传感器的对齐表征，不进行去域
    策略: 只使用 Multi-Positive InfoNCE Loss
    """
    return {
        'stage': '2a',
        'epochs': 30,
        'batch_size': 64,
        'lambda_im': 0.0,  # 不使用去域损失
        'lr': 3e-4,
        'lr_encoder': 1e-4,
        'freeze_blocks': 8,  # 冻结前8层，微调后4层
        'warmup_epochs': 5,
        'temperature': 0.07,
        'use_semi_hard_negatives': True,
        'output_dir': './log/stage2a_alignment',
        'log_dir': './log/stage2a_alignment',
        'wandb_name': 'stage2a_alignment',
    }


def get_stage2b_defaults():
    """
    Stage-2b 默认配置：去域优化 (改进版)
    
    目标: 显式移除传感器身份信息，增强跨域泛化
    策略: Multi-Positive InfoNCE + InfoMax-Share (延迟启动+渐进增长)
    
    改进点:
    - Temperature降低: 0.07 → 0.05 (增强判别性)
    - Lambda_im降低: 0.05→0.2 改为 0.0→0.10 (减少特征坍缩)
    - 延迟启动: 前30% epoch专注判别学习
    - 渐进增长: 中间40% epoch逐步引入域不变性
    """
    return {
        'stage': '2b',
        'epochs': 60,
        'batch_size': 64,
        'lambda_im_start': 0.0,       # 延迟启动，从0开始
        'lambda_im_end': 0.10,        # 降低最大值，避免特征坍缩
        'lambda_im_warmup_ratio': 0.3,  # 前30% epoch (18 epochs) lambda_im=0
        'lambda_im_rampup_ratio': 0.4,  # 中间40% epoch (24 epochs) 渐进增长
        'lr': 3e-4,
        'lr_encoder': 1e-4,
        'freeze_blocks': 8,
        'warmup_epochs': 5,
        'temperature': 0.05,          # 降低温度，增强判别性
        'use_semi_hard_negatives': True,
        'resume': './log/stage2a_alignment/best.pth',  # 从Stage-2a衔接
        'output_dir': './log/stage2b_improved',
        'log_dir': './log/stage2b_improved',
        'wandb_name': 'stage2b_improved',
    }


def get_stage2c_defaults():
    """
    Stage-2c 默认配置：Group-DRO 鲁棒性
    
    目标: 平衡不同传感器的性能，避免某些传感器欠拟合
    策略: Multi-Positive InfoNCE + InfoMax-Share + Group-DRO
    """
    return {
        'stage': '2c',
        'epochs': 30,
        'batch_size': 64,
        'lambda_im': 0.2,  # 固定最大值
        'use_group_dro': True,
        'group_dro_eta': 0.01,
        'lr': 1e-4,  # 更小的学习率，避免过度微调
        'lr_encoder': 5e-5,  # 更小的encoder学习率
        'freeze_blocks': 6,  # 解冻更多层（前6层冻结，后6层微调）
        'warmup_epochs': 3,
        'temperature': 0.07,
        'use_semi_hard_negatives': True,
        'resume': './log/stage2b_infomax/best.pth',  # 从Stage-2b衔接
        'output_dir': './log/stage2c_groupdro',
        'log_dir': './log/stage2c_groupdro',
        'wandb_name': 'stage2c_groupdro',
    }


def apply_stage_defaults(args):
    """
    根据训练阶段自动应用默认配置
    
    用法:
        parser = parse_args()
        args = parser.parse_args()
        args = apply_stage_defaults(args)
    
    优先级: 命令行参数 > 阶段默认值
    """
    stage_defaults = {
        '2a': get_stage2a_defaults(),
        '2b': get_stage2b_defaults(),
        '2c': get_stage2c_defaults(),
    }
    
    if args.stage in stage_defaults:
        defaults = stage_defaults[args.stage]
        
        # 只在用户未显式指定时应用默认值
        # 判断方法：检查参数值是否等于 parser 的默认值
        parser_defaults = {
            'epochs': 60,
            'batch_size': 64,
            'lambda_im': 0.0,
            'output_dir': './log/stage2a',
            'log_dir': './log/stage2a',
        }
        
        for key, value in defaults.items():
            current_value = getattr(args, key, None)
            
            # 如果是路径参数或关键配置，且未被显式修改，则应用默认值
            if key in ['output_dir', 'log_dir', 'resume', 'wandb_name']:
                if current_value == parser_defaults.get(key, None) or current_value is None:
                    setattr(args, key, value)
            # 如果是数值参数，且等于通用默认值，则应用阶段默认值
            elif key in ['epochs', 'batch_size', 'lr', 'lr_encoder']:
                if current_value == parser_defaults.get(key, current_value):
                    setattr(args, key, value)
            # 其他参数直接应用
            elif not hasattr(args, key):
                setattr(args, key, value)
    
    return args


# ====================================================================
# 📝 配置打印和验证
# ====================================================================
def print_config(args):
    """美化打印配置信息"""
    print("\n" + "=" * 70)
    print(f"  PhysioTouch Stage-2 Training Configuration")
    print(f"  Training Stage: {args.stage.upper()}")
    print("=" * 70)
    
    print("\n🎯 基础配置:")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Gradient accumulation: {args.accum_iter}")
    print(f"  Device: {args.device}")
    print(f"  Random seed: {args.seed}")
    
    print("\n🔄 Stage-2 特定:")
    print(f"  Lambda_im: {args.lambda_im}")
    if args.stage == '2b':
        print(f"  Lambda_im schedule: {args.lambda_im_start:.3f} → {args.lambda_im_end:.3f} (linear)")
    print(f"  Temperature: {args.temperature}")
    print(f"  Semi-hard negatives: {args.use_semi_hard_negatives}")
    if hasattr(args, 'use_group_dro') and args.use_group_dro:
        print(f"  Group-DRO: Enabled (η={args.group_dro_eta})")
    
    print("\n🤖 模型配置:")
    print(f"  Stage-1 checkpoint: {args.stage1_checkpoint}")
    print(f"  Freeze blocks: {args.freeze_blocks}/12 (ViT-B/16)")
    print(f"  Projection dim: 768 → {args.projection_dim}")
    print(f"  Projection hidden: {args.projection_hidden_dim}")
    if hasattr(args, 'use_group_dro') and args.use_group_dro:
        print(f"  Discriminator hidden: {args.discriminator_hidden_dim}")
    
    print("\n📈 优化器:")
    print(f"  LR (projection): {args.lr}")
    print(f"  LR (encoder): {args.lr_encoder}")
    print(f"  Min LR: {args.min_lr}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Gradient clip: {args.clip_grad}")
    print(f"  Warmup epochs: {args.warmup_epochs}")
    print(f"  LR schedule: {args.lr_schedule}")
    
    print("\n📊 数据加载:")
    print(f"  Data path: {args.data_path}")
    print(f"  Num workers: {args.num_workers}")
    print(f"  Pin memory: {args.pin_mem}")
    print(f"  Augmentation: {args.augmentation}")
    
    print("\n💾 输出路径:")
    print(f"  Output dir: {args.output_dir}")
    print(f"  Log dir: {args.log_dir}")
    if args.resume:
        print(f"  Resume from: {args.resume}")
    
    print("\n📡 Logging:")
    print(f"  Wandb project: {args.wandb_project}")
    if not args.disable_wandb:
        print(f"  Wandb run: {args.wandb_name if args.wandb_name else 'auto-generated'}")
    else:
        print(f"  Wandb: Disabled")
    
    print("=" * 70 + "\n")


def validate_config(args):
    """
    验证配置合法性
    
    检查项:
    1. Stage-1 checkpoint 是否存在
    2. freeze_blocks 是否在合理范围
    3. lambda_im 是否在 [0, 1] 范围
    4. 数据路径是否存在
    5. 阶段衔接检查 (Stage-2b/2c 是否有 resume)
    """
    errors = []
    warnings = []
    
    # 检查 Stage-1 checkpoint 是否存在
    if not os.path.exists(args.stage1_checkpoint):
        errors.append(
            f"Stage-1 checkpoint not found: {args.stage1_checkpoint}\n"
            f"   Please train Stage-1 first or provide correct path."
        )
    
    # 检查 freeze_blocks 合理性
    if args.freeze_blocks < 0 or args.freeze_blocks > 12:
        errors.append(
            f"freeze_blocks must be in [0, 12], got {args.freeze_blocks}\n"
            f"   ViT-B/16 has 12 transformer blocks in total."
        )
    
    # 检查 lambda_im 范围
    if args.lambda_im < 0 or args.lambda_im > 1:
        errors.append(f"lambda_im must be in [0, 1], got {args.lambda_im}")
    
    if hasattr(args, 'lambda_im_start') and (args.lambda_im_start < 0 or args.lambda_im_start > 1):
        errors.append(f"lambda_im_start must be in [0, 1], got {args.lambda_im_start}")
    
    if hasattr(args, 'lambda_im_end') and (args.lambda_im_end < 0 or args.lambda_im_end > 1):
        errors.append(f"lambda_im_end must be in [0, 1], got {args.lambda_im_end}")
    
    # 检查数据路径是否存在
    if not os.path.exists(args.data_path):
        warnings.append(
            f"Data path not found: {args.data_path}\n"
            f"   Please ensure TacQuad dataset is downloaded."
        )
    
    # 检查阶段衔接
    if args.stage == '2b' and not args.resume:
        warnings.append(
            f"Stage-2b training without resume from Stage-2a.\n"
            f"   Recommended: --resume ./log/stage2a_alignment/best.pth"
        )
    
    if args.stage == '2c' and not args.resume:
        warnings.append(
            f"Stage-2c training without resume from Stage-2b.\n"
            f"   Recommended: --resume ./log/stage2b_infomax/best.pth"
        )
    
    # 检查 Group-DRO 配置
    if args.stage == '2c' and not getattr(args, 'use_group_dro', False):
        warnings.append(
            f"Stage-2c is designed for Group-DRO, but use_group_dro=False.\n"
            f"   Consider setting --use_group_dro"
        )
    
    # 打印结果
    if errors:
        print("\n❌ Configuration Errors:")
        for i, err in enumerate(errors, 1):
            print(f"  {i}. {err}")
        raise ValueError("Configuration validation failed! Please fix the errors above.")
    
    if warnings:
        print("\n⚠️  Configuration Warnings:")
        for i, warn in enumerate(warnings, 1):
            print(f"  {i}. {warn}")
        print()
    
    if not errors and not warnings:
        print("✅ Configuration validation passed!\n")


# ====================================================================
# 🧪 测试和示例
# ====================================================================
if __name__ == '__main__':
    """测试配置文件"""
    import sys
    
    print("\n" + "=" * 70)
    print("  config2.py - Stage-2 Configuration Test")
    print("=" * 70)
    
    # 测试 Stage-2a
    print("\n📋 Testing Stage-2a defaults...")
    parser = parse_args()
    args = parser.parse_args(['--stage', '2a'])
    args = apply_stage_defaults(args)
    print_config(args)
    
    try:
        validate_config(args)
    except ValueError as e:
        print(f"Expected validation error: {e}")
    
    print("\n" + "=" * 70)
    print("✅ Config2.py test completed!")
    print("=" * 70)
    
    print("\n📖 Usage Examples:")
    print("\n1. Stage-2a (Alignment Pre-training):")
    print("   python Stage2_main.py --stage 2a")
    
    print("\n2. Stage-2b (InfoMax-Share):")
    print("   python Stage2_main.py --stage 2b --resume ./log/stage2a_alignment/best.pth")
    
    print("\n3. Stage-2c (Group-DRO):")
    print("   python Stage2_main.py --stage 2c --use_group_dro --resume ./log/stage2b_infomax/best.pth")
    
    print("\n4. Custom Configuration:")
    print("   python Stage2_main.py --stage 2a --batch_size 32 --epochs 50 --lr 1e-4")
    
    print()

