"""
Stage2_main.py - Stage-2 跨传感器无感表征学习主训练脚本

功能:
- Stage-2a: 对齐预热（λ_im = 0）
- Stage-2b: 去域优化（λ_im = 0.05→0.2）
- Stage-2c: Group-DRO（可选）

版本: v2.0
日期: 2025-11-01
更新: 使用 config2.py 管理配置，与 Stage-1 完全分离
"""

import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn

import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler

from model.stage2_model import load_stage1_encoder, Stage2Model
from dataloader.build_dataloaders import build_stage2_dataloader
from Stage2_engine import train_one_epoch, validate

# 从 config2.py 导入配置管理函数
from config2 import parse_args, apply_stage_defaults, print_config, validate_config

# Wandb (可选)
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️  Wandb not installed, logging disabled")


def get_lambda_im_schedule(epoch, args):
    """
    获取当前 epoch 的 lambda_im 值
    
    Stage-2a: lambda_im = 0 (只对齐)
    Stage-2b: lambda_im 延迟启动 + 渐进增长
        - 前30% epochs: lambda_im = 0 (专注判别学习)
        - 中间40% epochs: lambda_im 线性增长 0 → lambda_im_end
        - 后30% epochs: lambda_im = lambda_im_end (平衡状态)
    Stage-2c: lambda_im = 0.2 (固定)
    """
    if args.stage == '2a':
        return 0.0
    elif args.stage == '2b':
        # 延迟启动策略 (改进版)
        warmup_ratio = getattr(args, 'lambda_im_warmup_ratio', 0.3)  # 前30%不启用
        rampup_ratio = getattr(args, 'lambda_im_rampup_ratio', 0.4)  # 中间40%渐进
        
        total_epochs = args.epochs
        warmup_epochs = int(total_epochs * warmup_ratio)
        rampup_epochs = int(total_epochs * rampup_ratio)
        
        if epoch < warmup_epochs:
            # 阶段1: 专注判别学习
            return 0.0
        elif epoch < warmup_epochs + rampup_epochs:
            # 阶段2: 渐进引入域不变性
            progress = (epoch - warmup_epochs) / rampup_epochs
            lambda_im = args.lambda_im_start + (args.lambda_im_end - args.lambda_im_start) * progress
            return lambda_im
        else:
            # 阶段3: 平衡状态
            return args.lambda_im_end
    elif args.stage == '2c':
        return args.lambda_im_end
    else:
        return args.lambda_im


def main(args):
    """主训练函数"""
    
    # ====================================================================
    # 应用阶段默认值并验证配置
    # ====================================================================
    args = apply_stage_defaults(args)
    validate_config(args)
    
    # ====================================================================
    # 初始化分布式训练
    # ====================================================================
    misc.init_distributed_mode(args)
    
    # 美化打印配置
    print_config(args)
    
    device = torch.device(args.device)
    
    # 固定随机种子
    seed = args.seed
    torch.manual_seed(seed)
    cudnn.benchmark = True
    
    # ====================================================================
    # 创建输出目录
    # ====================================================================
    if misc.is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)
    
    # ====================================================================
    # 创建 DataLoader
    # ====================================================================
    print('\n' + '=' * 70)
    print('Loading Data')
    print('=' * 70)
    
    train_loader = build_stage2_dataloader(
        stage=args.stage,
        split='train',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        train_split_ratio=args.train_split_ratio,
        random_seed=args.random_seed,
        data_sources=args.data_sources,
        data_root_fine=args.data_root_fine,
        data_root_indoor=args.data_root_indoor,
        data_root_outdoor=args.data_root_outdoor
    )
    
    val_loader = build_stage2_dataloader(
        stage=args.stage,
        split='val',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        train_split_ratio=args.train_split_ratio,
        random_seed=args.random_seed,
        data_sources=args.data_sources,
        data_root_fine=args.data_root_fine,
        data_root_indoor=args.data_root_indoor,
        data_root_outdoor=args.data_root_outdoor
    )
    
    print(f'✅ Train samples: {len(train_loader.dataset)}')
    print(f'✅ Val samples: {len(val_loader.dataset)}')
    print(f'✅ Train batches: {len(train_loader)}')
    print(f'✅ Val batches: {len(val_loader)}')
    
    # ====================================================================
    # 创建模型
    # ====================================================================
    print('\n' + '=' * 70)
    print('Creating Model')
    print('=' * 70)
    
    # 加载 Stage-1 encoder
    stage1_model = load_stage1_encoder(
        args.stage1_checkpoint,
        device=device
    )
    
    # 创建 Stage-2 model
    model = Stage2Model(
        stage1_model=stage1_model,
        freeze_blocks=args.freeze_blocks,
        projection_dim=args.projection_dim,
        use_discriminator=True
    )
    model.to(device)
    
    # 打印参数统计
    param_stats = model.get_param_count()
    print(f"\n📊 Model Statistics:")
    print(f"   Total parameters: {param_stats['total']:,}")
    print(f"   Trainable parameters: {param_stats['trainable']:,} ({param_stats['trainable_pct']:.1f}%)")
    print(f"   - Encoder: {param_stats['encoder']:,}")
    print(f"   - Projection: {param_stats['projection']:,}")
    print(f"   - Discriminator: {param_stats['discriminator']:,}")
    
    model_without_ddp = model
    print(f"✅ Model created on {device}")
    
    # ====================================================================
    # 创建优化器（不同组件不同学习率）
    # ====================================================================
    print('\n' + '=' * 70)
    print('Creating Optimizer')
    print('=' * 70)
    
    param_groups = model.get_trainable_params()
    
    optimizer_params = [
        {'params': param_groups['encoder'], 'lr': args.lr_encoder, 'name': 'encoder'},
        {'params': param_groups['projection'], 'lr': args.lr, 'name': 'projection'},
        {'params': param_groups['discriminator'], 'lr': args.lr, 'name': 'discriminator'}
    ]
    
    optimizer = torch.optim.AdamW(
        optimizer_params,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95)
    )
    
    print(f"✅ Optimizer: AdamW")
    print(f"   - Encoder LR: {args.lr_encoder}")
    print(f"   - Projection LR: {args.lr}")
    print(f"   - Discriminator LR: {args.lr}")
    print(f"   - Weight decay: {args.weight_decay}")
    
    loss_scaler = NativeScaler()
    
    # ====================================================================
    # 加载 checkpoint (如果需要)
    # ====================================================================
    if args.resume:
        print(f'\n📂 Resuming from checkpoint: {args.resume}')
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        model_without_ddp.load_state_dict(checkpoint['model'])
        if 'optimizer' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
        print(f'✅ Resumed from epoch {args.start_epoch}')
    
    # ====================================================================
    # 初始化 Wandb
    # ====================================================================
    use_wandb = WANDB_AVAILABLE and not args.disable_wandb and misc.is_main_process()
    
    if use_wandb:
        run_name = args.wandb_name or f"stage{args.stage}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            tags=[f'stage{args.stage}']
        )
        
        # 定义指标
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        
        print(f'✅ Wandb initialized: {run_name}')
    else:
        print('⚠️  Wandb disabled')
    
    # ====================================================================
    # 训练循环
    # ====================================================================
    print('\n' + '=' * 70)
    print(f'Starting Training - Stage {args.stage}')
    print('=' * 70)
    print(f'Total epochs: {args.epochs}')
    print(f'Start epoch: {args.start_epoch}')
    print(f'Stage: {args.stage}')
    
    # 使用 same_contact_sim 作为主指标（越高越好）
    best_same_sim = -1.0
    best_diff_sim = float('inf')
    best_epoch = -1
    
    # Early Stopping设置
    early_stopping_patience = getattr(args, 'early_stopping_patience', 15)
    early_stopping_min_delta = getattr(args, 'early_stopping_min_delta', 0.001)
    epochs_no_improve = 0
    
    start_time = time.time()
    
    for epoch in range(args.start_epoch, args.epochs):
        
        # 更新 lambda_im (Stage-2b 线性增长)
        lambda_im = get_lambda_im_schedule(epoch, args)
        args.lambda_im = lambda_im
        
        print(f'\n{"="*70}')
        print(f'Epoch {epoch}/{args.epochs-1}')
        print(f'{"="*70}')
        print(f'Lambda_im: {lambda_im:.4f}')
        
        # ================================================================
        # 训练
        # ================================================================
        train_stats = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            args=args,
            wandb_log=use_wandb
        )
        
        # ================================================================
        # 验证
        # ================================================================
        if epoch % args.eval_freq == 0 or epoch == args.epochs - 1:
            val_stats = validate(
                model=model,
                data_loader=val_loader,
                device=device,
                args=args,
                wandb_log=use_wandb
            )
            
            # ================================================================
            # 域判别器崩溃检测和告警
            # ================================================================
            if misc.is_main_process():
                domain_collapse_ratio = val_stats.get('domain_collapse_ratio', 0.0)
                domain_acc_std = val_stats.get('domain_acc_std', 0.0)
                domain_acc_gelsight = val_stats.get('domain_acc_gelsight', 0.0)
                domain_acc_digit = val_stats.get('domain_acc_digit', 0.0)
                domain_acc_duragel = val_stats.get('domain_acc_duragel', 0.0)
                
                # 检测严重崩溃（超过50%的batch出现崩溃）
                if domain_collapse_ratio > 0.5:
                    print(f'\n🚨🚨🚨 CRITICAL WARNING: Domain Discriminator Collapse! 🚨🚨🚨')
                    print(f'   Collapse detected in {domain_collapse_ratio*100:.1f}% of validation batches!')
                    print(f'   Per-class acc: GelSight={domain_acc_gelsight*100:.1f}%, DIGIT={domain_acc_digit*100:.1f}%, DuraGel={domain_acc_duragel*100:.1f}%')
                    print(f'   Std={domain_acc_std:.4f} (should be < 0.05)')
                    print(f'   Recommendation: Consider reducing lambda_im or stopping training')
                    print(f'   Training may be producing degenerate representations!\n')
                
                # 检测部分崩溃（10-50%）
                elif domain_collapse_ratio > 0.1:
                    print(f'\n⚠️  WARNING: Potential domain discriminator instability')
                    print(f'   Collapse detected in {domain_collapse_ratio*100:.1f}% of validation batches')
                    print(f'   Per-class acc: GelSight={domain_acc_gelsight*100:.1f}%, DIGIT={domain_acc_digit*100:.1f}%, DuraGel={domain_acc_duragel*100:.1f}%')
                    print(f'   Monitor closely in next epochs\n')
            
            # 更新最佳模型（基于 same_contact_sim）
            current_same_sim = val_stats['same_contact_sim']
            current_diff_sim = val_stats['diff_contact_sim']
            
            # 主指标：same_contact_sim（越高越好）
            # 辅助约束：diff_contact_sim < 0.3（不同触摸相似度不能太高）
            is_best = False
            
            if current_diff_sim < 0.3:  # 辅助约束：确保模型没有崩溃
                if current_same_sim > best_same_sim + early_stopping_min_delta:
                    # 显著改进
                    is_best = True
                    improvement_msg = f"same_sim: {best_same_sim:.4f} → {current_same_sim:.4f} (+{current_same_sim - best_same_sim:.4f})"
            
            if is_best:
                best_same_sim = current_same_sim
                best_diff_sim = current_diff_sim
                best_epoch = epoch
                epochs_no_improve = 0
                
                if misc.is_main_process():
                    save_path = os.path.join(args.output_dir, 'best.pth')
                    torch.save({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch,
                        'scaler': loss_scaler.state_dict(),
                        'args': args,
                        'val_same_sim': best_same_sim,
                        'val_diff_sim': best_diff_sim
                    }, save_path)
                    print(f'✅ Best model saved: {save_path}')
                    print(f'   {improvement_msg}')
                    print(f'   diff_sim: {current_diff_sim:.4f} (辅助约束通过)')
            else:
                # 无改进
                epochs_no_improve += 1
                if misc.is_main_process():
                    reason = ""
                    if current_diff_sim >= 0.3:
                        reason = f" (diff_sim={current_diff_sim:.4f} >= 0.3, 辅助约束未通过)"
                    else:
                        reason = f" (same_sim={current_same_sim:.4f} <= {best_same_sim:.4f})"
                    print(f'⚠️  No improvement for {epochs_no_improve} epochs (best: {best_same_sim:.4f} at epoch {best_epoch}){reason}')
            
            # Early Stopping检查
            if early_stopping_patience > 0 and epochs_no_improve >= early_stopping_patience:
                if misc.is_main_process():
                    print(f'\n🛑 Early Stopping triggered!')
                    print(f'   No improvement for {early_stopping_patience} epochs')
                    print(f'   Best same_contact_sim: {best_same_sim:.4f} (epoch {best_epoch})')
                    print(f'   Best diff_contact_sim: {best_diff_sim:.4f}')
                    print(f'   Stopping training at epoch {epoch}')
                break
        
        # ================================================================
        # 保存 checkpoint (只保存 last.pth)
        # ================================================================
        if misc.is_main_process():
            # 每个epoch更新last.pth
            save_path = os.path.join(args.output_dir, 'last.pth')
            torch.save({
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'scaler': loss_scaler.state_dict(),
                'args': args,
            }, save_path)
            
            # 只在第一个和最后一个epoch打印保存信息
            if epoch == args.start_epoch or epoch == args.epochs - 1:
                print(f'💾 Last checkpoint saved: {save_path}')
        
        # Wandb 日志
        if use_wandb:
            wandb.log({
                'epoch': epoch,
                'train/loss': train_stats['loss'],
                'train/loss_mp': train_stats['loss_mp'],
                'train/loss_im': train_stats['loss_im'],
                'train/lr': train_stats['lr'],
                'lambda_im': lambda_im,
                'best_same_sim': best_same_sim,
                'best_diff_sim': best_diff_sim,
                'best_epoch': best_epoch
            })
    
    # ====================================================================
    # 训练结束
    # ====================================================================
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    
    print('\n' + '=' * 70)
    print('Training Completed')
    print('=' * 70)
    print(f'Total time: {total_time_str}')
    print(f'Best same_contact_sim: {best_same_sim:.4f} (epoch {best_epoch})')
    print(f'Best diff_contact_sim: {best_diff_sim:.4f}')
    print(f'\n📂 Saved models:')
    print(f'   - best.pth: Best same_contact_sim (epoch {best_epoch})')
    print(f'   - last.pth: Last epoch (epoch {args.epochs - 1})')
    print(f'\n💾 Output directory: {args.output_dir}')
    
    if use_wandb:
        wandb.finish()


if __name__ == '__main__':
    # 使用 config2.py 的参数解析器
    parser = parse_args()
    args = parser.parse_args()
    
    # 创建输出目录
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    main(args)

