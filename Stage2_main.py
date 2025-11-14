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
    Stage-2b: lambda_im 线性增长 (0.05 → 0.2)
    Stage-2c: lambda_im = 0.2 (固定)
    """
    if args.stage == '2a':
        return 0.0
    elif args.stage == '2b':
        # 线性增长
        progress = epoch / args.epochs
        lambda_im = args.lambda_im_start + (args.lambda_im_end - args.lambda_im_start) * progress
        return lambda_im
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
    
    best_val_loss = float('inf')
    best_epoch = -1
    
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
            
            # 更新最佳模型
            if val_stats['loss'] < best_val_loss:
                best_val_loss = val_stats['loss']
                best_epoch = epoch
                
                if misc.is_main_process():
                    save_path = os.path.join(args.output_dir, 'best.pth')
                    torch.save({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch,
                        'scaler': loss_scaler.state_dict(),
                        'args': args,
                        'val_loss': best_val_loss
                    }, save_path)
                    print(f'✅ Best model saved: {save_path}')
        
        # ================================================================
        # 保存 checkpoint
        # ================================================================
        if misc.is_main_process():
            if epoch % args.save_freq == 0 or epoch == args.epochs - 1:
                save_path = os.path.join(args.output_dir, f'checkpoint-{epoch}.pth')
                torch.save({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'scaler': loss_scaler.state_dict(),
                    'args': args,
                }, save_path)
                print(f'💾 Checkpoint saved: {save_path}')
            
            # 保存最后一个 epoch
            save_path = os.path.join(args.output_dir, 'last.pth')
            torch.save({
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'scaler': loss_scaler.state_dict(),
                'args': args,
            }, save_path)
        
        # Wandb 日志
        if use_wandb:
            wandb.log({
                'epoch': epoch,
                'train/loss': train_stats['loss'],
                'train/loss_mp': train_stats['loss_mp'],
                'train/loss_im': train_stats['loss_im'],
                'train/lr': train_stats['lr'],
                'lambda_im': lambda_im,
                'best_val_loss': best_val_loss,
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
    print(f'Best val loss: {best_val_loss:.4f} (epoch {best_epoch})')
    print(f'Checkpoints saved to: {args.output_dir}')
    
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

