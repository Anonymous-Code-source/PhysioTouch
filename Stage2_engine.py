"""
Stage2_engine.py - Stage-2 跨传感器无感表征学习训练引擎

功能:
- train_one_epoch(): 单个 epoch 的训练循环
- validate(): 验证集评估
- 支持 Multi-Positive InfoNCE Loss + InfoMax-Share Loss
- 支持监控指标（域探针准确率、相似度统计、表征标准差）

版本: v1.0
日期: 2025-11-01
"""

import math
import sys
import torch
import torch.nn.functional as F
from typing import Dict, Optional

import util.misc as misc
import util.lr_sched as lr_sched

from losses.multi_positive_infonce import (
    multi_positive_infonce_loss,
    compute_similarity_statistics
)
from losses.infomax_share import (
    infomax_uniform_kl_loss,
    compute_domain_probe_accuracy,
    compute_representation_std
)


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    args=None,
    wandb_log=True
):
    """
    训练一个 epoch（Stage-2 跨传感器对齐）
    
    Args:
        model: Stage2Model 实例
        data_loader: Stage-2 配对数据加载器
        optimizer: 优化器
        device: 训练设备 (cuda/cpu)
        epoch: 当前 epoch 编号
        loss_scaler: 混合精度训练的损失缩放器
        args: 训练参数配置
        wandb_log: 是否使用 Wandb 记录
        
    Returns:
        dict: 训练统计信息
    """
    model.train(True)
    
    # 初始化 metric logger
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('loss', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_mp', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_im', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    
    header = f'Epoch: [{epoch}]'
    print_freq = 20
    
    accum_iter = getattr(args, 'accum_iter', 1)
    optimizer.zero_grad()
    
    # 获取训练配置
    lambda_im = getattr(args, 'lambda_im', 0.0)  # InfoMax-Share 权重
    temperature = getattr(args, 'temperature', 0.07)
    use_semi_hard = getattr(args, 'use_semi_hard_negatives', True)
    
    print(f'🎯 Stage-2 Training Configuration:')
    print(f'   Temperature: {temperature}')
    print(f'   Lambda_im: {lambda_im}')
    print(f'   Semi-hard negatives: {use_semi_hard}')
    print(f'   Gradient accumulation: {accum_iter}')
    
    # 用于累积监控指标
    total_domain_acc = 0.0
    total_repr_std = 0.0
    total_same_sim = 0.0
    total_diff_sim = 0.0
    metric_count = 0
    
    # ====================================================================
    # 训练循环
    # ====================================================================
    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        
        # 学习率调度
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, 
                data_iter_step / len(data_loader) + epoch, 
                args
            )
        
        # 将数据移到设备
        # batch: {'gelsight': [B,4,3,224,224], 'digit': [...], 'duragel': [...]}
        for sensor in ['gelsight', 'digit', 'duragel']:
            batch[sensor] = batch[sensor].to(device, non_blocking=True)
        
        # ================================================================
        # 前向传播（混合精度）
        # ================================================================
        with torch.cuda.amp.autocast():
            # 提取表征
            z_dict = {}
            for sensor in ['gelsight', 'digit', 'duragel']:
                # DataLoader 提供 4 帧，但 Stage-1 期望 3 帧
                # 从 [B, 4, 3, 224, 224] 切片为 [B, 3, 3, 224, 224]
                imgs = batch[sensor][:, :3, :, :, :]  # 只取前 3 帧
                z = model(imgs, sensor_type=None)  # [B, 128]
                z_dict[sensor] = z
            
            # ================================================================
            # 计算损失
            # ================================================================
            # (1) Multi-Positive InfoNCE Loss
            loss_mp = multi_positive_infonce_loss(
                z_dict,
                temperature=temperature,
                use_semi_hard_negatives=use_semi_hard
            )
            
            # (2) InfoMax-Share Loss
            if lambda_im > 0 and model.discriminator is not None:
                z_all = torch.cat([z_dict[s] for s in ['gelsight', 'digit', 'duragel']], dim=0)
                loss_im = infomax_uniform_kl_loss(
                    z_all,
                    model.discriminator,
                    num_sensors=3
                )
            else:
                loss_im = torch.tensor(0.0, device=device)
            
            # (3) 总损失
            loss = loss_mp + lambda_im * loss_im
        
        # 检查损失有效性
        if not math.isfinite(loss.item()):
            print(f"⚠️  Warning: loss is {loss.item()}, skipping this batch")
            continue
        
        loss_value = loss.item()
        loss_mp_value = loss_mp.item()
        loss_im_value = loss_im.item() if isinstance(loss_im, torch.Tensor) else 0.0
        
        # ================================================================
        # 反向传播和优化
        # ================================================================
        loss = loss / accum_iter
        loss_scaler(
            loss,
            optimizer,
            parameters=model.parameters(),
            update_grad=(data_iter_step + 1) % accum_iter == 0
        )
        
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        
        # ================================================================
        # 计算监控指标（不需要梯度）
        # ================================================================
        with torch.no_grad():
            # 相似度统计
            stats = compute_similarity_statistics(z_dict)
            
            # 域探针准确率
            if model.discriminator is not None:
                domain_acc = compute_domain_probe_accuracy(z_dict, model.discriminator)
            else:
                domain_acc = 0.0
            
            # 表征标准差（防止塌缩）
            repr_std = compute_representation_std(z_dict)
            
            # 累积指标
            total_domain_acc += domain_acc
            total_repr_std += repr_std
            total_same_sim += stats['same_contact_sim_mean']
            total_diff_sim += stats['diff_contact_sim_mean']
            metric_count += 1
        
        # 同步所有进程（分布式训练）
        torch.cuda.synchronize()
        
        # 更新 metric logger
        metric_logger.update(loss=loss_value)
        metric_logger.update(loss_mp=loss_mp_value)
        metric_logger.update(loss_im=loss_im_value)
        
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)
        
        # ================================================================
        # Wandb 日志（可选）
        # ================================================================
        if wandb_log and data_iter_step % print_freq == 0:
            try:
                import wandb
                wandb.log({
                    'train/loss': loss_value,
                    'train/loss_mp': loss_mp_value,
                    'train/loss_im': loss_im_value,
                    'train/lr': lr,
                    'train/domain_acc': domain_acc,
                    'train/repr_std': repr_std,
                    'train/same_contact_sim': stats['same_contact_sim_mean'],
                    'train/diff_contact_sim': stats['diff_contact_sim_mean'],
                    'epoch': epoch,
                    'iter': data_iter_step
                })
            except ImportError:
                pass  # Wandb 未安装
    
    # ====================================================================
    # Epoch 结束统计
    # ====================================================================
    metric_logger.synchronize_between_processes()
    
    # 计算平均监控指标
    avg_domain_acc = total_domain_acc / max(metric_count, 1)
    avg_repr_std = total_repr_std / max(metric_count, 1)
    avg_same_sim = total_same_sim / max(metric_count, 1)
    avg_diff_sim = total_diff_sim / max(metric_count, 1)
    
    print(f"\n📊 Epoch {epoch} Training Summary:")
    print(f"   Averaged stats: {metric_logger}")
    print(f"   Domain probe accuracy: {avg_domain_acc*100:.2f}%")
    print(f"   Representation std: {avg_repr_std:.4f}")
    print(f"   Same contact similarity: {avg_same_sim:.4f}")
    print(f"   Diff contact similarity: {avg_diff_sim:.4f}")
    
    # 返回统计信息
    return {
        'loss': metric_logger.meters['loss'].global_avg,
        'loss_mp': metric_logger.meters['loss_mp'].global_avg,
        'loss_im': metric_logger.meters['loss_im'].global_avg,
        'lr': metric_logger.meters['lr'].value,
        'domain_acc': avg_domain_acc,
        'repr_std': avg_repr_std,
        'same_contact_sim': avg_same_sim,
        'diff_contact_sim': avg_diff_sim
    }


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    args=None,
    wandb_log=True
):
    """
    验证集评估
    
    Args:
        model: Stage2Model 实例
        data_loader: 验证集数据加载器
        device: 设备
        args: 参数配置
        wandb_log: 是否使用 Wandb 记录
        
    Returns:
        dict: 验证统计信息
    """
    model.eval()
    
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('loss', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_mp', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_im', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    
    header = 'Validation:'
    print_freq = 10
    
    # 获取配置
    lambda_im = getattr(args, 'lambda_im', 0.0)
    temperature = getattr(args, 'temperature', 0.07)
    use_semi_hard = getattr(args, 'use_semi_hard_negatives', True)
    
    # 累积监控指标
    total_domain_acc = 0.0
    total_repr_std = 0.0
    total_same_sim = 0.0
    total_diff_sim = 0.0
    metric_count = 0
    
    # ====================================================================
    # 验证循环
    # ====================================================================
    for batch in metric_logger.log_every(data_loader, print_freq, header):
        
        # 将数据移到设备
        for sensor in ['gelsight', 'digit', 'duragel']:
            batch[sensor] = batch[sensor].to(device, non_blocking=True)
        
        # 前向传播
        z_dict = {}
        for sensor in ['gelsight', 'digit', 'duragel']:
            # DataLoader 提供 4 帧，但 Stage-1 期望 3 帧
            # 从 [B, 4, 3, 224, 224] 切片为 [B, 3, 3, 224, 224]
            imgs = batch[sensor][:, :3, :, :, :]  # 只取前 3 帧
            z = model(imgs, sensor_type=None)
            z_dict[sensor] = z
        
        # 计算损失
        loss_mp = multi_positive_infonce_loss(
            z_dict,
            temperature=temperature,
            use_semi_hard_negatives=use_semi_hard
        )
        
        if lambda_im > 0 and model.discriminator is not None:
            z_all = torch.cat([z_dict[s] for s in ['gelsight', 'digit', 'duragel']], dim=0)
            loss_im = infomax_uniform_kl_loss(z_all, model.discriminator, num_sensors=3)
        else:
            loss_im = torch.tensor(0.0, device=device)
        
        loss = loss_mp + lambda_im * loss_im
        
        # 计算监控指标
        stats = compute_similarity_statistics(z_dict)
        
        if model.discriminator is not None:
            domain_acc = compute_domain_probe_accuracy(z_dict, model.discriminator)
        else:
            domain_acc = 0.0
        
        repr_std = compute_representation_std(z_dict)
        
        # 累积
        total_domain_acc += domain_acc
        total_repr_std += repr_std
        total_same_sim += stats['same_contact_sim_mean']
        total_diff_sim += stats['diff_contact_sim_mean']
        metric_count += 1
        
        # 更新 logger
        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_mp=loss_mp.item())
        metric_logger.update(loss_im=loss_im.item() if isinstance(loss_im, torch.Tensor) else 0.0)
    
    # ====================================================================
    # 汇总结果
    # ====================================================================
    metric_logger.synchronize_between_processes()
    
    avg_domain_acc = total_domain_acc / max(metric_count, 1)
    avg_repr_std = total_repr_std / max(metric_count, 1)
    avg_same_sim = total_same_sim / max(metric_count, 1)
    avg_diff_sim = total_diff_sim / max(metric_count, 1)
    
    print(f"\n📊 Validation Summary:")
    print(f"   {metric_logger}")
    print(f"   Domain probe accuracy: {avg_domain_acc*100:.2f}%")
    print(f"   Representation std: {avg_repr_std:.4f}")
    print(f"   Same contact similarity: {avg_same_sim:.4f}")
    print(f"   Diff contact similarity: {avg_diff_sim:.4f}")
    
    # Wandb 日志
    if wandb_log:
        try:
            import wandb
            wandb.log({
                'val/loss': metric_logger.meters['loss'].global_avg,
                'val/loss_mp': metric_logger.meters['loss_mp'].global_avg,
                'val/loss_im': metric_logger.meters['loss_im'].global_avg,
                'val/domain_acc': avg_domain_acc,
                'val/repr_std': avg_repr_std,
                'val/same_contact_sim': avg_same_sim,
                'val/diff_contact_sim': avg_diff_sim
            })
        except ImportError:
            pass
    
    return {
        'loss': metric_logger.meters['loss'].global_avg,
        'loss_mp': metric_logger.meters['loss_mp'].global_avg,
        'loss_im': metric_logger.meters['loss_im'].global_avg,
        'domain_acc': avg_domain_acc,
        'repr_std': avg_repr_std,
        'same_contact_sim': avg_same_sim,
        'diff_contact_sim': avg_diff_sim
    }

