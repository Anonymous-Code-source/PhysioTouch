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
    compute_domain_metrics_detailed,
    compute_representation_std
)
from losses.variance_regularization import (
    adaptive_variance_loss,
    compute_effective_rank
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
    metric_logger.add_meter('loss_var', misc.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    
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
    
    # 详细域判别器指标累积
    total_domain_acc_gelsight = 0.0
    total_domain_acc_digit = 0.0
    total_domain_acc_duragel = 0.0
    total_domain_acc_std = 0.0
    total_domain_pred_ratio_0 = 0.0
    total_domain_pred_ratio_1 = 0.0
    total_domain_pred_ratio_2 = 0.0
    total_domain_entropy = 0.0
    domain_collapse_count = 0
    
    # Group-DRO 权重初始化
    use_group_dro = getattr(args, 'use_group_dro', False)
    if use_group_dro:
        group_weights = torch.tensor([1/3, 1/3, 1/3], device=device)
        group_dro_eta = getattr(args, 'group_dro_eta', 0.01)
        print(f'   Group-DRO: Enabled (η={group_dro_eta})')
    
    # 用于累积组损失
    total_loss_fine = 0.0
    total_loss_indoor = 0.0
    total_loss_outdoor = 0.0
    group_count = 0
    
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
            
            # Group-DRO: 按组计算损失（修复版：使用完整batch作为负样本池）
            if use_group_dro and 'group_label' in batch:
                group_label = batch['group_label'].to(device)  # [B]
                
                # 先计算完整batch的loss（使用完整的负样本池）
                loss_mp = multi_positive_infonce_loss(
                    z_dict,
                    temperature=temperature,
                    use_semi_hard_negatives=use_semi_hard
                )
                
                # 分组统计损失（用于Group-DRO权重更新和监控）
                loss_fine_batch = 0.0
                loss_indoor_batch = 0.0
                loss_outdoor_batch = 0.0
                
                # 计算每个组的平均损失（用于统计和权重更新）
                with torch.no_grad():
                    for group_id in range(3):
                        group_mask = (group_label == group_id)
                        if group_mask.sum() > 0:
                            # 提取该组的特征用于单独计算loss（仅用于监控）
                            z_dict_group = {
                                sensor: z_dict[sensor][group_mask] 
                                for sensor in ['gelsight', 'digit', 'duragel']
                            }
                            
                            # 计算该组的loss（仅用于监控和权重更新）
                            loss_group = multi_positive_infonce_loss(
                                z_dict_group,
                                temperature=temperature,
                                use_semi_hard_negatives=use_semi_hard
                            )
                            
                            if group_id == 0:  # Fine
                                loss_fine_batch = loss_group.item()
                            elif group_id == 1:  # Indoor
                                loss_indoor_batch = loss_group.item()
                            elif group_id == 2:  # Outdoor
                                loss_outdoor_batch = loss_group.item()
                
                # 累积组损失（用于epoch统计）
                total_loss_fine += loss_fine_batch
                total_loss_indoor += loss_indoor_batch
                total_loss_outdoor += loss_outdoor_batch
                group_count += 1
                
                # 应用Group-DRO权重到总loss
                # 策略：根据当前batch的组分布和Group-DRO权重，调整总loss
                group_losses = torch.tensor(
                    [loss_fine_batch, loss_indoor_batch, loss_outdoor_batch],
                    device=device
                )
                
                # 计算当前batch中各组的样本占比
                batch_size = group_label.size(0)
                group_counts = torch.tensor([
                    (group_label == 0).sum().item(),
                    (group_label == 1).sum().item(),
                    (group_label == 2).sum().item()
                ], dtype=torch.float32, device=device)
                group_ratios = group_counts / batch_size  # 当前batch的组分布
                
                # 应用Group-DRO权重：加权因子 = sum(group_weights * group_ratios)
                # 这样权重高的组如果在batch中占比高，总loss会被放大
                weighted_factor = (group_weights * group_ratios).sum()
                loss_mp = loss_mp * weighted_factor
                
                # 更新Group-DRO权重
                with torch.no_grad():
                    group_weights = group_weights * torch.exp(group_dro_eta * group_losses)
                    group_weights = group_weights / group_weights.sum()
            else:
                # 标准InfoNCE (无Group-DRO)
                loss_mp = multi_positive_infonce_loss(
                    z_dict,
                    temperature=temperature,
                    use_semi_hard_negatives=use_semi_hard
                )
                
                # 记录统一的损失（无分组）
                loss_fine_batch = loss_mp.item()
                loss_indoor_batch = loss_mp.item()
                loss_outdoor_batch = loss_mp.item()
            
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
            
            # (3) 方差正则化损失 (防止特征坍缩)
            use_variance_reg = getattr(args, 'use_variance_reg', False)
            lambda_var = getattr(args, 'lambda_var', 0.1)
            target_std = getattr(args, 'target_std', 0.15)
            
            if use_variance_reg:
                # 计算当前标准差用于自适应权重
                current_std = compute_representation_std(z_dict)
                loss_var = adaptive_variance_loss(
                    z_dict,
                    target_std=target_std,
                    current_std=current_std
                )
            else:
                loss_var = torch.tensor(0.0, device=device)
            
            # (4) 总损失
            loss = loss_mp + lambda_im * loss_im + lambda_var * loss_var
        
        # 检查损失有效性
        if not math.isfinite(loss.item()):
            print(f"⚠️  Warning: loss is {loss.item()}, skipping this batch")
            continue
        
        loss_value = loss.item()
        loss_mp_value = loss_mp.item()
        loss_im_value = loss_im.item() if isinstance(loss_im, torch.Tensor) else 0.0
        loss_var_value = loss_var.item() if isinstance(loss_var, torch.Tensor) else 0.0
        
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
            
            # 域探针准确率（详细版）
            if model.discriminator is not None:
                domain_metrics = compute_domain_metrics_detailed(z_dict, model.discriminator)
                domain_acc = domain_metrics['domain_acc']
                
                # 累积详细域判别器指标
                total_domain_acc_gelsight += domain_metrics['domain_acc_gelsight']
                total_domain_acc_digit += domain_metrics['domain_acc_digit']
                total_domain_acc_duragel += domain_metrics['domain_acc_duragel']
                total_domain_acc_std += domain_metrics['domain_acc_std']
                total_domain_pred_ratio_0 += domain_metrics['domain_pred_ratio_0']
                total_domain_pred_ratio_1 += domain_metrics['domain_pred_ratio_1']
                total_domain_pred_ratio_2 += domain_metrics['domain_pred_ratio_2']
                total_domain_entropy += domain_metrics['domain_entropy']
                if domain_metrics['domain_is_collapsed']:
                    domain_collapse_count += 1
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
        metric_logger.update(loss_var=loss_var_value)
        
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)
        
        # ================================================================
        # Wandb 日志（可选）
        # ================================================================
        if wandb_log and data_iter_step % print_freq == 0:
            try:
                import wandb
                
                # 基础指标
                sim_gap = stats['same_contact_sim_mean'] - stats['diff_contact_sim_mean']
                log_dict = {
                    'train/loss': loss_value,
                    'train/loss_mp': loss_mp_value,
                    'train/loss_im': loss_im_value,
                    'train/loss_var': loss_var_value,
                    'train/lr': lr,
                    'train/domain_acc': domain_acc,
                    'train/repr_std': repr_std,
                    'train/same_contact_sim': stats['same_contact_sim_mean'],
                    'train/diff_contact_sim': stats['diff_contact_sim_mean'],
                    'train/sim_gap': sim_gap,  # 关键指标：判别性
                    'epoch': epoch,
                    'iter': data_iter_step
                }
                
                # 添加encoder学习率（如果有多个参数组）
                if len(optimizer.param_groups) > 1:
                    log_dict['train/lr_encoder'] = optimizer.param_groups[1]['lr']
                
                # 添加梯度范数
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                log_dict['train/grad_norm'] = total_norm
                
                # Group-DRO相关指标
                if use_group_dro:
                    log_dict.update({
                        'train/loss_fine': loss_fine_batch,
                        'train/loss_indoor': loss_indoor_batch,
                        'train/loss_outdoor': loss_outdoor_batch,
                        'train/group_weight_fine': group_weights[0].item(),
                        'train/group_weight_indoor': group_weights[1].item(),
                        'train/group_weight_outdoor': group_weights[2].item(),
                        'train/group_loss_gap': max(loss_fine_batch, loss_indoor_batch, loss_outdoor_batch) - 
                                               min(loss_fine_batch, loss_indoor_batch, loss_outdoor_batch)
                    })
                
                wandb.log(log_dict)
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
    
    # 计算详细域判别器指标的平均值
    avg_domain_acc_gelsight = total_domain_acc_gelsight / max(metric_count, 1)
    avg_domain_acc_digit = total_domain_acc_digit / max(metric_count, 1)
    avg_domain_acc_duragel = total_domain_acc_duragel / max(metric_count, 1)
    avg_domain_acc_std = total_domain_acc_std / max(metric_count, 1)
    avg_domain_pred_ratio_0 = total_domain_pred_ratio_0 / max(metric_count, 1)
    avg_domain_pred_ratio_1 = total_domain_pred_ratio_1 / max(metric_count, 1)
    avg_domain_pred_ratio_2 = total_domain_pred_ratio_2 / max(metric_count, 1)
    avg_domain_entropy = total_domain_entropy / max(metric_count, 1)
    domain_collapse_ratio = domain_collapse_count / max(metric_count, 1)
    
    avg_sim_gap = avg_same_sim - avg_diff_sim
    
    print(f"\n📊 Epoch {epoch} Training Summary:")
    print(f"   Averaged stats: {metric_logger}")
    print(f"   Domain probe accuracy: {avg_domain_acc*100:.2f}%")
    print(f"   Representation std: {avg_repr_std:.4f}")
    print(f"   Same contact similarity: {avg_same_sim:.4f}")
    print(f"   Diff contact similarity: {avg_diff_sim:.4f}")
    print(f"   Similarity gap (discriminability): {avg_sim_gap:.4f}")
    
    # 打印详细域判别器指标
    if model.discriminator is not None:
        print(f"   [Domain Detailed] GelSight: {avg_domain_acc_gelsight*100:.2f}% | DIGIT: {avg_domain_acc_digit*100:.2f}% | DuraGel: {avg_domain_acc_duragel*100:.2f}%")
        print(f"   [Domain Detailed] Std: {avg_domain_acc_std:.4f} | Entropy: {avg_domain_entropy:.4f} (max=1.099)")
        print(f"   [Domain Detailed] Pred Ratios: [{avg_domain_pred_ratio_0:.3f}, {avg_domain_pred_ratio_1:.3f}, {avg_domain_pred_ratio_2:.3f}]")
        if domain_collapse_ratio > 0.1:
            print(f"   🚨 [WARNING] Domain collapse detected in {domain_collapse_ratio*100:.1f}% of batches!")
    
    # Group-DRO统计
    if use_group_dro and group_count > 0:
        avg_loss_fine = total_loss_fine / group_count
        avg_loss_indoor = total_loss_indoor / group_count
        avg_loss_outdoor = total_loss_outdoor / group_count
        group_loss_gap = max(avg_loss_fine, avg_loss_indoor, avg_loss_outdoor) - \
                         min(avg_loss_fine, avg_loss_indoor, avg_loss_outdoor)
        
        print(f"   [Group-DRO] Fine: {avg_loss_fine:.4f} | Indoor: {avg_loss_indoor:.4f} | Outdoor: {avg_loss_outdoor:.4f}")
        print(f"   [Group-DRO] Loss Gap: {group_loss_gap:.4f}")
        print(f"   [Group-DRO] Weights - Fine: {group_weights[0]:.3f} | Indoor: {group_weights[1]:.3f} | Outdoor: {group_weights[2]:.3f}")
    
    # 返回统计信息
    stats = {
        'loss': metric_logger.meters['loss'].global_avg,
        'loss_mp': metric_logger.meters['loss_mp'].global_avg,
        'loss_im': metric_logger.meters['loss_im'].global_avg,
        'lr': metric_logger.meters['lr'].value,
        'domain_acc': avg_domain_acc,
        'repr_std': avg_repr_std,
        'same_contact_sim': avg_same_sim,
        'diff_contact_sim': avg_diff_sim,
        # 详细域判别器指标
        'domain_acc_gelsight': avg_domain_acc_gelsight,
        'domain_acc_digit': avg_domain_acc_digit,
        'domain_acc_duragel': avg_domain_acc_duragel,
        'domain_acc_std': avg_domain_acc_std,
        'domain_pred_ratio_0': avg_domain_pred_ratio_0,
        'domain_pred_ratio_1': avg_domain_pred_ratio_1,
        'domain_pred_ratio_2': avg_domain_pred_ratio_2,
        'domain_entropy': avg_domain_entropy,
        'domain_collapse_ratio': domain_collapse_ratio
    }
    
    # 添加Group-DRO统计到返回字典
    if use_group_dro and group_count > 0:
        stats.update({
            'loss_fine': avg_loss_fine,
            'loss_indoor': avg_loss_indoor,
            'loss_outdoor': avg_loss_outdoor,
            'group_loss_gap': group_loss_gap,
            'group_weight_fine': group_weights[0].item(),
            'group_weight_indoor': group_weights[1].item(),
            'group_weight_outdoor': group_weights[2].item()
        })
    
    return stats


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
    
    # 详细域判别器指标累积
    total_domain_acc_gelsight = 0.0
    total_domain_acc_digit = 0.0
    total_domain_acc_duragel = 0.0
    total_domain_acc_std = 0.0
    total_domain_pred_ratio_0 = 0.0
    total_domain_pred_ratio_1 = 0.0
    total_domain_pred_ratio_2 = 0.0
    total_domain_entropy = 0.0
    domain_collapse_count = 0
    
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
        
        # 域探针准确率（详细版）
        if model.discriminator is not None:
            domain_metrics = compute_domain_metrics_detailed(z_dict, model.discriminator)
            domain_acc = domain_metrics['domain_acc']
            
            # 累积详细域判别器指标
            total_domain_acc_gelsight += domain_metrics['domain_acc_gelsight']
            total_domain_acc_digit += domain_metrics['domain_acc_digit']
            total_domain_acc_duragel += domain_metrics['domain_acc_duragel']
            total_domain_acc_std += domain_metrics['domain_acc_std']
            total_domain_pred_ratio_0 += domain_metrics['domain_pred_ratio_0']
            total_domain_pred_ratio_1 += domain_metrics['domain_pred_ratio_1']
            total_domain_pred_ratio_2 += domain_metrics['domain_pred_ratio_2']
            total_domain_entropy += domain_metrics['domain_entropy']
            if domain_metrics['domain_is_collapsed']:
                domain_collapse_count += 1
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
    
    # 计算详细域判别器指标的平均值
    avg_domain_acc_gelsight = total_domain_acc_gelsight / max(metric_count, 1)
    avg_domain_acc_digit = total_domain_acc_digit / max(metric_count, 1)
    avg_domain_acc_duragel = total_domain_acc_duragel / max(metric_count, 1)
    avg_domain_acc_std = total_domain_acc_std / max(metric_count, 1)
    avg_domain_pred_ratio_0 = total_domain_pred_ratio_0 / max(metric_count, 1)
    avg_domain_pred_ratio_1 = total_domain_pred_ratio_1 / max(metric_count, 1)
    avg_domain_pred_ratio_2 = total_domain_pred_ratio_2 / max(metric_count, 1)
    avg_domain_entropy = total_domain_entropy / max(metric_count, 1)
    domain_collapse_ratio = domain_collapse_count / max(metric_count, 1)
    
    print(f"\n📊 Validation Summary:")
    print(f"   {metric_logger}")
    print(f"   Domain probe accuracy: {avg_domain_acc*100:.2f}%")
    print(f"   Representation std: {avg_repr_std:.4f}")
    print(f"   Same contact similarity: {avg_same_sim:.4f}")
    print(f"   Diff contact similarity: {avg_diff_sim:.4f}")
    
    # 打印详细域判别器指标
    if model.discriminator is not None:
        print(f"   [Domain Detailed] GelSight: {avg_domain_acc_gelsight*100:.2f}% | DIGIT: {avg_domain_acc_digit*100:.2f}% | DuraGel: {avg_domain_acc_duragel*100:.2f}%")
        print(f"   [Domain Detailed] Std: {avg_domain_acc_std:.4f} | Entropy: {avg_domain_entropy:.4f} (max=1.099)")
        print(f"   [Domain Detailed] Pred Ratios: [{avg_domain_pred_ratio_0:.3f}, {avg_domain_pred_ratio_1:.3f}, {avg_domain_pred_ratio_2:.3f}]")
        if domain_collapse_ratio > 0.1:
            print(f"   🚨 [WARNING] Domain collapse detected in {domain_collapse_ratio*100:.1f}% of batches!")
    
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
                'val/diff_contact_sim': avg_diff_sim,
                # 详细域判别器指标
                'val/domain_acc_gelsight': avg_domain_acc_gelsight,
                'val/domain_acc_digit': avg_domain_acc_digit,
                'val/domain_acc_duragel': avg_domain_acc_duragel,
                'val/domain_acc_std': avg_domain_acc_std,
                'val/domain_pred_ratio_0': avg_domain_pred_ratio_0,
                'val/domain_pred_ratio_1': avg_domain_pred_ratio_1,
                'val/domain_pred_ratio_2': avg_domain_pred_ratio_2,
                'val/domain_entropy': avg_domain_entropy,
                'val/domain_collapse_ratio': domain_collapse_ratio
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
        'diff_contact_sim': avg_diff_sim,
        # 详细域判别器指标
        'domain_acc_gelsight': avg_domain_acc_gelsight,
        'domain_acc_digit': avg_domain_acc_digit,
        'domain_acc_duragel': avg_domain_acc_duragel,
        'domain_acc_std': avg_domain_acc_std,
        'domain_pred_ratio_0': avg_domain_pred_ratio_0,
        'domain_pred_ratio_1': avg_domain_pred_ratio_1,
        'domain_pred_ratio_2': avg_domain_pred_ratio_2,
        'domain_entropy': avg_domain_entropy,
        'domain_collapse_ratio': domain_collapse_ratio
    }

