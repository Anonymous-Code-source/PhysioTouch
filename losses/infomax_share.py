"""
losses/infomax_share.py
InfoMax-Share Loss - 显式去域损失

理论基础:
    最小化 I(Z; S) = E[log(p(s|z) / p(s))]
    
    实现方式: Uniform KL Divergence
    KL(p(s|z) || Uniform) → 0
"""

import torch
import torch.nn.functional as F


def infomax_uniform_kl_loss(z, discriminator, num_sensors=3, eps=1e-8):
    """
    InfoMax-Share Loss (Uniform KL Divergence)
    
    目标: 使判别器无法从表征预测传感器类型
    方法: 最小化 KL(p(s|z) || Uniform([1/3, 1/3, 1/3]))
    
    Args:
        z: Tensor [batch_size, 128]
            L2-normalized 表征
        discriminator: DomainDiscriminator
            域判别器模型
        num_sensors: int
            传感器数量（默认 3）
        eps: float
            数值稳定性常数
    
    Returns:
        loss: Tensor (scalar)
            KL 散度损失
    
    示例:
        >>> from model.discriminator import DomainDiscriminator
        >>> discriminator = DomainDiscriminator(input_dim=128, num_sensors=3)
        >>> z = torch.randn(24, 128)
        >>> z = F.normalize(z, dim=1, p=2)
        >>> loss = infomax_uniform_kl_loss(z, discriminator, num_sensors=3)
        >>> print(loss)  # 预期: 0.1-0.5
    """
    batch_size = z.shape[0]
    device = z.device
    
    # 判别器预测传感器分布 [batch_size, num_sensors]
    log_probs = discriminator(z)  # log_softmax 输出
    
    # 目标：均匀分布 [batch_size, num_sensors]
    uniform_target = torch.ones(batch_size, num_sensors, device=device) / num_sensors
    
    # KL 散度: KL(p(s|z) || Uniform)
    # F.kl_div 期望输入为 log_probs, 目标为 probs
    loss = F.kl_div(
        log_probs,           # [batch_size, num_sensors] (log probabilities)
        uniform_target,      # [batch_size, num_sensors] (target distribution)
        reduction='batchmean'
    )
    
    return loss


def compute_domain_probe_accuracy(z_dict, discriminator):
    """
    计算域探针准确率（用于监控）
    
    Args:
        z_dict: Dict[str, Tensor]
            {'gelsight': [B, 128], 'digit': [B, 128], 'duragel': [B, 128]}
        discriminator: DomainDiscriminator
            域判别器
    
    Returns:
        accuracy: float
            域探针准确率（目标: 接近 33.3%）
    """
    sensors = ['gelsight', 'digit', 'duragel']
    sensor_to_idx = {s: i for i, s in enumerate(sensors)}
    
    all_z = []
    all_labels = []
    
    for sensor, z in z_dict.items():
        all_z.append(z)
        labels = torch.full((z.shape[0],), sensor_to_idx[sensor], 
                          dtype=torch.long, device=z.device)
        all_labels.append(labels)
    
    all_z = torch.cat(all_z, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    with torch.no_grad():
        pred, _ = discriminator.predict(all_z)
        accuracy = (pred == all_labels).float().mean().item()
    
    return accuracy


def compute_representation_std(z_dict):
    """
    计算表征标准差（防止塌缩）
    
    Args:
        z_dict: Dict[str, Tensor]
            {'gelsight': [B, 128], 'digit': [B, 128], 'duragel': [B, 128]}
    
    Returns:
        std: float
            表征的平均标准差（健康范围: > 0.1）
    """
    all_z = torch.cat([z for z in z_dict.values()], dim=0)
    std = all_z.std(dim=0).mean().item()
    return std


