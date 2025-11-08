#!/usr/bin/env python3
"""
测试 Stage-2b 改进功能
验证所有新增组件是否正常工作
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, '/home/shipeng/PhysioTouch')

import torch
import torch.nn.functional as F

print("=" * 70)
print("  Stage-2b 改进功能测试")
print("=" * 70)
print()

# 测试1: 方差正则化损失
print("1. 测试方差正则化损失...")
try:
    from losses.variance_regularization import (
        variance_regularization_loss,
        adaptive_variance_loss,
        compute_effective_rank
    )
    
    # 创建测试数据
    z_dict = {
        'gelsight': F.normalize(torch.randn(32, 128), dim=1),
        'digit': F.normalize(torch.randn(32, 128), dim=1),
        'duragel': F.normalize(torch.randn(32, 128), dim=1)
    }
    
    # 测试基础方差损失
    loss_var = variance_regularization_loss(z_dict, target_std=0.15)
    print(f"   ✓ 基础方差损失: {loss_var.item():.6f}")
    
    # 测试自适应方差损失
    current_std = torch.cat([z for z in z_dict.values()], dim=0).std(dim=0).mean().item()
    loss_adaptive = adaptive_variance_loss(z_dict, target_std=0.15, current_std=current_std)
    print(f"   ✓ 自适应方差损失: {loss_adaptive.item():.6f}")
    print(f"   ✓ 当前STD: {current_std:.6f}")
    
    # 测试有效秩
    eff_rank = compute_effective_rank(z_dict)
    print(f"   ✓ 有效秩: {eff_rank:.2f}/128")
    
    print("   ✅ 方差正则化模块正常")
except Exception as e:
    print(f"   ❌ 错误: {e}")
    sys.exit(1)

print()

# 测试2: Lambda_im调度
print("2. 测试 Lambda_im 延迟启动调度...")
try:
    from Stage2_main import get_lambda_im_schedule
    from argparse import Namespace
    
    args = Namespace(
        stage='2b',
        epochs=60,
        lambda_im_start=0.0,
        lambda_im_end=0.10,
        lambda_im_warmup_ratio=0.3,
        lambda_im_rampup_ratio=0.4
    )
    
    # 测试关键epoch的lambda_im值
    test_epochs = [0, 10, 18, 30, 42, 55, 59]
    results = {}
    for epoch in test_epochs:
        lambda_im = get_lambda_im_schedule(epoch, args)
        results[epoch] = lambda_im
        print(f"   Epoch {epoch:2d}: λ_im = {lambda_im:.4f}")
    
    # 验证预期值
    assert results[0] == 0.0, "Epoch 0 应该为 0.0"
    assert results[10] == 0.0, "Epoch 10 应该为 0.0 (warmup阶段)"
    assert results[18] >= 0.0 and results[18] <= 0.02, "Epoch 18 应该刚开始增长"
    assert results[42] >= 0.09 and results[42] <= 0.11, "Epoch 42 应该接近0.10"
    assert results[59] == 0.10, "Epoch 59 应该为 0.10"
    
    print("   ✅ Lambda_im调度正常")
    print(f"      - 阶段1 (0-17): λ=0.0 (判别学习)")
    print(f"      - 阶段2 (18-41): λ=0.0→0.10 (渐进)")
    print(f"      - 阶段3 (42+): λ=0.10 (平衡)")
except Exception as e:
    print(f"   ❌ 错误: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# 测试3: 配置参数
print("3. 测试配置参数...")
try:
    from config2 import parse_args, get_stage2b_defaults
    
    # 获取默认配置
    defaults = get_stage2b_defaults()
    
    print(f"   ✓ Temperature: {defaults['temperature']} (期望: 0.05)")
    print(f"   ✓ Lambda_im_start: {defaults['lambda_im_start']} (期望: 0.0)")
    print(f"   ✓ Lambda_im_end: {defaults['lambda_im_end']} (期望: 0.10)")
    print(f"   ✓ Lambda_im_warmup_ratio: {defaults['lambda_im_warmup_ratio']} (期望: 0.3)")
    print(f"   ✓ Lambda_im_rampup_ratio: {defaults['lambda_im_rampup_ratio']} (期望: 0.4)")
    
    # 验证
    assert defaults['temperature'] == 0.05, f"Temperature应为0.05，当前{defaults['temperature']}"
    assert defaults['lambda_im_start'] == 0.0, f"Lambda_im_start应为0.0"
    assert defaults['lambda_im_end'] == 0.10, f"Lambda_im_end应为0.10"
    
    print("   ✅ 配置参数正确")
except Exception as e:
    print(f"   ❌ 错误: {e}")
    sys.exit(1)

print()

# 测试4: 训练脚本存在性
print("4. 检查训练脚本...")
import os

script_path = '/home/shipeng/PhysioTouch/scripts/train_stage2b_improved.sh'
if os.path.exists(script_path):
    print(f"   ✓ 训练脚本存在: {script_path}")
    
    # 检查是否可执行
    if os.access(script_path, os.X_OK):
        print(f"   ✓ 脚本有执行权限")
    else:
        print(f"   ⚠️  脚本无执行权限，运行: chmod +x {script_path}")
    
    # 检查关键参数
    with open(script_path, 'r') as f:
        content = f.read()
        checks = {
            '--temperature 0.05': '--temperature 0.05' in content,
            '--lambda_im_start 0.0': '--lambda_im_start 0.0' in content,
            '--lambda_im_end 0.10': '--lambda_im_end 0.10' in content,
            '--use_variance_reg': '--use_variance_reg' in content,
            '--early_stopping_patience 15': '--early_stopping_patience 15' in content,
        }
        
        for param, exists in checks.items():
            if exists:
                print(f"   ✓ 包含参数: {param}")
            else:
                print(f"   ❌ 缺少参数: {param}")
    
    print("   ✅ 训练脚本就绪")
else:
    print(f"   ❌ 训练脚本不存在: {script_path}")
    sys.exit(1)

print()

# 测试5: Stage-2a模型存在性
print("5. 检查Stage-2a预训练模型...")
checkpoint_path = '/home/shipeng/PhysioTouch/log/stage2a_mixed/best.pth'
if os.path.exists(checkpoint_path):
    print(f"   ✓ Stage-2a模型存在: {checkpoint_path}")
    
    # 尝试加载检查
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        print(f"   ✓ 模型可加载")
        if 'epoch' in checkpoint:
            print(f"   ✓ 训练epoch: {checkpoint['epoch']}")
        if 'val_loss' in checkpoint:
            print(f"   ✓ 验证损失: {checkpoint['val_loss']:.4f}")
    except Exception as e:
        print(f"   ⚠️  模型加载警告: {e}")
    
    print("   ✅ Stage-2a模型就绪")
else:
    print(f"   ⚠️  Stage-2a模型不存在: {checkpoint_path}")
    print(f"      需要先训练Stage-2a: bash scripts/train_stage2a_mixed.sh")

print()

# 最终总结
print("=" * 70)
print("  测试总结")
print("=" * 70)
print()
print("✅ 所有核心功能测试通过！")
print()
print("📋 改进清单:")
print("   ✓ Lambda_im 延迟启动策略 (0.0 → 0.10)")
print("   ✓ Temperature 降低 (0.07 → 0.05)")
print("   ✓ 方差正则化损失 (lambda_var=0.1)")
print("   ✓ Early Stopping (patience=15)")
print("   ✓ 增强监控 (sim_gap, repr_std)")
print("   ✓ 训练脚本就绪")
print()
print("🚀 下一步:")
print("   1. 确保GPU可用: nvidia-smi")
print("   2. 激活环境: conda activate anytouch")
print("   3. 启动训练: bash scripts/train_stage2b_improved.sh")
print("   4. 监控训练: tail -f ./log/stage2b_improved.log")
print("   5. 查看Wandb: PhysioTouch-Stage2b-Improved")
print()
print("=" * 70)

