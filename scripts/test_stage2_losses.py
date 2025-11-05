"""
scripts/test_stage2_losses.py
测试 Stage-2 损失函数

使用 GPU 3 进行测试
"""

import os
# 设置只使用 GPU 3
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

import torch
import torch.nn.functional as F
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from losses.multi_positive_infonce import (
    multi_positive_infonce_loss,
    compute_similarity_statistics
)
from losses.infomax_share import (
    infomax_uniform_kl_loss,
    compute_domain_probe_accuracy,
    compute_representation_std
)
from model.discriminator import DomainDiscriminator


def test_multi_positive_infonce():
    """测试 Multi-Positive InfoNCE Loss"""
    print("=" * 70)
    print("Test 1: Multi-Positive InfoNCE Loss")
    print("=" * 70)
    
    try:
        batch_size = 8
        
        # 创建测试数据（需要梯度才能测试反向传播）
        z_dict = {
            'gelsight': torch.randn(batch_size, 128, requires_grad=True),
            'digit': torch.randn(batch_size, 128, requires_grad=True),
            'duragel': torch.randn(batch_size, 128, requires_grad=True)
        }
        
        # L2 归一化
        for k in z_dict:
            z_dict[k] = F.normalize(z_dict[k], dim=1, p=2)
        
        print(f"✅ Created test data (batch_size={batch_size})")
        
        # 计算损失（不使用半难负样本）
        loss_all_neg = multi_positive_infonce_loss(
            z_dict, 
            temperature=0.07,
            use_semi_hard_negatives=False
        )
        print(f"   Loss (all negatives): {loss_all_neg.item():.4f}")
        assert 0 < loss_all_neg.item() < 10, "Loss should be in reasonable range"
        
        # 重新创建数据用于第二次测试（梯度已被消耗）
        z_dict2 = {
            'gelsight': torch.randn(batch_size, 128, requires_grad=True),
            'digit': torch.randn(batch_size, 128, requires_grad=True),
            'duragel': torch.randn(batch_size, 128, requires_grad=True)
        }
        for k in z_dict2:
            z_dict2[k] = F.normalize(z_dict2[k], dim=1, p=2)
        
        # 计算损失（使用半难负样本）
        loss_semi_hard = multi_positive_infonce_loss(
            z_dict2,
            temperature=0.07,
            use_semi_hard_negatives=True
        )
        print(f"   Loss (semi-hard negatives): {loss_semi_hard.item():.4f}")
        assert 0 < loss_semi_hard.item() < 10, "Loss should be in reasonable range"
        
        # 梯度检查
        loss_all_neg.backward()
        print(f"   ✅ Gradient computation successful")
        
        # 相似度统计
        stats = compute_similarity_statistics(z_dict)
        print(f"\n   Similarity Statistics:")
        print(f"     Same contact: {stats['same_contact_sim_mean']:.4f} ± {stats['same_contact_sim_std']:.4f}")
        print(f"     Diff contact: {stats['diff_contact_sim_mean']:.4f} ± {stats['diff_contact_sim_std']:.4f}")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_infomax_share_loss():
    """测试 InfoMax-Share Loss"""
    print("\n" + "=" * 70)
    print("Test 2: InfoMax-Share Loss")
    print("=" * 70)
    
    try:
        batch_size = 24  # 3 个传感器 * 8 样本
        
        # 创建测试数据
        z = torch.randn(batch_size, 128)
        z = F.normalize(z, dim=1, p=2)
        
        # 创建判别器
        discriminator = DomainDiscriminator(
            input_dim=128,
            hidden_dim=64,
            num_sensors=3
        )
        
        print(f"✅ Created test data (batch_size={batch_size})")
        
        # 计算损失
        loss = infomax_uniform_kl_loss(z, discriminator, num_sensors=3)
        print(f"   Loss: {loss.item():.4f}")
        assert 0 <= loss.item() < 10, "Loss should be non-negative"
        
        # 梯度检查
        loss.backward()
        print(f"   ✅ Gradient computation successful")
        
        # 测试极端情况：判别器输出均匀分布
        print(f"\n   Testing uniform distribution case...")
        with torch.no_grad():
            # 将判别器最后一层权重清零
            discriminator.net[-1].weight.zero_()
            discriminator.net[-1].bias.zero_()
            
            loss_uniform = infomax_uniform_kl_loss(z, discriminator, num_sensors=3)
            print(f"   Loss (uniform output): {loss_uniform.item():.6f}")
            assert loss_uniform.item() < 0.01, "Loss should be near 0 for uniform distribution"
            print(f"   ✅ Uniform distribution test passed")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_combined_loss():
    """测试组合损失"""
    print("\n" + "=" * 70)
    print("Test 3: Combined Loss (L_mp + λ_im * L_im)")
    print("=" * 70)
    
    try:
        batch_size = 8
        
        # 创建测试数据
        z_dict = {
            'gelsight': torch.randn(batch_size, 128),
            'digit': torch.randn(batch_size, 128),
            'duragel': torch.randn(batch_size, 128)
        }
        
        # L2 归一化
        for k in z_dict:
            z_dict[k] = F.normalize(z_dict[k], dim=1, p=2)
        
        # 创建判别器
        discriminator = DomainDiscriminator(input_dim=128, num_sensors=3)
        
        print(f"✅ Created test data and discriminator")
        
        # 计算 Multi-Positive InfoNCE
        loss_mp = multi_positive_infonce_loss(z_dict, temperature=0.07)
        print(f"   L_mp: {loss_mp.item():.4f}")
        
        # 计算 InfoMax-Share
        z_all = torch.cat([z_dict[s] for s in ['gelsight', 'digit', 'duragel']], dim=0)
        loss_im = infomax_uniform_kl_loss(z_all, discriminator, num_sensors=3)
        print(f"   L_im: {loss_im.item():.4f}")
        
        # 组合损失
        lambda_im = 0.1
        loss_total = loss_mp + lambda_im * loss_im
        print(f"   L_total (λ_im={lambda_im}): {loss_total.item():.4f}")
        
        # 梯度检查
        loss_total.backward()
        print(f"   ✅ Gradient computation successful")
        
        # 计算监控指标
        domain_acc = compute_domain_probe_accuracy(z_dict, discriminator)
        repr_std = compute_representation_std(z_dict)
        
        print(f"\n   Monitoring Metrics:")
        print(f"     Domain probe accuracy: {domain_acc*100:.2f}%")
        print(f"     Representation std: {repr_std:.4f}")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_loss_behavior():
    """测试损失函数的行为特性"""
    print("\n" + "=" * 70)
    print("Test 4: Loss Function Behavior")
    print("=" * 70)
    
    try:
        batch_size = 8
        
        # 场景 1: 完全对齐的表征（理想情况）
        print("\n📊 Scenario 1: Perfectly aligned representations")
        z_perfect = torch.randn(batch_size, 128)
        z_perfect = F.normalize(z_perfect, dim=1, p=2)
        
        z_dict_perfect = {
            'gelsight': z_perfect.clone(),
            'digit': z_perfect.clone() + 0.01 * torch.randn_like(z_perfect),
            'duragel': z_perfect.clone() + 0.01 * torch.randn_like(z_perfect)
        }
        
        for k in z_dict_perfect:
            z_dict_perfect[k] = F.normalize(z_dict_perfect[k], dim=1, p=2)
        
        loss_perfect = multi_positive_infonce_loss(z_dict_perfect, temperature=0.07)
        stats_perfect = compute_similarity_statistics(z_dict_perfect)
        
        print(f"   Loss: {loss_perfect.item():.4f} (should be low)")
        print(f"   Same contact sim: {stats_perfect['same_contact_sim_mean']:.4f} (should be high)")
        
        # 场景 2: 完全随机的表征（最差情况）
        print("\n📊 Scenario 2: Random representations")
        z_dict_random = {
            'gelsight': F.normalize(torch.randn(batch_size, 128), dim=1, p=2),
            'digit': F.normalize(torch.randn(batch_size, 128), dim=1, p=2),
            'duragel': F.normalize(torch.randn(batch_size, 128), dim=1, p=2)
        }
        
        loss_random = multi_positive_infonce_loss(z_dict_random, temperature=0.07)
        stats_random = compute_similarity_statistics(z_dict_random)
        
        print(f"   Loss: {loss_random.item():.4f} (should be high)")
        print(f"   Same contact sim: {stats_random['same_contact_sim_mean']:.4f} (should be low)")
        
        # 验证: 对齐的损失应该更低
        assert loss_perfect.item() < loss_random.item(), \
            "Aligned representations should have lower loss"
        print(f"\n   ✅ Loss ordering verified: {loss_perfect.item():.4f} < {loss_random.item():.4f}")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "🚀" * 35)
    print("Stage-2 Loss Function Tests")
    print("🚀" * 35 + "\n")
    
    print(f"Device: GPU 3 (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print()
    
    results = {}
    
    # Test 1: Multi-Positive InfoNCE
    results['multi_positive_infonce'] = test_multi_positive_infonce()
    
    # Test 2: InfoMax-Share
    results['infomax_share'] = test_infomax_share_loss()
    
    # Test 3: Combined Loss
    results['combined_loss'] = test_combined_loss()
    
    # Test 4: Loss Behavior
    results['loss_behavior'] = test_loss_behavior()
    
    # 总结
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:30s}: {status}")
    
    all_passed = all(results.values())
    
    passed_count = sum(1 for r in results.values() if r)
    failed_count = sum(1 for r in results.values() if not r)
    
    print(f"\nResults: {passed_count} passed, {failed_count} failed")
    
    if all_passed:
        print("\n🎉 All tests passed! Day 1-2 完成，可以开始 Day 3-5 (训练引擎)。")
    else:
        print("\n❌ Some tests failed. Please fix the issues before proceeding.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

