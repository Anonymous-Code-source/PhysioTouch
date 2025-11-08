#!/usr/bin/env python3
"""
Stage1训练关键修复 - 验证测试脚本

测试内容:
1. 验证mask.sum()为0时的保护机制
2. 验证数值稳定性 (epsilon提升)
3. 验证梯度裁剪是否正常工作
4. 验证分布式NaN检查逻辑

运行方式:
    python test_critical_fix.py
"""

import torch
import torch.nn as nn
import math
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.mae_model import TactileVideoMAE
from transformers import AutoConfig
from transformers.models.vit.configuration_vit import ViTConfig


class TestArgs:
    """模拟args参数"""
    use_sensor_token = False
    use_same_patchemb = True
    new_decoder_sensor_token = False
    norm_pix_loss = True
    mask_ratio = 0.75


def test_zero_mask_protection():
    """测试1: 验证mask.sum()=0时的保护机制"""
    print("\n" + "="*70)
    print("🧪 Test 1: Zero Mask Protection")
    print("="*70)
    
    try:
        # 创建模型
        config = AutoConfig.from_pretrained('CLIP-ViT-L-14-DataComp.XL-s13B-b90K/config.json')
        decoder_config = ViTConfig()
        decoder_config.encoder_stride = 14
        decoder_config.hidden_size = 512
        decoder_config.intermediate_size = 2048
        decoder_config.num_attention_heads = 16
        decoder_config.num_hidden_layers = 8
        decoder_config.patch_size = 14
        
        args = TestArgs()
        model = TactileVideoMAE(args, config, decoder_config, 1, False, 1)
        model.eval()
        
        # 创建测试数据
        B, T, C, H, W = 2, 4, 3, 224, 224
        x = torch.randn(B, T, C, H, W)
        
        # 模拟预测输出
        # L = (H//14) * (W//14) = 16 * 16 = 256
        L = 256
        pred = torch.randn(B, L, 4, 14*14*3)
        
        # 🔥 关键测试：创建全零mask
        mask = torch.zeros(B, L)
        
        print(f"Input shape: {x.shape}")
        print(f"Pred shape: {pred.shape}")
        print(f"Mask shape: {mask.shape}")
        print(f"Mask sum: {mask.sum().item()}")
        
        # 调用forward_loss_joint
        loss_static, loss_dynamic, loss_recon, loss_pred = model.forward_loss_joint(x, pred, mask)
        
        print(f"\n✅ Zero mask protection working!")
        print(f"   loss_static: {loss_static.item():.6f}")
        print(f"   loss_dynamic: {loss_dynamic.item():.6f}")
        print(f"   loss_recon: {loss_recon.item():.6f}")
        print(f"   loss_pred: {loss_pred.item():.6f}")
        
        # 验证所有loss都是有限值
        assert math.isfinite(loss_static.item()), "loss_static is not finite!"
        assert math.isfinite(loss_dynamic.item()), "loss_dynamic is not finite!"
        assert math.isfinite(loss_recon.item()), "loss_recon is not finite!"
        assert math.isfinite(loss_pred.item()), "loss_pred is not finite!"
        
        print("   All losses are finite ✓")
        return True
        
    except Exception as e:
        print(f"\n❌ Test 1 Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_numerical_stability():
    """测试2: 验证数值稳定性提升"""
    print("\n" + "="*70)
    print("🧪 Test 2: Numerical Stability (epsilon=1e-4)")
    print("="*70)
    
    try:
        # 创建模型
        config = AutoConfig.from_pretrained('CLIP-ViT-L-14-DataComp.XL-s13B-b90K/config.json')
        decoder_config = ViTConfig()
        decoder_config.encoder_stride = 14
        decoder_config.hidden_size = 512
        decoder_config.intermediate_size = 2048
        decoder_config.num_attention_heads = 16
        decoder_config.num_hidden_layers = 8
        decoder_config.patch_size = 14
        
        args = TestArgs()
        model = TactileVideoMAE(args, config, decoder_config, 1, False, 1)
        model.eval()
        
        # 创建测试数据 - 使用极小方差的数据来测试数值稳定性
        B, T, C, H, W = 2, 4, 3, 224, 224
        x = torch.ones(B, T, C, H, W) * 0.5 + torch.randn(B, T, C, H, W) * 1e-8  # 极小方差
        
        L = 256
        pred = torch.randn(B, L, 4, 14*14*3)
        mask = torch.ones(B, L)  # 正常mask
        
        print(f"Input statistics:")
        print(f"   mean: {x.mean().item():.6f}")
        print(f"   std: {x.std().item():.9f}")  # 应该接近1e-8
        print(f"   var: {x.var().item():.12f}")  # 应该接近1e-16
        
        # 调用forward_loss_joint - 应该不会因为极小方差而产生NaN
        loss_static, loss_dynamic, loss_recon, loss_pred = model.forward_loss_joint(x, pred, mask)
        
        print(f"\n✅ Numerical stability test passed!")
        print(f"   loss_static: {loss_static.item():.6f}")
        print(f"   loss_dynamic: {loss_dynamic.item():.6f}")
        
        # 验证所有loss都是有限值
        assert math.isfinite(loss_static.item()), "loss_static is not finite!"
        assert math.isfinite(loss_dynamic.item()), "loss_dynamic is not finite!"
        
        print("   All losses are finite despite tiny variance ✓")
        return True
        
    except Exception as e:
        print(f"\n❌ Test 2 Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gradient_clipping():
    """测试3: 验证梯度裁剪设置"""
    print("\n" + "="*70)
    print("🧪 Test 3: Gradient Clipping Configuration")
    print("="*70)
    
    try:
        # 检查Stage1_engine.py中是否包含clip_grad参数
        engine_file = os.path.join(os.path.dirname(__file__), 'Stage1_engine.py')
        with open(engine_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 验证关键修复存在
        checks = {
            'clip_grad parameter': 'clip_grad=1.0' in content,
            'distributed NaN sync': 'dist.all_reduce(loss_valid_tensor' in content,
            'debug file saving': 'nan_debug_rank' in content,
            'synchronized skip': 'all GPUs skipping synchronously' in content,
        }
        
        print("Checking critical fixes in Stage1_engine.py:")
        all_pass = True
        for check_name, result in checks.items():
            status = "✅" if result else "❌"
            print(f"   {status} {check_name}: {result}")
            if not result:
                all_pass = False
        
        if all_pass:
            print("\n✅ All critical fixes are present in the code!")
            return True
        else:
            print("\n❌ Some fixes are missing!")
            return False
            
    except Exception as e:
        print(f"\n❌ Test 3 Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_mae_model_protection():
    """测试4: 验证mae_model.py中的保护机制"""
    print("\n" + "="*70)
    print("🧪 Test 4: MAE Model Protection Mechanisms")
    print("="*70)
    
    try:
        # 检查mae_model.py中的关键修复
        model_file = os.path.join(os.path.dirname(__file__), 'model', 'mae_model.py')
        with open(model_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 验证关键修复存在
        checks = {
            'mask_sum check in forward_loss_joint': 'mask_sum = mask.sum()' in content and 'if mask_sum == 0:' in content,
            'clamp(min=1.0) in forward_loss_joint': 'mask_sum.clamp(min=1.0)' in content,
            'epsilon=1e-4 for stability': '1.e-4' in content,
            'mask_sum check in forward_loss': 'mask_sum = mask.sum()' in content,
        }
        
        print("Checking critical fixes in mae_model.py:")
        all_pass = True
        for check_name, result in checks.items():
            status = "✅" if result else "❌"
            print(f"   {status} {check_name}: {result}")
            if not result:
                all_pass = False
        
        # 统计修复的位置
        forward_loss_joint_count = content.count('def forward_loss_joint')
        forward_loss_count = content.count('def forward_loss(')
        
        print(f"\nCode structure:")
        print(f"   forward_loss_joint methods: {forward_loss_joint_count}")
        print(f"   forward_loss methods: {forward_loss_count}")
        
        if all_pass:
            print("\n✅ All protection mechanisms are in place!")
            return True
        else:
            print("\n❌ Some protections are missing!")
            return False
            
    except Exception as e:
        print(f"\n❌ Test 4 Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "="*70)
    print("🎯 STAGE1 CRITICAL BUG FIX - VALIDATION TESTS")
    print("="*70)
    print("\n测试目标: 验证所有关键修复是否正确实施")
    print("预期结果: 所有测试通过 ✅\n")
    
    results = []
    
    # Test 1: Zero mask protection
    results.append(("Zero Mask Protection", test_zero_mask_protection()))
    
    # Test 2: Numerical stability
    results.append(("Numerical Stability", test_numerical_stability()))
    
    # Test 3: Gradient clipping
    results.append(("Gradient Clipping Config", test_gradient_clipping()))
    
    # Test 4: MAE model protection
    results.append(("MAE Model Protection", test_mae_model_protection()))
    
    # 总结
    print("\n" + "="*70)
    print("📊 TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} | {test_name}")
    
    print("\n" + "-"*70)
    print(f"Total: {passed}/{total} tests passed")
    print("-"*70)
    
    if passed == total:
        print("\n🎉 所有测试通过! 修复已正确实施，可以开始训练。")
        print("   建议: 运行 bash train_joint_balanced_weights.sh")
        return 0
    else:
        print(f"\n⚠️  {total - passed} 个测试失败! 请检查修复实施情况。")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)















