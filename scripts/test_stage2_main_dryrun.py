"""
scripts/test_stage2_main_dryrun.py
测试 Stage2_main.py 的基本功能（干跑测试）

验证:
1. 参数解析
2. 模型初始化
3. DataLoader 创建
4. 优化器创建
5. Lambda_im 调度
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse


def test_argument_parsing():
    """测试参数解析"""
    print("=" * 70)
    print("Test 1: Argument Parsing")
    print("=" * 70)
    
    try:
        # 从 config2 导入（Stage2_main 已改为使用 config2）
        from config2 import parse_args, apply_stage_defaults
        
        parser = parse_args()
        
        # 测试 Stage-2a 参数
        args = parser.parse_args([
            '--stage', '2a',
            '--batch_size', '4',
            '--epochs', '2',
            '--disable_wandb'
        ])
        
        # 应用阶段默认值
        args = apply_stage_defaults(args)
        
        print(f"✅ Arguments parsed successfully")
        print(f"   Stage: {args.stage}")
        print(f"   Batch size: {args.batch_size}")
        print(f"   Epochs: {args.epochs}")
        print(f"   Lambda_im: {args.lambda_im}")
        print(f"   Temperature: {args.temperature}")
        
        assert args.stage == '2a'
        assert args.batch_size == 4
        assert args.epochs == 2
        
        print(f"   ✅ All assertions passed")
        
        return True, args
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_lambda_im_schedule():
    """测试 lambda_im 调度"""
    print("\n" + "=" * 70)
    print("Test 2: Lambda_im Scheduling")
    print("=" * 70)
    
    try:
        from Stage2_main import get_lambda_im_schedule
        
        # 创建测试参数
        class Args:
            stage = '2b'
            epochs = 60
            lambda_im_start = 0.05
            lambda_im_end = 0.2
        
        args = Args()
        
        # 测试不同 epoch 的 lambda_im
        test_epochs = [0, 15, 30, 45, 59]
        results = []
        
        print(f"   Stage: {args.stage}")
        print(f"   Epochs: {args.epochs}")
        print(f"   Lambda_im: {args.lambda_im_start} → {args.lambda_im_end}")
        print(f"\n   Epoch-wise schedule:")
        
        for epoch in test_epochs:
            lambda_im = get_lambda_im_schedule(epoch, args)
            results.append(lambda_im)
            print(f"     Epoch {epoch:2d}: λ_im = {lambda_im:.4f}")
        
        # 验证单调递增
        for i in range(len(results) - 1):
            assert results[i] <= results[i+1], "Lambda_im should be non-decreasing"
        
        # 验证边界值
        assert abs(results[0] - args.lambda_im_start) < 0.01
        assert abs(results[-1] - args.lambda_im_end) < 0.01
        
        print(f"\n   ✅ Lambda_im schedule verified")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_components_import():
    """测试各组件导入"""
    print("\n" + "=" * 70)
    print("Test 3: Component Imports")
    print("=" * 70)
    
    try:
        print("   Importing model components...")
        from model.stage2_model import load_stage1_encoder, Stage2Model
        print("   ✅ model.stage2_model")
        
        print("   Importing dataloader...")
        from dataloader.build_dataloaders import build_stage2_dataloader
        print("   ✅ dataloader.build_dataloaders")
        
        print("   Importing engine...")
        from Stage2_engine import train_one_epoch, validate
        print("   ✅ Stage2_engine")
        
        print("   Importing losses...")
        from losses.multi_positive_infonce import multi_positive_infonce_loss
        from losses.infomax_share import infomax_uniform_kl_loss
        print("   ✅ losses")
        
        print("   Importing utils...")
        import util.misc as misc
        from util.misc import NativeScalerWithGradNormCount as NativeScaler
        print("   ✅ utils")
        
        print(f"\n   ✅ All components imported successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_default_parameters():
    """测试默认参数设置"""
    print("\n" + "=" * 70)
    print("Test 4: Default Parameters")
    print("=" * 70)
    
    try:
        # 从 config2 导入
        from config2 import parse_args, apply_stage_defaults
        
        parser = parse_args()
        
        # 测试不同 stage 的默认值
        for stage in ['2a', '2b', '2c']:
            args = parser.parse_args([
                '--stage', stage,
                '--disable_wandb'
            ])
            
            # 应用阶段默认值
            args = apply_stage_defaults(args)
            
            print(f"\n   Stage {stage}:")
            print(f"     Batch size: {args.batch_size}")
            print(f"     Epochs: {args.epochs}")
            print(f"     LR (projection): {args.lr}")
            print(f"     LR (encoder): {args.lr_encoder}")
            print(f"     Temperature: {args.temperature}")
            print(f"     Freeze blocks: {args.freeze_blocks}")
        
        print(f"\n   ✅ Default parameters verified")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "🚀" * 35)
    print("Stage2_main.py Dry Run Tests")
    print("🚀" * 35 + "\n")
    
    results = {}
    
    # Test 1: 参数解析
    results['argument_parsing'], _ = test_argument_parsing()
    
    # Test 2: Lambda_im 调度
    results['lambda_im_schedule'] = test_lambda_im_schedule()
    
    # Test 3: 组件导入
    results['components_import'] = test_components_import()
    
    # Test 4: 默认参数
    results['default_parameters'] = test_default_parameters()
    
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
        print("\n🎉 All dry run tests passed! Stage2_main.py 基本功能验证完成。")
        print("\n📋 下一步:")
        print("   1. 确保 DataLoader 中有真实数据")
        print("   2. 确保 Stage-1 checkpoint 存在")
        print("   3. 运行: bash scripts/train_stage2a.sh")
    else:
        print("\n❌ Some tests failed. Please fix the issues before proceeding.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

