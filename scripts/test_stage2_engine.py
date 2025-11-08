"""
scripts/test_stage2_engine.py
测试 Stage-2 训练引擎

验证 train_one_epoch() 和 validate() 是否正常工作
"""

import os
# 设置只使用 GPU 3
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

import torch
import torch.nn as nn
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from model.stage2_model import Stage2Model
from model.projection_head import ProjectionHead
from model.discriminator import DomainDiscriminator
from Stage2_engine import train_one_epoch, validate
from util.misc import NativeScalerWithGradNormCount as NativeScaler


class MockStage1Model(nn.Module):
    """Mock Stage-1 Model for testing (不需要实际加载权重)"""
    def __init__(self):
        super().__init__()
        # 简化的 encoder
        self.touch_model = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3)),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            nn.Flatten()
        )
        self.touch_projection = nn.Linear(64, 768)
        
    def forward_encoder(self, x, sensor_type=None, data_type=1, use_mask=False):
        """
        Args:
            x: [B, 4, 3, 224, 224]
        Returns:
            h: [B, 768]
            mask: None
            ids_restore: None
        """
        # 将 [B, 4, 3, 224, 224] 转换为 [B, 3, 4, 224, 224] (Conv3d 期望的格式)
        x = x.permute(0, 2, 1, 3, 4)
        h = self.touch_model(x)  # [B, 64]
        h = self.touch_projection(h)  # [B, 768]
        return h, None, None


class MinimalArgs:
    """最小化参数配置"""
    accum_iter = 1
    lambda_im = 0.1
    temperature = 0.07
    use_semi_hard_negatives = True
    lr = 1e-4
    min_lr = 1e-6
    warmup_epochs = 2
    epochs = 10


def create_mock_dataloader(batch_size=4, num_batches=5, device='cpu'):
    """创建 mock 数据加载器"""
    
    class MockDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples):
            self.num_samples = num_samples
            
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            # 返回配对数据
            return {
                'gelsight': torch.randn(4, 3, 224, 224),
                'digit': torch.randn(4, 3, 224, 224),
                'duragel': torch.randn(4, 3, 224, 224)
            }
    
    dataset = MockDataset(batch_size * num_batches)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    return dataloader


def test_train_one_epoch():
    """测试 train_one_epoch 函数"""
    print("=" * 70)
    print("Test 1: train_one_epoch()")
    print("=" * 70)
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Using device: {device}")
        
        # 创建 mock 模型
        print("\n   Creating mock Stage2Model...")
        mock_stage1 = MockStage1Model().to(device)
        model = Stage2Model(
            stage1_model=mock_stage1,
            freeze_blocks=0,  # 不冻结（测试时全部可训练）
            projection_dim=128,
            use_discriminator=True
        ).to(device)
        
        # 创建优化器
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # 创建损失缩放器
        loss_scaler = NativeScaler()
        
        # 创建 mock 数据加载器
        train_loader = create_mock_dataloader(batch_size=2, num_batches=3, device=device)
        
        # 创建参数配置
        args = MinimalArgs()
        
        print(f"\n   Running train_one_epoch (epoch 0)...")
        # 训练一个 epoch
        stats = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=0,
            loss_scaler=loss_scaler,
            args=args,
            wandb_log=False  # 测试时不使用 wandb
        )
        
        print(f"\n   ✅ Training completed successfully!")
        print(f"   Statistics:")
        print(f"     - Loss: {stats['loss']:.4f}")
        print(f"     - Loss MP: {stats['loss_mp']:.4f}")
        print(f"     - Loss IM: {stats['loss_im']:.4f}")
        print(f"     - Domain Acc: {stats['domain_acc']*100:.2f}%")
        print(f"     - Repr Std: {stats['repr_std']:.4f}")
        print(f"     - Same Contact Sim: {stats['same_contact_sim']:.4f}")
        
        # 验证统计信息
        assert 'loss' in stats, "Missing 'loss' in stats"
        assert 'loss_mp' in stats, "Missing 'loss_mp' in stats"
        assert 'loss_im' in stats, "Missing 'loss_im' in stats"
        assert 'domain_acc' in stats, "Missing 'domain_acc' in stats"
        assert stats['loss'] > 0, "Loss should be positive"
        
        print(f"   ✅ All statistics verified")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_validate():
    """测试 validate 函数"""
    print("\n" + "=" * 70)
    print("Test 2: validate()")
    print("=" * 70)
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Using device: {device}")
        
        # 创建 mock 模型
        print("\n   Creating mock Stage2Model...")
        mock_stage1 = MockStage1Model().to(device)
        model = Stage2Model(
            stage1_model=mock_stage1,
            freeze_blocks=0,
            projection_dim=128,
            use_discriminator=True
        ).to(device)
        
        # 创建 mock 数据加载器
        val_loader = create_mock_dataloader(batch_size=2, num_batches=2, device=device)
        
        # 创建参数配置
        args = MinimalArgs()
        
        print(f"\n   Running validate()...")
        # 验证
        stats = validate(
            model=model,
            data_loader=val_loader,
            device=device,
            args=args,
            wandb_log=False
        )
        
        print(f"\n   ✅ Validation completed successfully!")
        print(f"   Statistics:")
        print(f"     - Loss: {stats['loss']:.4f}")
        print(f"     - Loss MP: {stats['loss_mp']:.4f}")
        print(f"     - Loss IM: {stats['loss_im']:.4f}")
        print(f"     - Domain Acc: {stats['domain_acc']*100:.2f}%")
        print(f"     - Repr Std: {stats['repr_std']:.4f}")
        
        # 验证统计信息
        assert 'loss' in stats, "Missing 'loss' in stats"
        assert stats['loss'] > 0, "Loss should be positive"
        
        print(f"   ✅ All statistics verified")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multiple_epochs():
    """测试多个 epoch 的训练"""
    print("\n" + "=" * 70)
    print("Test 3: Multiple Epochs Training")
    print("=" * 70)
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Using device: {device}")
        
        # 创建 mock 模型
        print("\n   Creating mock Stage2Model...")
        mock_stage1 = MockStage1Model().to(device)
        model = Stage2Model(
            stage1_model=mock_stage1,
            freeze_blocks=0,
            projection_dim=128,
            use_discriminator=True
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss_scaler = NativeScaler()
        
        train_loader = create_mock_dataloader(batch_size=2, num_batches=2, device=device)
        val_loader = create_mock_dataloader(batch_size=2, num_batches=2, device=device)
        
        args = MinimalArgs()
        
        print(f"\n   Training for 3 epochs...")
        losses = []
        
        for epoch in range(3):
            print(f"\n   --- Epoch {epoch} ---")
            
            # 训练
            train_stats = train_one_epoch(
                model=model,
                data_loader=train_loader,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                loss_scaler=loss_scaler,
                args=args,
                wandb_log=False
            )
            
            # 验证
            val_stats = validate(
                model=model,
                data_loader=val_loader,
                device=device,
                args=args,
                wandb_log=False
            )
            
            losses.append(train_stats['loss'])
            
            print(f"   Epoch {epoch}: Train Loss={train_stats['loss']:.4f}, Val Loss={val_stats['loss']:.4f}")
        
        print(f"\n   ✅ Multi-epoch training completed!")
        print(f"   Loss trajectory: {[f'{l:.4f}' for l in losses]}")
        
        # 验证损失变化（通常应该下降，但由于是 mock 数据，可能不会）
        print(f"   ✅ Training loop stable")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "🚀" * 35)
    print("Stage-2 Training Engine Tests")
    print("🚀" * 35 + "\n")
    
    print(f"Device: GPU 3 (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print()
    
    results = {}
    
    # Test 1: train_one_epoch
    results['train_one_epoch'] = test_train_one_epoch()
    
    # Test 2: validate
    results['validate'] = test_validate()
    
    # Test 3: multiple epochs
    results['multiple_epochs'] = test_multiple_epochs()
    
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
        print("\n🎉 All tests passed! Stage2_engine.py 验证完成，可以进行 Day 4。")
    else:
        print("\n❌ Some tests failed. Please fix the issues before proceeding.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)


