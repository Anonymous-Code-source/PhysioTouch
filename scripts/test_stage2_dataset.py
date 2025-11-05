#!/usr/bin/env python3
"""
Stage-2 Dataset 完整测试脚本
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torchvision import transforms
from dataloader.stage2_dataset import Stage2PairedDataset


def test_fine_grained():
    """测试 Fine-grained 数据集"""
    print("\n" + "="*60)
    print("测试 1: Fine-grained Dataset")
    print("="*60)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    dataset = Stage2PairedDataset(
        csv_file='./Tacquad/contact_fine.csv',
        data_root='./Tacquad/data_fine',
        data_type='fine',
        transform=transform
    )
    
    print(f"\n✅ Dataset 长度: {len(dataset)}")
    
    # 测试第一个样本
    sample = dataset[0]
    print(f"✅ 第一个样本加载成功")
    print(f"   Object: {sample['object']}, Frame: {sample['frame']}")
    print(f"   Shape: {sample['gelsight'].shape}")
    
    # 测试最后一个样本
    sample_last = dataset[-1]
    print(f"✅ 最后一个样本加载成功")
    print(f"   Object: {sample_last['object']}, Frame: {sample_last['frame']}")
    
    # 测试中间样本
    sample_mid = dataset[len(dataset)//2]
    print(f"✅ 中间样本加载成功")
    print(f"   Object: {sample_mid['object']}, Frame: {sample_mid['frame']}")
    
    return dataset


def test_coarse_grained():
    """测试 Coarse-grained 数据集"""
    print("\n" + "="*60)
    print("测试 2: Coarse-grained Dataset (Indoor)")
    print("="*60)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    dataset = Stage2PairedDataset(
        csv_file='./Tacquad/contact_indoor.csv',
        data_root='./Tacquad/data_indoor',
        data_type='coarse',
        transform=transform
    )
    
    print(f"\n✅ Dataset 长度: {len(dataset)}")
    
    # 测试第一个样本
    sample = dataset[0]
    print(f"✅ 第一个样本加载成功")
    print(f"   Object: {sample['object']}, Frame: {sample['frame']}")
    
    return dataset


def test_batch_loading(dataset):
    """测试批量加载"""
    print("\n" + "="*60)
    print("测试 3: 批量加载")
    print("="*60)
    
    from torch.utils.data import DataLoader
    
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )
    
    # 加载一个 batch
    batch = next(iter(loader))
    
    print(f"✅ Batch 加载成功")
    print(f"   GelSight shape: {batch['gelsight'].shape}")
    print(f"   DIGIT shape: {batch['digit'].shape}")
    print(f"   DuraGel shape: {batch['duragel'].shape}")
    print(f"   Objects: {batch['object']}")
    print(f"   Frames: {batch['frame']}")
    
    # 验证 batch shape
    assert batch['gelsight'].shape == (4, 4, 3, 224, 224), "Batch shape 错误"
    print(f"✅ Batch shape 正确: [B, 4, 3, 224, 224]")
    
    return batch


def test_data_statistics(dataset):
    """测试数据统计信息"""
    print("\n" + "="*60)
    print("测试 4: 数据统计")
    print("="*60)
    
    # 统计每个物体的样本数
    from collections import Counter
    
    objects = [dataset[i]['object'] for i in range(min(100, len(dataset)))]
    obj_counts = Counter(objects)
    
    print(f"\n前 100 个样本的物体分布:")
    for obj, count in list(obj_counts.items())[:5]:
        print(f"   {obj:20s}: {count} samples")
    
    # 检查数据范围
    sample = dataset[0]
    print(f"\n数据值域检查:")
    print(f"   GelSight: [{sample['gelsight'].min():.3f}, {sample['gelsight'].max():.3f}]")
    print(f"   DIGIT:    [{sample['digit'].min():.3f}, {sample['digit'].max():.3f}]")
    print(f"   DuraGel:  [{sample['duragel'].min():.3f}, {sample['duragel'].max():.3f}]")
    
    # 验证值域合理（归一化后应该在 [-3, 3] 之间）
    assert sample['gelsight'].min() > -3 and sample['gelsight'].max() < 3
    print(f"✅ 数据值域合理")


def test_temporal_alignment(dataset):
    """测试时间对齐"""
    print("\n" + "="*60)
    print("测试 5: 时间对齐验证")
    print("="*60)
    
    # 取同一物体的连续样本
    sample1 = dataset[0]
    sample2 = dataset[1]
    
    if sample1['object'] == sample2['object']:
        frame_diff = sample2['frame'] - sample1['frame']
        print(f"✅ 同一物体连续样本:")
        print(f"   Sample 1: Frame {sample1['frame']}")
        print(f"   Sample 2: Frame {sample2['frame']}")
        print(f"   差异: {frame_diff} 帧")
        assert frame_diff == 1, "连续样本应该相差 1 帧"
        print(f"✅ 帧序列连续性正确")


def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("Stage-2 Dataset 完整测试")
    print("="*60)
    
    # 测试 Fine-grained
    fine_dataset = test_fine_grained()
    
    # 测试 Coarse-grained
    coarse_dataset = test_coarse_grained()
    
    # 测试批量加载
    test_batch_loading(fine_dataset)
    
    # 测试数据统计
    test_data_statistics(fine_dataset)
    
    # 测试时间对齐
    test_temporal_alignment(fine_dataset)
    
    print("\n" + "="*60)
    print("✅ 所有测试通过！")
    print("="*60)
    print(f"\n总结:")
    print(f"  Fine-grained samples:   {len(fine_dataset)}")
    print(f"  Coarse-grained samples: {len(coarse_dataset)}")
    print(f"  总样本数: {len(fine_dataset) + len(coarse_dataset)}")


if __name__ == '__main__':
    main()

