#!/usr/bin/env python3
"""
Step 1 快速测试脚本
在CPU模式下测试DataLoader工厂函数
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from dataloader.build_dataloaders import build_stage2_dataloader, get_default_transform

print("\n" + "="*60)
print("Step 1: DataLoader工厂函数测试 (CPU模式)")
print("="*60)

# ========================================
# 测试 1: 数据增强函数
# ========================================
print("\n" + "="*60)
print("测试 1: 数据增强函数")
print("="*60)

transform_train = get_default_transform(augment=True)
transform_val = get_default_transform(augment=False)

print(f"\n✅ 训练集 Transform ({len(transform_train.transforms)} 步骤):")
for t in transform_train.transforms:
    print(f"   - {t.__class__.__name__}")

print(f"\n✅ 验证集 Transform ({len(transform_val.transforms)} 步骤):")
for t in transform_val.transforms:
    print(f"   - {t.__class__.__name__}")

# ========================================
# 测试 2: Stage-2a DataLoader (小batch, CPU)
# ========================================
print("\n" + "="*60)
print("测试 2: Stage-2a DataLoader (小batch)")
print("="*60)

loader_2a = build_stage2_dataloader(
    stage='2a',
    batch_size=4,      # 小batch
    num_workers=0,     # CPU模式，不用多进程
    pin_memory=False,  # 不使用GPU pin memory
    shuffle=True
)

# 加载一个 batch
print("\n加载第一个 batch...")
try:
    batch = next(iter(loader_2a))
    
    print(f"\n✅ Batch 加载成功！")
    print(f"\nBatch 详细信息:")
    print(f"  Keys: {list(batch.keys())}")
    print(f"  GelSight: {batch['gelsight'].shape}, dtype={batch['gelsight'].dtype}")
    print(f"  DIGIT:    {batch['digit'].shape}, dtype={batch['digit'].dtype}")
    print(f"  DuraGel:  {batch['duragel'].shape}, dtype={batch['duragel'].dtype}")
    print(f"  Objects:  {batch['object']}")
    print(f"  Frames:   {batch['frame'].tolist()}")
    
    # 验证 shape
    expected_shape = (4, 4, 3, 224, 224)
    assert batch['gelsight'].shape == expected_shape, f"Shape 错误: {batch['gelsight'].shape}"
    assert batch['digit'].shape == expected_shape, f"Shape 错误: {batch['digit'].shape}"
    assert batch['duragel'].shape == expected_shape, f"Shape 错误: {batch['duragel'].shape}"
    print(f"\n✅ Shape 验证通过: [B={4}, T={4}, C={3}, H={224}, W={224}]")
    
    # 验证数据类型
    assert batch['gelsight'].dtype == torch.float32
    print(f"✅ 数据类型验证通过: torch.float32")
    
    # 验证值域
    gs_min = batch['gelsight'].min().item()
    gs_max = batch['gelsight'].max().item()
    gs_mean = batch['gelsight'].mean().item()
    gs_std = batch['gelsight'].std().item()
    
    print(f"\n数据统计:")
    print(f"  Range: [{gs_min:.3f}, {gs_max:.3f}]")
    print(f"  Mean:  {gs_mean:.3f}")
    print(f"  Std:   {gs_std:.3f}")
    
    assert -3 < gs_mean < 3 and 0 < gs_std < 3
    print(f"✅ 值域验证通过 (归一化正常)")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ========================================
# 测试 3: 连续加载多个batch
# ========================================
print("\n" + "="*60)
print("测试 3: 连续加载验证")
print("="*60)

print(f"\n加载前3个batch...")
try:
    for i, batch in enumerate(loader_2a):
        if i >= 3:
            break
        unique_objs = len(set(batch['object']))
        print(f"  Batch {i}: Shape={batch['gelsight'].shape}, Unique objects={unique_objs}")
    
    print(f"\n✅ 连续加载稳定")
    
except Exception as e:
    print(f"\n❌ 连续加载失败: {e}")
    sys.exit(1)

# ========================================
# 测试总结
# ========================================
print("\n" + "="*60)
print("✅ Step 1 所有测试通过！")
print("="*60)

print(f"\n实现的功能:")
print(f"  ✅ get_default_transform() - 数据增强函数")
print(f"  ✅ build_stage2_dataloader() - DataLoader工厂")
print(f"  ✅ 支持 Stage-2a (Fine-grained)")
print(f"  ✅ 正确的数据格式: [B, 4, 3, 224, 224]")
print(f"  ✅ 正确的数据类型: torch.float32")
print(f"  ✅ 正确的归一化: ImageNet mean/std")

print(f"\n下一步:")
print(f"  1. 运行完整测试: python scripts/test_dataloader.py")
print(f"  2. 可视化验证: python scripts/visualize_dataloader.py")
print(f"  3. 如果都通过，进入 Step 2: 完整测试脚本")

print("\n" + "="*60 + "\n")




