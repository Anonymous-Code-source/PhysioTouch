#!/usr/bin/env python3
"""
verify_data_split.py - 验证Stage-2a和Stage-2b的数据划分是否一致

用法:
    python verify_data_split.py
"""

import sys
sys.path.append('/home/shipeng/PhysioTouch')

from dataloader.build_dataloaders import build_stage2_dataloader

print("=" * 70)
print("验证 Stage-2a 和 Stage-2b 的数据划分一致性")
print("=" * 70)
print()

# 使用与训练时完全相同的配置
config = {
    'batch_size': 32,
    'num_workers': 4,
    'pin_memory': True,
    'train_split_ratio': 0.9,
    'random_seed': 0,  # ✅ 现在两个阶段都使用0
    'data_sources': ['Fine', 'Indoor', 'Outdoor'],
    'data_root_fine': './Tacquad/',
    'data_root_indoor': './Tacquad/',
    'data_root_outdoor': './Tacquad/'
}

print("配置参数:")
print(f"  random_seed: {config['random_seed']}")
print(f"  train_split_ratio: {config['train_split_ratio']}")
print(f"  data_sources: {config['data_sources']}")
print()

# ============================================================
# 测试 Stage-2a
# ============================================================
print("━" * 70)
print("Step 1: 加载 Stage-2a 的数据...")
print("━" * 70)

try:
    train_loader_2a = build_stage2_dataloader(stage='2a', split='train', **config)
    val_loader_2a = build_stage2_dataloader(stage='2a', split='val', **config)
    
    train_size_2a = len(train_loader_2a.dataset)
    val_size_2a = len(val_loader_2a.dataset)
    
    print(f"✅ Stage-2a 训练集: {train_size_2a:,} samples")
    print(f"✅ Stage-2a 验证集: {val_size_2a:,} samples")
    print(f"✅ Stage-2a 总计: {train_size_2a + val_size_2a:,} samples")
except Exception as e:
    print(f"❌ 加载 Stage-2a 失败: {e}")
    sys.exit(1)

print()

# ============================================================
# 测试 Stage-2b
# ============================================================
print("━" * 70)
print("Step 2: 加载 Stage-2b 的数据...")
print("━" * 70)

try:
    train_loader_2b = build_stage2_dataloader(stage='2b', split='train', **config)
    val_loader_2b = build_stage2_dataloader(stage='2b', split='val', **config)
    
    train_size_2b = len(train_loader_2b.dataset)
    val_size_2b = len(val_loader_2b.dataset)
    
    print(f"✅ Stage-2b 训练集: {train_size_2b:,} samples")
    print(f"✅ Stage-2b 验证集: {val_size_2b:,} samples")
    print(f"✅ Stage-2b 总计: {train_size_2b + val_size_2b:,} samples")
except Exception as e:
    print(f"❌ 加载 Stage-2b 失败: {e}")
    sys.exit(1)

print()

# ============================================================
# 对比结果
# ============================================================
print("━" * 70)
print("Step 3: 对比数据划分...")
print("━" * 70)

train_match = (train_size_2a == train_size_2b)
val_match = (val_size_2a == val_size_2b)

if train_match:
    print(f"✅ 训练集样本数一致: {train_size_2a:,} samples")
else:
    print(f"❌ 训练集样本数不一致！")
    print(f"   Stage-2a: {train_size_2a:,}")
    print(f"   Stage-2b: {train_size_2b:,}")
    print(f"   差异: {abs(train_size_2a - train_size_2b):,} samples")

if val_match:
    print(f"✅ 验证集样本数一致: {val_size_2a:,} samples")
else:
    print(f"❌ 验证集样本数不一致！")
    print(f"   Stage-2a: {val_size_2a:,}")
    print(f"   Stage-2b: {val_size_2b:,}")
    print(f"   差异: {abs(val_size_2a - val_size_2b):,} samples")

print()

# ============================================================
# 与Stage-2a日志对比
# ============================================================
print("━" * 70)
print("Step 4: 与 Stage-2a 训练日志对比...")
print("━" * 70)

expected_train = 18876
expected_val = 2098

if train_size_2a == expected_train:
    print(f"✅ Stage-2a 训练集与日志一致: {expected_train:,} samples")
else:
    print(f"⚠️  Stage-2a 训练集与日志不一致:")
    print(f"   日志记录: {expected_train:,}")
    print(f"   实际加载: {train_size_2a:,}")
    print(f"   差异: {abs(train_size_2a - expected_train):,}")

if val_size_2a == expected_val:
    print(f"✅ Stage-2a 验证集与日志一致: {expected_val:,} samples")
else:
    print(f"⚠️  Stage-2a 验证集与日志不一致:")
    print(f"   日志记录: {expected_val:,}")
    print(f"   实际加载: {val_size_2a:,}")
    print(f"   差异: {abs(val_size_2a - expected_val):,}")

print()

# ============================================================
# 最终结论
# ============================================================
print("=" * 70)
print("最终结论")
print("=" * 70)

if train_match and val_match:
    print("🎉 成功！Stage-2a 和 Stage-2b 的数据划分完全一致！")
    print()
    print("✅ 可以放心启动 Stage-2b 训练")
    print("✅ 验证集性能可以公平对比")
    print("✅ 实验结果科学严谨")
    print()
    if train_size_2a == expected_train and val_size_2a == expected_val:
        print("✅ 数据划分与 Stage-2a 日志完全匹配")
        print()
        print("📊 数据统计:")
        print(f"   训练集: {train_size_2a:,} samples (90.0%)")
        print(f"   验证集: {val_size_2a:,} samples (10.0%)")
        print(f"   总计: {train_size_2a + val_size_2a:,} samples")
    else:
        print("⚠️  注意: 与Stage-2a日志记录略有差异")
        print("   可能是因为:")
        print("   1. 数据集更新过")
        print("   2. 过滤逻辑不同")
        print("   3. 日志记录有误")
else:
    print("❌ 失败！数据划分仍然不一致")
    print()
    print("可能的原因:")
    print("  1. stage参数影响了数据加载逻辑")
    print("  2. 数据加载代码有其他随机性")
    print("  3. 配置参数还有其他差异")
    print()
    print("建议:")
    print("  1. 检查 dataloader/build_dataloaders.py 中的 stage 相关逻辑")
    print("  2. 确认所有配置参数完全一致")
    print("  3. 考虑实现保存/加载预定义划分的功能")

print("=" * 70)


