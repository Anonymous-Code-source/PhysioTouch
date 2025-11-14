# 🗺️ Stage-2 数据处理与加载 Roadmap

**目标：** 构建统一、可靠的数据加载 Pipeline  
**时间估算：** 3-5 天  
**原则：** 逐步验证，每步通过再进入下一步  
**版本：** v1.0  
**日期：** 2025-10-31

---

## 📅 完整 Roadmap（3-5 天）

```
Day 1 (4-6h):  准备工作 + CSV 解析
Day 2 (4-6h):  时间对齐算法 + 单元测试
Day 3 (6-8h):  Dataset 类实现 + 基础测试
Day 4 (4-6h):  DataLoader 构建 + 完整测试
Day 5 (2-4h):  可视化验证 + 性能优化
```

---

## 🎯 Day 1：准备工作 + CSV 解析（4-6 小时）

### **阶段目标**

✅ 确认数据完整性  
✅ 实现 CSV 解析功能  
✅ 构建配对索引数据结构

---

### **Task 1.1：环境检查与数据验证（30 分钟）**

**创建文件：** `scripts/check_data_integrity.py`

```python
#!/usr/bin/env python3
"""
数据完整性检查脚本
验证 TacQuad 数据是否完整下载
"""

import os
from pathlib import Path

def check_data_integrity():
    """检查数据完整性"""
    
    print("=" * 60)
    print("TacQuad 数据完整性检查")
    print("=" * 60)
    
    # 1. 检查目录结构
    base_dir = Path('./Tacquad')
    required_dirs = [
        'data_fine',
        'data_indoor',
        'data_outdoor'
    ]
    
    for dir_name in required_dirs:
        dir_path = base_dir / dir_name
        if dir_path.exists():
            print(f"✅ {dir_name}: 存在")
        else:
            print(f"❌ {dir_name}: 不存在！")
            return False
    
    # 2. 检查 CSV 文件
    required_csvs = [
        'contact_fine.csv',
        'contact_indoor.csv',
        'contact_outdoor.csv'
    ]
    
    for csv_name in required_csvs:
        csv_path = base_dir / csv_name
        if csv_path.exists():
            num_lines = sum(1 for _ in open(csv_path))
            print(f"✅ {csv_name}: 存在 ({num_lines} 行)")
        else:
            print(f"❌ {csv_name}: 不存在！")
            return False
    
    # 3. 检查数据目录数量
    for dir_name in required_dirs:
        dir_path = base_dir / dir_name
        num_objects = len(list(dir_path.glob('*_gelsight')))
        print(f"   {dir_name}: {num_objects} objects")
    
    print("\n✅ 数据完整性检查通过！")
    return True


if __name__ == '__main__':
    check_data_integrity()
```

**执行：**
```bash
cd /home/shipeng/PhysioTouch
python scripts/check_data_integrity.py
```

**验收标准：**
- ✅ 所有目录存在
- ✅ 所有 CSV 文件存在
- ✅ 打印物体数量正确

---

### **Task 1.2：实现 CSV 解析函数（1-2 小时）**

**创建文件：** `dataloader/build_paired_index.py`

```python
#!/usr/bin/env python3
"""
TacQuad CSV 解析模块
构建配对索引数据结构
"""

import csv
from pathlib import Path
from typing import Dict, Tuple


def build_paired_index(
    csv_file: str,
    min_sequence_length: int = 4
) -> Dict:
    """
    解析 TacQuad CSV 文件，构建配对索引
    
    Args:
        csv_file: CSV 文件路径
            - Fine: './Tacquad/contact_fine.csv'
            - Coarse: './Tacquad/contact_indoor.csv' or 'contact_outdoor.csv'
        min_sequence_length: 最小序列长度（默认 4，需要前 3 帧历史）
    
    Returns:
        paired_index: {
            'object_folder_name': {
                'frame_ranges': {
                    'gelsight': (start_idx, end_idx),
                    'digit': (start_idx, end_idx),
                    'duragel': (start_idx, end_idx)
                },
                'text': "text description",
                'min_frames': int,  # 最小帧数
                'max_frames': int   # 最大帧数
            },
            ...
        }
    
    CSV 格式（7-8 列）：
        folder_name, 
        gelsight_start, gelsight_end, 
        digit_start, digit_end, 
        duragel_start, duragel_end, 
        [text_description]  (可选)
    """
    
    paired_index = {}
    skipped_count = 0
    
    csv_path = Path(csv_file)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        
        for row_idx, row in enumerate(reader, start=1):
            # 跳过空行或格式错误的行
            if len(row) < 7:
                print(f"⚠️ Row {row_idx}: 格式错误（列数 < 7），跳过")
                skipped_count += 1
                continue
            
            try:
                folder_name = row[0].strip()
                
                # 解析帧范围
                frame_ranges = {
                    'gelsight': (int(row[1]), int(row[2])),
                    'digit':    (int(row[3]), int(row[4])),
                    'duragel':  (int(row[5]), int(row[6]))
                }
                
                # 计算每个传感器的帧数
                frame_counts = {
                    sensor: end - start + 1
                    for sensor, (start, end) in frame_ranges.items()
                }
                
                min_frames = min(frame_counts.values())
                max_frames = max(frame_counts.values())
                
                # 跳过帧数太少的数据
                if min_frames < min_sequence_length:
                    print(f"⚠️ {folder_name}: 帧数太少 ({min_frames} < {min_sequence_length})，跳过")
                    skipped_count += 1
                    continue
                
                # 提取文本描述（可选）
                text_description = row[7].strip() if len(row) > 7 else ""
                
                # 保存到索引
                paired_index[folder_name] = {
                    'frame_ranges': frame_ranges,
                    'frame_counts': frame_counts,
                    'min_frames': min_frames,
                    'max_frames': max_frames,
                    'text': text_description
                }
                
            except (ValueError, IndexError) as e:
                print(f"⚠️ Row {row_idx}: 解析错误 ({e})，跳过")
                skipped_count += 1
                continue
    
    # 打印统计信息
    print(f"\n{'='*60}")
    print(f"CSV 解析完成: {csv_file}")
    print(f"{'='*60}")
    print(f"✅ 成功解析: {len(paired_index)} objects")
    print(f"⚠️ 跳过: {skipped_count} rows")
    
    # 统计帧数分布
    all_min_frames = [info['min_frames'] for info in paired_index.values()]
    all_max_frames = [info['max_frames'] for info in paired_index.values()]
    
    print(f"\n帧数统计:")
    print(f"  最小帧数: {min(all_min_frames)} - {max(all_min_frames)}")
    print(f"  最大帧数: {min(all_max_frames)} - {max(all_max_frames)}")
    
    return paired_index


def print_paired_index_summary(paired_index: Dict, num_examples: int = 3):
    """
    打印配对索引摘要
    
    Args:
        paired_index: 配对索引字典
        num_examples: 打印前 N 个示例
    """
    print(f"\n{'='*60}")
    print(f"配对索引摘要")
    print(f"{'='*60}")
    
    # 打印前 N 个示例
    for idx, (obj_name, info) in enumerate(list(paired_index.items())[:num_examples]):
        print(f"\n[{idx+1}] {obj_name}")
        print(f"    GelSight: {info['frame_ranges']['gelsight']} ({info['frame_counts']['gelsight']} 帧)")
        print(f"    DIGIT:    {info['frame_ranges']['digit']} ({info['frame_counts']['digit']} 帧)")
        print(f"    DuraGel:  {info['frame_ranges']['duragel']} ({info['frame_counts']['duragel']} 帧)")
        print(f"    Min/Max:  {info['min_frames']} / {info['max_frames']}")
        if info['text']:
            print(f"    Text:     {info['text'][:50]}...")


# ============================================
# 单元测试
# ============================================
def test_build_paired_index():
    """测试 CSV 解析功能"""
    
    print("\n" + "="*60)
    print("测试：Fine-grained CSV 解析")
    print("="*60)
    
    # 测试 Fine-grained
    fine_index = build_paired_index('./Tacquad/contact_fine.csv')
    print_paired_index_summary(fine_index, num_examples=3)
    
    assert len(fine_index) > 0, "Fine-grained 索引为空！"
    assert len(fine_index) <= 32, f"Fine-grained objects 数量异常: {len(fine_index)}"
    
    print("\n✅ Fine-grained 解析测试通过！")
    
    # 测试 Coarse-grained (indoor)
    print("\n" + "="*60)
    print("测试：Coarse-grained (indoor) CSV 解析")
    print("="*60)
    
    coarse_indoor_index = build_paired_index('./Tacquad/contact_indoor.csv')
    print_paired_index_summary(coarse_indoor_index, num_examples=2)
    
    assert len(coarse_indoor_index) > 0, "Coarse-grained (indoor) 索引为空！"
    
    print("\n✅ Coarse-grained (indoor) 解析测试通过！")
    
    print("\n" + "="*60)
    print("✅ 所有 CSV 解析测试通过！")
    print("="*60)


if __name__ == '__main__':
    test_build_paired_index()
```

**执行：**
```bash
cd /home/shipeng/PhysioTouch
python dataloader/build_paired_index.py
```

**验收标准：**
- ✅ 成功解析 Fine-grained CSV（~25-32 objects）
- ✅ 成功解析 Coarse-grained CSV（~50+ objects）
- ✅ 打印示例数据格式正确
- ✅ 无报错

---

## 🎯 Day 2：时间对齐算法 + 单元测试（4-6 小时）

### **阶段目标**

✅ 实现时间对齐算法  
✅ 编写完整单元测试  
✅ 验证对齐正确性

---

### **Task 2.1：实现时间对齐算法（1 小时）**

**创建文件：** `dataloader/temporal_alignment.py`

```python
#!/usr/bin/env python3
"""
时间对齐模块
实现线性插值对齐算法
"""

from typing import Tuple, Dict


def get_temporally_aligned_frame(
    source_sensor: str,
    source_frame: int,
    target_sensor: str,
    frame_ranges: Dict[str, Tuple[int, int]]
) -> int:
    """
    时间对齐：将源传感器的帧映射到目标传感器
    
    使用线性插值：
    假设所有传感器同时开始和结束接触，中间时间线性对应
    
    Args:
        source_sensor: 源传感器名称（'gelsight', 'digit', 'duragel'）
        source_frame: 源传感器的帧索引
        target_sensor: 目标传感器名称
        frame_ranges: 帧范围字典 {sensor: (start, end)}
    
    Returns:
        target_frame: 目标传感器的对齐帧索引
    
    Example:
        frame_ranges = {
            'gelsight': (0, 199),  # 200 帧
            'digit': (0, 238),     # 239 帧
            'duragel': (0, 239)    # 240 帧
        }
        
        # GelSight frame 100 (50%) → DIGIT frame 119 (50%)
        result = get_temporally_aligned_frame('gelsight', 100, 'digit', frame_ranges)
        # result = 119
    """
    
    # 获取源传感器和目标传感器的帧范围
    src_start, src_end = frame_ranges[source_sensor]
    tgt_start, tgt_end = frame_ranges[target_sensor]
    
    # 计算总帧数
    src_total = src_end - src_start + 1
    tgt_total = tgt_end - tgt_start + 1
    
    # 边界检查
    if source_frame < src_start or source_frame > src_end:
        raise ValueError(
            f"Source frame {source_frame} out of range "
            f"[{src_start}, {src_end}] for {source_sensor}"
        )
    
    # 计算相对位置（归一化到 [0, 1]）
    src_relative = (source_frame - src_start) / (src_total - 1)
    
    # 映射到目标传感器
    target_frame = tgt_start + src_relative * (tgt_total - 1)
    
    # 四舍五入到最近的整数
    target_frame = int(round(target_frame))
    
    # 边界保护
    target_frame = max(tgt_start, min(target_frame, tgt_end))
    
    return target_frame


def batch_align_frames(
    base_sensor: str,
    base_frame: int,
    frame_ranges: Dict[str, Tuple[int, int]],
    sensors: list = None
) -> Dict[str, int]:
    """
    批量对齐：将基准传感器的一帧对齐到所有其他传感器
    
    Args:
        base_sensor: 基准传感器
        base_frame: 基准帧
        frame_ranges: 帧范围字典
        sensors: 传感器列表（默认 ['gelsight', 'digit', 'duragel']）
    
    Returns:
        aligned_frames: {sensor: aligned_frame}
    """
    if sensors is None:
        sensors = ['gelsight', 'digit', 'duragel']
    
    aligned_frames = {}
    
    for sensor in sensors:
        if sensor == base_sensor:
            aligned_frames[sensor] = base_frame
        else:
            aligned_frames[sensor] = get_temporally_aligned_frame(
                base_sensor, base_frame, sensor, frame_ranges
            )
    
    return aligned_frames


# ============================================
# 单元测试
# ============================================
def test_temporal_alignment():
    """测试时间对齐算法"""
    
    print("\n" + "="*60)
    print("时间对齐算法单元测试")
    print("="*60)
    
    # 测试用例
    frame_ranges = {
        'gelsight': (0, 199),  # 200 帧
        'digit': (0, 238),     # 239 帧
        'duragel': (0, 239)    # 240 帧
    }
    
    test_cases = [
        # (source_sensor, source_frame, target_sensor, expected_result)
        ('gelsight', 0, 'digit', 0),       # 起始帧
        ('gelsight', 199, 'digit', 238),   # 结束帧
        ('gelsight', 100, 'digit', 119),   # 中间帧（50%）
        ('gelsight', 0, 'duragel', 0),
        ('gelsight', 199, 'duragel', 239),
        ('gelsight', 100, 'duragel', 120),
        ('digit', 119, 'gelsight', 100),   # 反向对齐
        ('duragel', 120, 'gelsight', 100),
    ]
    
    print("\n测试用例:")
    all_passed = True
    
    for idx, (src_sensor, src_frame, tgt_sensor, expected) in enumerate(test_cases, 1):
        result = get_temporally_aligned_frame(
            src_sensor, src_frame, tgt_sensor, frame_ranges
        )
        
        passed = (result == expected)
        status = "✅" if passed else "❌"
        
        print(f"{status} Test {idx}: {src_sensor}[{src_frame}] → {tgt_sensor}[{result}] "
              f"(expected {expected})")
        
        if not passed:
            all_passed = False
    
    # 测试批量对齐
    print("\n测试批量对齐:")
    aligned = batch_align_frames('gelsight', 100, frame_ranges)
    print(f"  GelSight: {aligned['gelsight']}")
    print(f"  DIGIT:    {aligned['digit']}")
    print(f"  DuraGel:  {aligned['duragel']}")
    
    # 验证
    assert aligned['gelsight'] == 100
    assert aligned['digit'] == 119
    assert aligned['duragel'] == 120
    
    if all_passed:
        print("\n✅ 所有测试通过！")
    else:
        print("\n❌ 部分测试失败！")
        raise AssertionError("Time alignment tests failed")


if __name__ == '__main__':
    test_temporal_alignment()
```

**执行：**
```bash
python dataloader/temporal_alignment.py
```

**验收标准：**
- ✅ 所有测试用例通过
- ✅ 边界条件正确（0→0, 199→239）
- ✅ 中间点对齐正确（100→119）

---

### **Task 2.2：可视化验证对齐（1 小时）**

**创建文件：** `scripts/visualize_alignment.py`

```python
#!/usr/bin/env python3
"""
可视化时间对齐
验证对齐算法的正确性
"""

import matplotlib.pyplot as plt
import numpy as np
from dataloader.temporal_alignment import batch_align_frames


def visualize_alignment_theory():
    """
    理论可视化：展示时间对齐的原理
    """
    frame_ranges = {
        'gelsight': (0, 199),
        'digit': (0, 238),
        'duragel': (0, 239)
    }
    
    # 生成对齐映射
    gelsight_frames = np.arange(0, 200, 10)  # 每 10 帧采样
    
    digit_aligned = []
    duragel_aligned = []
    
    for gs_frame in gelsight_frames:
        aligned = batch_align_frames('gelsight', gs_frame, frame_ranges)
        digit_aligned.append(aligned['digit'])
        duragel_aligned.append(aligned['duragel'])
    
    # 绘图
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(gelsight_frames, gelsight_frames, 'o-', label='GelSight (base)', linewidth=2)
    ax.plot(gelsight_frames, digit_aligned, 's-', label='DIGIT (aligned)', linewidth=2)
    ax.plot(gelsight_frames, duragel_aligned, '^-', label='DuraGel (aligned)', linewidth=2)
    
    ax.set_xlabel('GelSight Frame Index', fontsize=12)
    ax.set_ylabel('Aligned Frame Index', fontsize=12)
    ax.set_title('Temporal Alignment: Linear Interpolation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # 标注关键点
    key_points = [(0, 0), (100, 119), (199, 238)]
    for gs, digit in key_points:
        ax.plot(gs, digit, 'ro', markersize=8)
        ax.annotate(
            f'({gs}, {digit})',
            xy=(gs, digit),
            xytext=(gs+10, digit+10),
            fontsize=9,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
            arrowprops=dict(arrowstyle='->', color='red')
        )
    
    plt.tight_layout()
    plt.savefig('./alignment_theory.png', dpi=150)
    print("✅ 理论可视化保存到: ./alignment_theory.png")


if __name__ == '__main__':
    visualize_alignment_theory()
```

**执行：**
```bash
python scripts/visualize_alignment.py
```

**验收标准：**
- ✅ 生成对齐曲线图
- ✅ 肉眼验证线性关系
- ✅ 关键点标注正确

---

## 🎯 Day 3：Dataset 类实现（6-8 小时）

### **阶段目标**

✅ 实现完整的 `Stage2PairedDataset` 类  
✅ 通过基础加载测试  
✅ 处理异常情况

---

### **Task 3.1：实现 Dataset 类（3-4 小时）**

**创建文件：** `dataloader/stage2_dataset.py`

```python
#!/usr/bin/env python3
"""
Stage-2 配对数据集
统一处理 Fine-grained 和 Coarse-grained 数据
"""

from torch.utils.data import Dataset
from PIL import Image
import torch
import os
from pathlib import Path

from .build_paired_index import build_paired_index
from .temporal_alignment import batch_align_frames


class Stage2PairedDataset(Dataset):
    """
    Stage-2 TacQuad 配对数据集
    
    特点：
    1. 支持 Fine 和 Coarse 数据（统一接口）
    2. 时间对齐（线性插值）
    3. 返回 3 个传感器的 4 帧序列
    """
    
    def __init__(
        self,
        csv_file: str,
        data_root: str,
        data_type: str = 'fine',
        transform=None,
        min_sequence_length: int = 4,
        base_sensor: str = 'gelsight'
    ):
        """
        Args:
            csv_file: CSV 文件路径
            data_root: 数据根目录
            data_type: 'fine' or 'coarse'（仅用于标记）
            transform: torchvision.transforms
            min_sequence_length: 最小序列长度（默认 4）
            base_sensor: 基准传感器（默认 'gelsight'）
        """
        self.csv_file = csv_file
        self.data_root = Path(data_root)
        self.data_type = data_type
        self.transform = transform
        self.min_sequence_length = min_sequence_length
        self.base_sensor = base_sensor
        
        # 解析 CSV
        print(f"\n[{data_type.upper()}] Loading dataset from {csv_file}")
        self.paired_index = build_paired_index(csv_file, min_sequence_length)
        
        # 构建样本列表
        self.samples = self._build_sample_list()
        
        print(f"[{data_type.upper()}] Dataset ready:")
        print(f"  Objects: {len(self.paired_index)}")
        print(f"  Samples: {len(self.samples)}")
    
    def _build_sample_list(self):
        """
        构建样本列表
        以基准传感器为准，从第 4 帧开始
        """
        samples = []
        
        for obj_name, info in self.paired_index.items():
            base_start, base_end = info['frame_ranges'][self.base_sensor]
            
            # 从第 4 帧开始（索引 start+3），需要前 3 帧历史
            for frame_idx in range(base_start + 3, base_end + 1):
                samples.append((obj_name, self.base_sensor, frame_idx))
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        加载一个样本
        
        Returns:
            {
                'gelsight': [4, 3, 224, 224],
                'digit':    [4, 3, 224, 224],
                'duragel':  [4, 3, 224, 224],
                'object':   str,
                'frame':    int,
                'data_type': str
            }
        """
        obj_name, base_sensor, base_frame = self.samples[idx]
        frame_ranges = self.paired_index[obj_name]['frame_ranges']
        
        # 批量时间对齐
        aligned_frames = batch_align_frames(
            base_sensor, base_frame, frame_ranges
        )
        
        # 加载 3 个传感器的 4 帧序列
        images = {}
        for sensor in ['gelsight', 'digit', 'duragel']:
            sensor_frames = self._load_sensor_sequence(
                obj_name, sensor, aligned_frames[sensor]
            )
            images[sensor] = sensor_frames
        
        return {
            'gelsight': images['gelsight'],
            'digit':    images['digit'],
            'duragel':  images['duragel'],
            'object':   obj_name,
            'frame':    base_frame,
            'data_type': self.data_type
        }
    
    def _load_sensor_sequence(self, obj_name, sensor, center_frame):
        """
        加载传感器的 4 帧序列 [t-3, t-2, t-1, t]
        
        Args:
            obj_name: 物体名称
            sensor: 传感器名称
            center_frame: 中心帧索引 (t)
        
        Returns:
            frames: [4, 3, H, W] Tensor
        """
        frames = []
        
        for offset in range(-3, 1):  # [-3, -2, -1, 0]
            frame_idx = center_frame + offset
            
            # 构建文件路径
            frame_path = self.data_root / f'{obj_name}_{sensor}' / f'{frame_idx}.png'
            
            try:
                # 加载图像
                img = Image.open(frame_path).convert('RGB')
                
                # 应用 transform
                if self.transform:
                    img = self.transform(img)
                
                frames.append(img)
                
            except FileNotFoundError:
                print(f"⚠️ File not found: {frame_path}")
                # 用零图像替代（或其他处理）
                if self.transform:
                    # 创建与 transform 输出相同尺寸的零张量
                    img = torch.zeros(3, 224, 224)
                else:
                    # PIL 零图像
                    img = Image.new('RGB', (224, 224), color=(0, 0, 0))
                frames.append(img)
        
        # Stack: [4, 3, H, W]
        return torch.stack(frames, dim=0)


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    from torchvision import transforms
    
    # 定义 transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 测试 Fine-grained
    print("\n" + "="*60)
    print("测试 Fine-grained Dataset")
    print("="*60)
    
    fine_dataset = Stage2PairedDataset(
        csv_file='./Tacquad/contact_fine.csv',
        data_root='./Tacquad/data_fine',
        data_type='fine',
        transform=transform
    )
    
    print(f"\nDataset 长度: {len(fine_dataset)}")
    
    # 加载一个样本
    sample = fine_dataset[0]
    
    print(f"\n样本格式:")
    print(f"  GelSight shape: {sample['gelsight'].shape}")
    print(f"  DIGIT shape: {sample['digit'].shape}")
    print(f"  DuraGel shape: {sample['duragel'].shape}")
    print(f"  Object: {sample['object']}")
    print(f"  Frame: {sample['frame']}")
    print(f"  Data type: {sample['data_type']}")
    
    print("\n✅ Fine-grained Dataset 测试通过！")
```

**执行：**
```bash
cd /home/shipeng/PhysioTouch
python -m dataloader.stage2_dataset
```

**验收标准：**
- ✅ 成功加载 Fine-grained 数据
- ✅ 样本格式正确
- ✅ Shape 正确：`[4, 3, 224, 224]`
- ✅ 无报错

---

## 🎯 Day 4：DataLoader 构建 + 完整测试（4-6 小时）

### **Task 4.1：构建 DataLoader 工厂函数（2 小时）**

**创建文件：** `dataloader/build_dataloaders.py`

```python
#!/usr/bin/env python3
"""
DataLoader 构建模块
提供统一接口创建不同阶段的 DataLoader
"""

from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms

from .stage2_dataset import Stage2PairedDataset


def get_default_transform(augment=True):
    """
    获取默认的数据增强
    
    Args:
        augment: 是否使用数据增强（训练集 True，验证集 False）
    """
    if augment:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def build_stage2_dataloader(
    stage='2a',
    batch_size=256,
    num_workers=8,
    pin_memory=True,
    shuffle=True
):
    """
    构建 Stage-2 DataLoader
    
    Args:
        stage: '2a', '2b', '2c'
        batch_size: batch 大小
        num_workers: 数据加载线程数
        pin_memory: 是否使用 pin_memory
        shuffle: 是否打乱
    
    Returns:
        loader: DataLoader
    """
    transform = get_default_transform(augment=True)
    
    if stage in ['2a', '2b']:
        # Stage-2a/2b: 只用 Fine-grained
        print(f"\n[Stage {stage}] Using Fine-grained data only")
        
        dataset = Stage2PairedDataset(
            csv_file='./Tacquad/contact_fine.csv',
            data_root='./Tacquad/data_fine',
            data_type='fine',
            transform=transform
        )
        
    elif stage == '2c':
        # Stage-2c: Fine + Coarse 混合
        print(f"\n[Stage {stage}] Using Fine + Coarse mixed data")
        
        fine_dataset = Stage2PairedDataset(
            csv_file='./Tacquad/contact_fine.csv',
            data_root='./Tacquad/data_fine',
            data_type='fine',
            transform=transform
        )
        
        coarse_indoor = Stage2PairedDataset(
            csv_file='./Tacquad/contact_indoor.csv',
            data_root='./Tacquad/data_indoor',
            data_type='coarse',
            transform=transform
        )
        
        coarse_outdoor = Stage2PairedDataset(
            csv_file='./Tacquad/contact_outdoor.csv',
            data_root='./Tacquad/data_outdoor',
            data_type='coarse',
            transform=transform
        )
        
        # 合并数据集
        dataset = ConcatDataset([fine_dataset, coarse_indoor, coarse_outdoor])
    
    else:
        raise ValueError(f"Unknown stage: {stage}")
    
    # 创建 DataLoader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # 丢弃最后不完整的 batch
    )
    
    print(f"\n[Stage {stage}] DataLoader ready:")
    print(f"  Dataset size: {len(dataset)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Batches per epoch: {len(loader)}")
    
    return loader


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    # 测试 Stage-2a
    print("="*60)
    print("测试 Stage-2a DataLoader")
    print("="*60)
    
    loader_2a = build_stage2_dataloader(
        stage='2a',
        batch_size=8,
        num_workers=2
    )
    
    # 加载一个 batch
    batch = next(iter(loader_2a))
    
    print(f"\nBatch 格式:")
    print(f"  GelSight: {batch['gelsight'].shape}")
    print(f"  DIGIT: {batch['digit'].shape}")
    print(f"  DuraGel: {batch['duragel'].shape}")
    print(f"  Objects: {batch['object']}")
    print(f"  Frames: {batch['frame']}")
    
    print("\n✅ Stage-2a DataLoader 测试通过！")
```

**执行：**
```bash
python -m dataloader.build_dataloaders
```

**验收标准：**
- ✅ 成功创建 DataLoader
- ✅ Batch 格式正确
- ✅ Shape: `[B, 4, 3, 224, 224]`

---

## 🎯 Day 5：可视化验证 + 性能优化（2-4 小时）

### **Task 5.1：端到端可视化验证（2 小时）**

**创建文件：** `scripts/visualize_batch.py`

```python
#!/usr/bin/env python3
"""
可视化 Batch 数据
验证时间对齐和数据质量
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataloader.build_dataloaders import build_stage2_dataloader


def denormalize(img_tensor):
    """反归一化"""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img = img_tensor.permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    img = np.clip(img, 0, 1)
    return img


def visualize_aligned_batch(save_path='./batch_visualization.png'):
    """
    可视化一个 batch 的时间对齐效果
    """
    # 加载数据
    loader = build_stage2_dataloader(stage='2a', batch_size=4, shuffle=True)
    batch = next(iter(loader))
    
    # 创建图表：4 个样本 × 3 个传感器
    fig, axes = plt.subplots(4, 3, figsize=(15, 20))
    
    for sample_idx in range(min(4, batch['gelsight'].shape[0])):
        for sensor_idx, sensor in enumerate(['gelsight', 'digit', 'duragel']):
            # 获取第 1 帧（索引 0）
            img = batch[sensor][sample_idx, 0]  # [3, 224, 224]
            img = denormalize(img)
            
            ax = axes[sample_idx, sensor_idx]
            ax.imshow(img)
            ax.set_title(
                f'{sensor.upper()}\n'
                f'{batch["object"][sample_idx]}\n'
                f'Frame {batch["frame"][sample_idx].item()}',
                fontsize=10
            )
            ax.axis('off')
    
    plt.suptitle('Time-Aligned Multi-Sensor Batch', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Visualization saved to {save_path}")


if __name__ == '__main__':
    visualize_aligned_batch()
```

**执行：**
```bash
python scripts/visualize_batch.py
```

**验收标准：**
- ✅ 生成可视化图像
- ✅ 3 个传感器的图像应显示同一物体同一接触
- ✅ 肉眼判断：压痕、纹理应相似

---

## ✅ 最终验收清单

### **完成标准（Day 5 结束时）**

```python
# 文件结构检查
PhysioTouch/
├── dataloader/
│   ├── __init__.py
│   ├── build_paired_index.py       ✅
│   ├── temporal_alignment.py       ✅
│   ├── stage2_dataset.py           ✅
│   └── build_dataloaders.py        ✅
├── scripts/
│   ├── check_data_integrity.py     ✅
│   ├── visualize_alignment.py      ✅
│   └── visualize_batch.py          ✅
└── tests/
    └── test_dataloader.py          ✅ (推荐创建)


# 功能验收
[ ] 1. CSV 解析正确（Fine + Coarse）
[ ] 2. 时间对齐算法通过所有测试
[ ] 3. Dataset 成功加载数据
[ ] 4. DataLoader 成功输出 Batch
[ ] 5. 可视化验证通过（肉眼检查）
[ ] 6. 无内存泄漏（长时间加载测试）
[ ] 7. 加载速度 > 100 samples/s


# 数据质量验收
[ ] 1. 3 个传感器的图像应是同一接触点
[ ] 2. 4 帧序列应是连续的
[ ] 3. Shape 正确：[B, 4, 3, 224, 224]
[ ] 4. 数据类型正确：torch.float32
[ ] 5. 值域正确：归一化后 ~[-2, 2]
```

---

## 📊 性能基准

```python
# 预期性能（V100 GPU）
Fine-grained:
  - Dataset 大小: ~17,000 样本
  - Batch 加载时间: < 100ms (batch_size=256)
  - 加载速度: > 200 samples/s

Coarse-grained:
  - Dataset 大小: ~55,000 样本
  - Batch 加载时间: < 100ms
  - 加载速度: > 200 samples/s
```

---

## 🎯 总结

**3-5 天完整 Roadmap：**

| Day | 任务 | 验收 | 时间 |
|-----|------|------|------|
| **Day 1** | 数据检查 + CSV 解析 | ✅ 解析 32 objects | 4-6h |
| **Day 2** | 时间对齐 + 单元测试 | ✅ 所有测试通过 | 4-6h |
| **Day 3** | Dataset 实现 | ✅ 成功加载样本 | 6-8h |
| **Day 4** | DataLoader 构建 | ✅ Batch 格式正确 | 4-6h |
| **Day 5** | 可视化验证 | ✅ 肉眼确认对齐 | 2-4h |

**下一步：** 完成数据加载后，进入 **Week 2: 模型实现**（加载 Stage-1、实现 Projection Head 等）

---

## 📞 参考文档

- **技术规范：** `STAGE2_TASK_SPECIFICATION.md`
- **实施路线：** `STAGE2_IMPLEMENTATION_ROADMAP.md`
- **TacQuad 数据集：** https://huggingface.co/datasets/xxuan01/TacQuad

---

**按照这个 Roadmap 逐步执行，每个 Task 验收通过再进入下一步！** 🚀✅

---

**文档状态：** ✅ Ready to Execute  
**最后更新：** 2025-10-31  
**版本：** v1.0

