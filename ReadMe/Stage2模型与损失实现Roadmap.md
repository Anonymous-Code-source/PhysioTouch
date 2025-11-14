# 🗺️ Stage-2 模型与损失实现 Roadmap

**目标：** 实现 Stage-2 核心组件（模型、损失函数、训练引擎）  
**时间估算：** 5-7 天（Week 2）  
**原则：** 逐步实现，单元测试驱动，每个组件独立验证  
**版本：** v1.0  
**日期：** 2025-11-01

---

## 📅 完整 Roadmap（5-7 天）

```
Day 1 (6-8h):  Stage-1 Encoder 加载 + 选择性冻结
Day 2 (6-8h):  Projection Head + Domain Discriminator 实现
Day 3 (8-10h): Multi-Positive InfoNCE Loss 实现
Day 4 (6-8h):  InfoMax-Share Loss + 组合损失测试
Day 5 (6-8h):  训练引擎实现 + 完整集成测试
Day 6-7 (可选): Group-DRO 实现（根据 Stage-2b 结果决定）
```

---

## 📁 目录结构规划

```
PhysioTouch/
├── model/
│   ├── __init__.py
│   ├── stage2_model.py           # Stage-2 主模型
│   ├── projection_head.py        # Projection Head (768→128)
│   └── discriminator.py          # Domain Discriminator (128→3)
├── losses/
│   ├── __init__.py
│   ├── multi_positive_infonce.py # Multi-Positive InfoNCE Loss
│   ├── infomax_share.py          # InfoMax-Share Loss (Uniform KL)
│   └── group_dro.py              # Group-DRO (可选)
├── Stage2_engine.py              # 训练引擎
├── Stage2_main.py                # 主训练脚本
├── scripts/
│   ├── test_stage2_model.py      # 模型测试脚本
│   ├── test_stage2_losses.py     # 损失函数测试脚本
│   └── test_stage2_integration.py # 集成测试脚本
└── evaluation/
    ├── __init__.py
    ├── loso_eval.py              # LoSO 评估
    └── domain_probe.py           # 域探针评估
```

---

## 🎯 Day 1：Stage-1 Encoder 加载 + 选择性冻结（6-8 小时）

### **阶段目标**

✅ 成功加载 Stage-1 预训练权重  
✅ 实现选择性冻结（冻结前 20 层，微调后 4 层）  
✅ 验证前向传播正确性

---

### **Task 1.1：创建模型目录结构（10 分钟）**

**执行命令：**
```bash
cd /home/shipeng/PhysioTouch

# 创建目录结构
mkdir -p model losses evaluation scripts

# 创建 __init__.py
touch model/__init__.py
touch losses/__init__.py
touch evaluation/__init__.py

# 验证
tree model losses evaluation -L 1
```

**验收标准：**
```
✅ model/ 目录存在
✅ losses/ 目录存在
✅ evaluation/ 目录存在
✅ 所有 __init__.py 创建完成
```

---

### **Task 1.2：实现 Stage-1 Encoder 加载函数（2-3 小时）**

**创建文件：** `model/stage2_model.py`

**实现要点：**
1. 加载 Stage-1 的 checkpoint
2. 提取 encoder 部分（排除 decoder）
3. 实现选择性冻结功能
4. 支持多 GPU 训练

**代码框架：**

```python
"""
model/stage2_model.py
Stage-2 跨传感器无感表征学习模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .projection_head import ProjectionHead
from .discriminator import DomainDiscriminator


def load_stage1_encoder(checkpoint_path, device='cuda'):
    """
    从 Stage-1 checkpoint 加载预训练 encoder
    
    Args:
        checkpoint_path: Stage-1 模型权重路径
        device: 'cuda' 或 'cpu'
    
    Returns:
        encoder: 预训练的 ViT encoder
    """
    print(f"Loading Stage-1 checkpoint from: {checkpoint_path}")
    
    # 加载 checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 提取 state_dict
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # 导入 Stage-1 的模型定义
    from models_videomae import vit_base_patch16_224
    
    # 创建 encoder
    encoder = vit_base_patch16_224(
        num_classes=0,  # 不需要分类头
        all_frames=4,
        tubelet_size=1,
        drop_path_rate=0.1,
        use_learnable_pos_emb=False
    )
    
    # 加载权重（只加载 encoder 部分）
    encoder_state_dict = {}
    for key, value in state_dict.items():
        # 过滤掉 decoder 相关权重
        if key.startswith('decoder'):
            continue
        # 去除 'encoder.' 前缀（如果有）
        new_key = key.replace('encoder.', '')
        encoder_state_dict[new_key] = value
    
    # 加载到模型
    msg = encoder.load_state_dict(encoder_state_dict, strict=False)
    print(f"✅ Encoder loaded successfully")
    print(f"   Missing keys: {len(msg.missing_keys)}")
    print(f"   Unexpected keys: {len(msg.unexpected_keys)}")
    
    encoder = encoder.to(device)
    encoder.eval()
    
    return encoder


class Stage2Model(nn.Module):
    """
    Stage-2 主模型
    
    架构:
        输入: [B, 4, 3, 224, 224]
        → Stage-1 Encoder (冻结前 20 层)
        → [B, 768]
        → Projection Head
        → [B, 128] (L2-normalized)
    """
    
    def __init__(
        self, 
        encoder, 
        freeze_blocks=20,
        projection_dim=128,
        use_discriminator=True
    ):
        """
        Args:
            encoder: Stage-1 预训练 encoder
            freeze_blocks: 冻结前 N 个 Transformer 块（总共 24 块）
            projection_dim: 投影维度（默认 128）
            use_discriminator: 是否使用域判别器
        """
        super().__init__()
        
        self.encoder = encoder
        self.freeze_blocks = freeze_blocks
        
        # 冻结 encoder 的部分层
        self.freeze_encoder_except_last_n_blocks(freeze_blocks)
        
        # Projection Head (768 → 128, L2-Norm)
        self.projection_head = ProjectionHead(
            input_dim=768,
            hidden_dim=256,
            output_dim=projection_dim
        )
        
        # Domain Discriminator (可选)
        if use_discriminator:
            self.discriminator = DomainDiscriminator(
                input_dim=projection_dim,
                num_sensors=3
            )
        else:
            self.discriminator = None
        
        print(f"Stage2Model initialized:")
        print(f"  - Frozen blocks: {freeze_blocks} / 24")
        print(f"  - Trainable encoder blocks: {24 - freeze_blocks}")
        print(f"  - Projection dim: {projection_dim}")
        print(f"  - Use discriminator: {use_discriminator}")
    
    def freeze_encoder_except_last_n_blocks(self, freeze_blocks):
        """
        冻结 encoder 的前 N 层
        
        Args:
            freeze_blocks: 冻结的块数（从头开始计数）
        """
        total_blocks = len(self.encoder.blocks)
        trainable_blocks = total_blocks - freeze_blocks
        
        print(f"\nFreezing encoder layers...")
        
        # 1. 冻结 patch_embed
        for param in self.encoder.patch_embed.parameters():
            param.requires_grad = False
        print(f"  ✅ Frozen: patch_embed")
        
        # 2. 冻结 pos_embed
        if hasattr(self.encoder, 'pos_embed'):
            self.encoder.pos_embed.requires_grad = False
            print(f"  ✅ Frozen: pos_embed")
        
        # 3. 冻结 cls_token
        if hasattr(self.encoder, 'cls_token'):
            self.encoder.cls_token.requires_grad = False
            print(f"  ✅ Frozen: cls_token")
        
        # 4. 冻结前 N 个 Transformer 块
        for i, block in enumerate(self.encoder.blocks):
            if i < freeze_blocks:
                for param in block.parameters():
                    param.requires_grad = False
        
        print(f"  ✅ Frozen: blocks 0-{freeze_blocks-1}")
        print(f"  🔓 Trainable: blocks {freeze_blocks}-{total_blocks-1}")
        
        # 5. 统计可训练参数
        trainable_params = sum(
            p.numel() for p in self.encoder.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in self.encoder.parameters())
        
        print(f"\nEncoder parameters:")
        print(f"  Total: {total_params:,}")
        print(f"  Trainable: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    def forward(self, x, return_encoder_output=False):
        """
        前向传播
        
        Args:
            x: [B, 4, 3, 224, 224] 输入图像序列
            return_encoder_output: 是否返回 encoder 的原始输出
        
        Returns:
            z: [B, 128] L2-normalized 表征
            (可选) h: [B, 768] encoder 原始输出
        """
        # Stage-1 Encoder
        h = self.encoder(x, mask_ratio=0.0)  # [B, 768]
        
        # Projection Head
        z = self.projection_head(h)  # [B, 128], L2-normalized
        
        if return_encoder_output:
            return z, h
        else:
            return z
    
    def get_trainable_params(self):
        """
        获取可训练参数列表（用于优化器）
        
        Returns:
            param_groups: [
                {'params': encoder_params, 'lr': lr_encoder},
                {'params': projection_params, 'lr': lr_projection},
                {'params': discriminator_params, 'lr': lr_discriminator}
            ]
        """
        # Encoder 可训练参数
        encoder_params = [
            p for p in self.encoder.parameters() if p.requires_grad
        ]
        
        # Projection Head 参数
        projection_params = list(self.projection_head.parameters())
        
        # Discriminator 参数
        discriminator_params = []
        if self.discriminator is not None:
            discriminator_params = list(self.discriminator.parameters())
        
        return {
            'encoder': encoder_params,
            'projection': projection_params,
            'discriminator': discriminator_params
        }
```

---

### **Task 1.3：实现 Projection Head（1 小时）**

**创建文件：** `model/projection_head.py`

```python
"""
model/projection_head.py
Projection Head: 768-d → 128-d (L2-normalized)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """
    将 Stage-1 的 768-d 表征投影到 128-d 对比空间
    
    架构:
        input: [B, 768]
        → Linear(768, 256)
        → BatchNorm1d(256)
        → ReLU
        → Linear(256, 128)
        → L2 Normalize
        → output: [B, 128]
    """
    
    def __init__(self, input_dim=768, hidden_dim=256, output_dim=128):
        """
        Args:
            input_dim: 输入维度（Stage-1 encoder 输出）
            hidden_dim: 隐藏层维度
            output_dim: 输出维度（对比学习空间）
        """
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """Xavier 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, h):
        """
        Args:
            h: [B, input_dim] encoder 输出
        
        Returns:
            z: [B, output_dim] L2-normalized 表征
        """
        z = self.net(h)  # [B, output_dim]
        z = F.normalize(z, dim=1, p=2)  # L2 归一化
        return z
```

---

### **Task 1.4：实现 Domain Discriminator（1 小时）**

**创建文件：** `model/discriminator.py`

```python
"""
model/discriminator.py
Domain Discriminator: 尝试从表征预测传感器类型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DomainDiscriminator(nn.Module):
    """
    域判别器：从表征预测传感器类型
    
    架构:
        input: [B, 128] (表征)
        → Linear(128, 64)
        → ReLU
        → Dropout(0.1)
        → Linear(64, num_sensors)
        → LogSoftmax
        → output: [B, num_sensors] (log probabilities)
    
    目标：
        - InfoMax-Share Loss 会最小化判别器的准确率
        - 使表征分布接近均匀分布（无法预测传感器类型）
    """
    
    def __init__(self, input_dim=128, hidden_dim=64, num_sensors=3, dropout=0.1):
        """
        Args:
            input_dim: 输入维度（projection head 输出）
            hidden_dim: 隐藏层维度
            num_sensors: 传感器数量（GelSight, DIGIT, DuraGel）
            dropout: Dropout 概率（防止过拟合）
        """
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_sensors)
        )
        
        self.num_sensors = num_sensors
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """Xavier 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, z):
        """
        Args:
            z: [B, input_dim] L2-normalized 表征
        
        Returns:
            log_probs: [B, num_sensors] log probabilities
        """
        logits = self.net(z)  # [B, num_sensors]
        log_probs = F.log_softmax(logits, dim=1)
        return log_probs
    
    def predict(self, z):
        """
        预测传感器类型（用于评估）
        
        Args:
            z: [B, input_dim] 表征
        
        Returns:
            pred: [B] 预测的传感器索引
            probs: [B, num_sensors] 概率分布
        """
        log_probs = self.forward(z)
        probs = torch.exp(log_probs)
        pred = torch.argmax(probs, dim=1)
        return pred, probs
```

---

### **Task 1.5：编写模型测试脚本（1-2 小时）**

**创建文件：** `scripts/test_stage2_model.py`

```python
"""
scripts/test_stage2_model.py
测试 Stage-2 模型的各个组件
"""

import torch
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.stage2_model import load_stage1_encoder, Stage2Model
from model.projection_head import ProjectionHead
from model.discriminator import DomainDiscriminator


def test_encoder_loading():
    """测试 Stage-1 Encoder 加载"""
    print("=" * 60)
    print("Test 1: Stage-1 Encoder Loading")
    print("=" * 60)
    
    checkpoint_path = '/data/tactile_datasets/S1_checkpoints/joint_balanced_0.7_0.3/best.pth'
    
    try:
        encoder = load_stage1_encoder(checkpoint_path, device='cpu')
        
        # 统计参数量
        total_params = sum(p.numel() for p in encoder.parameters())
        print(f"\n✅ Encoder loaded successfully")
        print(f"   Total parameters: {total_params:,}")
        
        # 测试前向传播
        x = torch.randn(2, 4, 3, 224, 224)
        with torch.no_grad():
            h = encoder(x, mask_ratio=0.0)
        
        print(f"   Input shape: {x.shape}")
        print(f"   Output shape: {h.shape}")
        assert h.shape == (2, 768), f"Expected shape (2, 768), got {h.shape}"
        print(f"   ✅ Forward pass successful")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_projection_head():
    """测试 Projection Head"""
    print("\n" + "=" * 60)
    print("Test 2: Projection Head")
    print("=" * 60)
    
    try:
        projection = ProjectionHead(input_dim=768, hidden_dim=256, output_dim=128)
        
        # 统计参数量
        total_params = sum(p.numel() for p in projection.parameters())
        print(f"✅ Projection Head created")
        print(f"   Total parameters: {total_params:,}")
        
        # 测试前向传播
        h = torch.randn(4, 768)
        z = projection(h)
        
        print(f"   Input shape: {h.shape}")
        print(f"   Output shape: {z.shape}")
        assert z.shape == (4, 128), f"Expected shape (4, 128), got {z.shape}"
        
        # 验证 L2 归一化
        norms = torch.norm(z, dim=1, p=2)
        print(f"   L2 norms: {norms}")
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), \
            "Output should be L2-normalized"
        print(f"   ✅ L2 normalization verified")
        
        # 测试梯度流
        z.sum().backward()
        assert projection.net[0].weight.grad is not None, "Gradient should flow"
        print(f"   ✅ Gradient flow verified")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_discriminator():
    """测试 Domain Discriminator"""
    print("\n" + "=" * 60)
    print("Test 3: Domain Discriminator")
    print("=" * 60)
    
    try:
        discriminator = DomainDiscriminator(
            input_dim=128, 
            hidden_dim=64, 
            num_sensors=3
        )
        
        # 统计参数量
        total_params = sum(p.numel() for p in discriminator.parameters())
        print(f"✅ Domain Discriminator created")
        print(f"   Total parameters: {total_params:,}")
        
        # 测试前向传播
        z = torch.randn(8, 128)
        z = torch.nn.functional.normalize(z, dim=1, p=2)  # L2 归一化
        
        log_probs = discriminator(z)
        
        print(f"   Input shape: {z.shape}")
        print(f"   Output shape: {log_probs.shape}")
        assert log_probs.shape == (8, 3), f"Expected shape (8, 3), got {log_probs.shape}"
        
        # 验证 log_softmax
        probs = torch.exp(log_probs)
        prob_sums = probs.sum(dim=1)
        print(f"   Probability sums: {prob_sums}")
        assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5), \
            "Probabilities should sum to 1"
        print(f"   ✅ Log-softmax verified")
        
        # 测试 predict 方法
        pred, probs = discriminator.predict(z)
        print(f"   Predictions: {pred}")
        print(f"   Probabilities shape: {probs.shape}")
        assert pred.shape == (8,), f"Expected shape (8,), got {pred.shape}"
        print(f"   ✅ Predict method verified")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_stage2_model():
    """测试完整的 Stage2Model"""
    print("\n" + "=" * 60)
    print("Test 4: Complete Stage2Model")
    print("=" * 60)
    
    checkpoint_path = '/data/tactile_datasets/S1_checkpoints/joint_balanced_0.7_0.3/best.pth'
    
    try:
        # 加载 encoder
        encoder = load_stage1_encoder(checkpoint_path, device='cpu')
        
        # 创建 Stage2Model
        model = Stage2Model(
            encoder=encoder,
            freeze_blocks=20,
            projection_dim=128,
            use_discriminator=True
        )
        
        # 统计参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\n✅ Stage2Model created")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
        
        # 测试前向传播
        x = torch.randn(2, 4, 3, 224, 224)
        with torch.no_grad():
            z = model(x)
        
        print(f"\n   Input shape: {x.shape}")
        print(f"   Output shape: {z.shape}")
        assert z.shape == (2, 128), f"Expected shape (2, 128), got {z.shape}"
        
        # 验证 L2 归一化
        norms = torch.norm(z, dim=1, p=2)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        print(f"   ✅ L2 normalization verified")
        
        # 测试 return_encoder_output
        with torch.no_grad():
            z, h = model(x, return_encoder_output=True)
        print(f"   Encoder output shape: {h.shape}")
        assert h.shape == (2, 768), f"Expected shape (2, 768), got {h.shape}"
        print(f"   ✅ return_encoder_output verified")
        
        # 测试可训练参数获取
        param_groups = model.get_trainable_params()
        print(f"\n   Trainable parameter groups:")
        print(f"     - Encoder: {sum(p.numel() for p in param_groups['encoder']):,}")
        print(f"     - Projection: {sum(p.numel() for p in param_groups['projection']):,}")
        print(f"     - Discriminator: {sum(p.numel() for p in param_groups['discriminator']):,}")
        
        return True
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "🚀" * 30)
    print("Stage-2 Model Component Tests")
    print("🚀" * 30 + "\n")
    
    results = {}
    
    # Test 1: Encoder Loading
    results['encoder'] = test_encoder_loading()
    
    # Test 2: Projection Head
    results['projection'] = test_projection_head()
    
    # Test 3: Discriminator
    results['discriminator'] = test_discriminator()
    
    # Test 4: Complete Model
    results['complete_model'] = test_stage2_model()
    
    # 总结
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:20s}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 All tests passed! Ready to proceed to Day 2.")
    else:
        print("\n❌ Some tests failed. Please fix the issues before proceeding.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
```

---

### **Task 1.6：运行测试并验证（30 分钟）**

**执行测试：**

```bash
cd /home/shipeng/PhysioTouch

# 确保在正确的环境中
conda activate physiotouch

# 运行测试
python scripts/test_stage2_model.py
```

**预期输出：**
```
🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀
Stage-2 Model Component Tests
🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀

============================================================
Test 1: Stage-1 Encoder Loading
============================================================
Loading Stage-1 checkpoint from: /data/tactile_datasets/S1_checkpoints/joint_balanced_0.7_0.3/best.pth
✅ Encoder loaded successfully
   Missing keys: 0
   Unexpected keys: 0

✅ Encoder loaded successfully
   Total parameters: 86,000,000
   Input shape: torch.Size([2, 4, 3, 224, 224])
   Output shape: torch.Size([2, 768])
   ✅ Forward pass successful

============================================================
Test 2: Projection Head
============================================================
✅ Projection Head created
   Total parameters: 229,504
   Input shape: torch.Size([4, 768])
   Output shape: torch.Size([4, 128])
   L2 norms: tensor([1.0000, 1.0000, 1.0000, 1.0000])
   ✅ L2 normalization verified
   ✅ Gradient flow verified

============================================================
Test 3: Domain Discriminator
============================================================
✅ Domain Discriminator created
   Total parameters: 8,387
   Input shape: torch.Size([8, 128])
   Output shape: torch.Size([8, 3])
   Probability sums: tensor([1., 1., 1., 1., 1., 1., 1., 1.])
   ✅ Log-softmax verified
   Predictions: tensor([0, 2, 1, 0, 2, 1, 0, 1])
   Probabilities shape: torch.Size([8, 3])
   ✅ Predict method verified

============================================================
Test 4: Complete Stage2Model
============================================================
[... Freezing information ...]

✅ Stage2Model created
   Total parameters: 86,237,891
   Trainable parameters: 4,237,891 (4.9%)

   Input shape: torch.Size([2, 4, 3, 224, 224])
   Output shape: torch.Size([2, 128])
   ✅ L2 normalization verified
   Encoder output shape: torch.Size([2, 768])
   ✅ return_encoder_output verified

   Trainable parameter groups:
     - Encoder: 4,000,000
     - Projection: 229,504
     - Discriminator: 8,387

============================================================
Test Summary
============================================================
encoder             : ✅ PASSED
projection          : ✅ PASSED
discriminator       : ✅ PASSED
complete_model      : ✅ PASSED

🎉 All tests passed! Ready to proceed to Day 2.
```

---

### **⏰ Day 1 检查点**

**验收清单：**
```bash
✅ 模型目录结构创建完成
✅ Stage-1 Encoder 成功加载
✅ 选择性冻结功能正常（前 20 层冻结，后 4 层可训练）
✅ Projection Head 实现并测试通过
✅ Domain Discriminator 实现并测试通过
✅ Stage2Model 集成测试通过
✅ 所有组件的前向传播正常
✅ L2 归一化验证通过
✅ 梯度流验证通过
```

**关键指标：**
- Encoder 参数量: ~86M
- 可训练参数: ~4.2M (4.9%)
- Projection Head 参数: ~230K
- Discriminator 参数: ~8K

---

## 🎯 Day 2：损失函数实现（6-8 小时）

### **阶段目标**

✅ 实现 Multi-Positive InfoNCE Loss  
✅ 实现 InfoMax-Share Loss (Uniform KL)  
✅ 单元测试验证损失函数正确性  
✅ 梯度检查无 NaN/Inf

---

### **Task 2.1：实现 Multi-Positive InfoNCE Loss（3-4 小时）**

**创建文件：** `losses/multi_positive_infonce.py`

```python
"""
losses/multi_positive_infonce.py
Multi-Positive InfoNCE Loss - 跨传感器对齐损失

理论基础:
    I(Z_a; Z_b) ≥ E[log(p(z_b|z_a) / p(z_b))]
    
    对于 3 个传感器，每个样本有 2 个正样本
"""

import torch
import torch.nn.functional as F


def multi_positive_infonce_loss(
    z_dict,
    temperature=0.07,
    use_semi_hard_negatives=True,
    similarity_window=(0.2, 0.8),
    eps=1e-8
):
    """
    Multi-Positive InfoNCE Loss
    
    Args:
        z_dict: Dict[str, Tensor]
            键: 'gelsight', 'digit', 'duragel'
            值: [batch_size, 128] L2-normalized 表征
        temperature: float
            温度参数（默认 0.07）
        use_semi_hard_negatives: bool
            是否使用半难负样本过滤
        similarity_window: tuple
            半难负样本的相似度窗口 (min, max)
        eps: float
            数值稳定性常数
    
    Returns:
        loss: Tensor (scalar)
            Multi-Positive InfoNCE 损失
    
    示例:
        >>> z_dict = {
        ...     'gelsight': torch.randn(8, 128),
        ...     'digit': torch.randn(8, 128),
        ...     'duragel': torch.randn(8, 128)
        ... }
        >>> # L2 归一化
        >>> for k in z_dict:
        ...     z_dict[k] = F.normalize(z_dict[k], dim=1, p=2)
        >>> loss = multi_positive_infonce_loss(z_dict, temperature=0.07)
        >>> print(loss)  # 预期: 0.5-2.0
    """
    sensors = ['gelsight', 'digit', 'duragel']
    batch_size = z_dict['gelsight'].shape[0]
    device = z_dict['gelsight'].device
    
    # 验证输入
    for sensor in sensors:
        assert sensor in z_dict, f"Missing sensor: {sensor}"
        assert z_dict[sensor].shape == (batch_size, 128), \
            f"Expected shape ({batch_size}, 128), got {z_dict[sensor].shape}"
    
    # 拼接所有传感器的表征 [3B, 128]
    z_all = torch.cat([z_dict[s] for s in sensors], dim=0)
    
    total_loss = 0.0
    num_pairs = 0
    
    # 对每个传感器作为 anchor
    for anchor_idx, anchor_sensor in enumerate(sensors):
        z_anchor = z_dict[anchor_sensor]  # [B, 128]
        
        # 计算相似度矩阵 [B, 3B]
        sim_matrix = torch.matmul(z_anchor, z_all.T) / temperature
        
        # ========================================
        # 构建正样本掩码
        # ========================================
        positive_mask = torch.zeros(batch_size, 3 * batch_size, 
                                   dtype=torch.bool, device=device)
        
        for pos_idx, pos_sensor in enumerate(sensors):
            if pos_sensor != anchor_sensor:
                # 同一 batch index 的其他传感器是正样本
                start = pos_idx * batch_size
                for i in range(batch_size):
                    positive_mask[i, start + i] = True
        
        # ========================================
        # 构建负样本掩码
        # ========================================
        negative_mask = torch.ones(batch_size, 3 * batch_size, 
                                   dtype=torch.bool, device=device)
        
        # 排除自己（对角线）
        for i in range(batch_size):
            negative_mask[i, anchor_idx * batch_size + i] = False
        
        # 排除正样本
        negative_mask = negative_mask & (~positive_mask)
        
        # ========================================
        # 半难负样本过滤（可选）
        # ========================================
        if use_semi_hard_negatives:
            # 计算未缩放的相似度
            sim_values = torch.matmul(z_anchor, z_all.T)
            
            # 选择相似度在 [0.2, 0.8] 范围内的负样本
            hard_mask = (sim_values >= similarity_window[0]) & \
                       (sim_values <= similarity_window[1])
            
            # 更新负样本掩码
            negative_mask = negative_mask & hard_mask
        
        # ========================================
        # 计算 InfoNCE 损失
        # ========================================
        # 正样本项: sum(exp(sim_pos))
        positive_sim = torch.exp(sim_matrix) * positive_mask
        numerator = positive_sim.sum(dim=1)  # [B]
        
        # 负样本项: sum(exp(sim_neg))
        negative_sim = torch.exp(sim_matrix) * negative_mask
        
        # 分母: numerator + sum(exp(sim_neg))
        denominator = numerator + negative_sim.sum(dim=1)
        
        # 损失: -log(numerator / denominator)
        loss = -torch.log(numerator / (denominator + eps))
        
        total_loss += loss.mean()
        num_pairs += 1
    
    # 平均所有 anchor
    return total_loss / num_pairs


def compute_similarity_statistics(z_dict):
    """
    计算相似度统计（用于监控）
    
    Args:
        z_dict: Dict[str, Tensor]
            {'gelsight': [B, 128], 'digit': [B, 128], 'duragel': [B, 128]}
    
    Returns:
        stats: Dict[str, float]
            {
                'same_contact_sim_mean': 同接触点平均相似度,
                'same_contact_sim_std': 同接触点相似度标准差,
                'diff_contact_sim_mean': 不同接触点平均相似度,
                'diff_contact_sim_std': 不同接触点相似度标准差
            }
    """
    sensors = ['gelsight', 'digit', 'duragel']
    batch_size = z_dict['gelsight'].shape[0]
    
    # 同接触点相似度（正样本）
    same_contact_sims = []
    for i, s1 in enumerate(sensors):
        for s2 in sensors[i+1:]:
            sim = (z_dict[s1] * z_dict[s2]).sum(dim=1)  # [B]
            same_contact_sims.append(sim)
    
    same_contact_sims = torch.cat(same_contact_sims)
    
    # 不同接触点相似度（负样本）
    diff_contact_sims = []
    for s in sensors:
        z = z_dict[s]  # [B, 128]
        # 计算 batch 内不同样本的相似度
        sim_matrix = torch.matmul(z, z.T)  # [B, B]
        # 提取非对角线元素
        mask = ~torch.eye(batch_size, dtype=torch.bool, device=z.device)
        diff_sims = sim_matrix[mask]
        diff_contact_sims.append(diff_sims)
    
    diff_contact_sims = torch.cat(diff_contact_sims)
    
    stats = {
        'same_contact_sim_mean': same_contact_sims.mean().item(),
        'same_contact_sim_std': same_contact_sims.std().item(),
        'diff_contact_sim_mean': diff_contact_sims.mean().item(),
        'diff_contact_sim_std': diff_contact_sims.std().item(),
    }
    
    return stats
```

---

### **Task 2.2：实现 InfoMax-Share Loss（1-2 小时）**

**创建文件：** `losses/infomax_share.py`

```python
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
    
    Returns:
        std: float
            表征的平均标准差（健康范围: > 0.1）
    """
    all_z = torch.cat([z for z in z_dict.values()], dim=0)
    std = all_z.std(dim=0).mean().item()
    return std
```

---

### **Task 2.3：编写损失函数测试脚本（2 小时）**

**创建文件：** `scripts/test_stage2_losses.py`

```python
"""
scripts/test_stage2_losses.py
测试 Stage-2 损失函数
"""

import torch
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    print("=" * 60)
    print("Test 1: Multi-Positive InfoNCE Loss")
    print("=" * 60)
    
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
        
        print(f"✅ Created test data (batch_size={batch_size})")
        
        # 计算损失（不使用半难负样本）
        loss_all_neg = multi_positive_infonce_loss(
            z_dict, 
            temperature=0.07,
            use_semi_hard_negatives=False
        )
        print(f"   Loss (all negatives): {loss_all_neg.item():.4f}")
        assert 0 < loss_all_neg.item() < 10, "Loss should be in reasonable range"
        
        # 计算损失（使用半难负样本）
        loss_semi_hard = multi_positive_infonce_loss(
            z_dict,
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
    print("\n" + "=" * 60)
    print("Test 2: InfoMax-Share Loss")
    print("=" * 60)
    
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
    print("\n" + "=" * 60)
    print("Test 3: Combined Loss (L_mp + λ_im * L_im)")
    print("=" * 60)
    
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
    print("\n" + "=" * 60)
    print("Test 4: Loss Function Behavior")
    print("=" * 60)
    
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
    print("\n" + "🚀" * 30)
    print("Stage-2 Loss Function Tests")
    print("🚀" * 30 + "\n")
    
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
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:30s}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 All tests passed! Ready to proceed to Day 3.")
    else:
        print("\n❌ Some tests failed. Please fix the issues before proceeding.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
```

---

### **Task 2.4：运行损失函数测试（30 分钟）**

**执行测试：**
```bash
cd /home/shipeng/PhysioTouch
conda activate physiotouch

python scripts/test_stage2_losses.py
```

---

### **⏰ Day 2 检查点**

**验收清单：**
```bash
✅ Multi-Positive InfoNCE Loss 实现完成
✅ InfoMax-Share Loss 实现完成
✅ 单元测试全部通过
✅ 梯度计算无 NaN/Inf
✅ 损失函数行为符合预期（对齐→低损失，随机→高损失）
✅ 监控指标函数实现完成
```

---

## 🎯 Day 3-5：训练引擎与集成测试

（由于篇幅限制，详细内容见下一部分）

**核心任务：**
- Day 3: 实现 `Stage2_engine.py`（训练/验证循环）
- Day 4: 实现 `Stage2_main.py`（主脚本，参数解析，Wandb 集成）
- Day 5: 完整集成测试（模型 + DataLoader + 损失函数）

---

## 📊 Week 2 完成标准

### **必须通过的测试：**

```bash
✅ scripts/test_stage2_model.py       # 模型组件测试
✅ scripts/test_stage2_losses.py      # 损失函数测试
✅ scripts/test_stage2_integration.py # 集成测试（端到端）
```

### **集成测试验收标准：**

1. **数据加载正常**
   - DataLoader 能正确加载配对数据
   - Batch shape: `{'gelsight': [B,4,3,224,224], ...}`

2. **模型前向传播正常**
   - 输入 → Stage2Model → 输出 [B, 128]
   - L2 归一化验证通过

3. **损失计算正常**
   - `loss_mp` 在合理范围 (0.5-2.0)
   - `loss_im` 在合理范围 (0.1-0.5)
   - 组合损失可以反向传播

4. **梯度流正常**
   - Encoder 后 4 层有梯度
   - Projection Head 有梯度
   - Discriminator 有梯度
   - 无 NaN/Inf

5. **训练循环可运行**
   - 能完成 1 个 epoch 的训练
   - 能保存 checkpoint
   - Wandb 日志正常（如果启用）

---

## 📝 Day 3-5 详细实施计划

### **Day 3: 训练引擎实现（8-10 小时）**

**创建文件：** `Stage2_engine.py`

**核心功能：**
1. `train_one_epoch()`: 单个 epoch 的训练循环
2. `validate()`: 验证集评估
3. `save_checkpoint()`: 保存模型权重
4. `load_checkpoint()`: 加载模型权重

**关键实现要点：**
- 多传感器数据加载和前向传播
- 损失计算和反向传播
- 梯度裁剪（max_norm=1.0）
- 学习率调度
- 监控指标记录

---

### **Day 4: 主训练脚本实现（6-8 小时）**

**创建文件：** `Stage2_main.py`

**核心功能：**
1. 参数解析（argparse）
2. 模型初始化
3. 优化器和学习率调度器
4. Wandb 初始化
5. 训练循环调用

**支持的训练阶段：**
- `--stage 2a`: 对齐预热（λ_im = 0）
- `--stage 2b`: 去域优化（λ_im: 0.05→0.2）
- `--stage 2c`: Group-DRO（可选）

---

### **Day 5: 集成测试（6-8 小时）**

**创建文件：** `scripts/test_stage2_integration.py`

**测试场景：**
1. 端到端测试（数据→模型→损失→梯度）
2. 小规模训练测试（2 个 epoch）
3. Checkpoint 保存和加载测试
4. GPU/多GPU 测试

---

## 🎯 Week 2 总结

### **交付物清单：**

```
✅ model/stage2_model.py          # Stage-2 主模型
✅ model/projection_head.py       # Projection Head
✅ model/discriminator.py         # Domain Discriminator
✅ losses/multi_positive_infonce.py  # Multi-Positive InfoNCE
✅ losses/infomax_share.py        # InfoMax-Share Loss
✅ Stage2_engine.py               # 训练引擎
✅ Stage2_main.py                 # 主训练脚本
✅ scripts/test_stage2_model.py   # 模型测试
✅ scripts/test_stage2_losses.py  # 损失测试
✅ scripts/test_stage2_integration.py  # 集成测试
```

### **验收标准：**

| 验收项 | 标准 | 状态 |
|--------|------|------|
| Stage-1 Encoder 加载 | 成功加载，前向传播正常 | ⏸️ 待测试 |
| 选择性冻结 | 前 20 层冻结，后 4 层可训练 | ⏸️ 待测试 |
| Projection Head | 768→128，L2归一化 | ⏸️ 待测试 |
| Domain Discriminator | 128→3，输出 log_softmax | ⏸️ 待测试 |
| Multi-Positive InfoNCE | 损失合理，梯度正常 | ⏸️ 待测试 |
| InfoMax-Share | 损失合理，梯度正常 | ⏸️ 待测试 |
| 训练引擎 | 能完成 1 个 epoch | ⏸️ 待实现 |
| 集成测试 | 端到端流程通过 | ⏸️ 待测试 |

### **下一步：Week 3 Stage-2a 训练**

完成 Week 2 后，即可开始 Stage-2a 对齐预热训练（30 epochs, 2-3 天）

---

## 📞 常见问题与解决方案

### **Q1: Stage-1 checkpoint 加载失败？**

**症状：** `KeyError` 或 `RuntimeError: size mismatch`

**解决方案：**
```python
# 检查 checkpoint 结构
checkpoint = torch.load(checkpoint_path)
print(checkpoint.keys())  # 查看顶层键

# 如果是 DataParallel 保存的，需要去除 'module.' 前缀
state_dict = checkpoint['model']
new_state_dict = {}
for k, v in state_dict.items():
    name = k.replace('module.', '')
    new_state_dict[name] = v
```

---

### **Q2: 损失值异常（NaN/Inf）？**

**诊断步骤：**
```python
# 1. 检查输入数据
assert torch.isfinite(z_dict['gelsight']).all()

# 2. 检查 L2 归一化
norms = torch.norm(z_dict['gelsight'], dim=1, p=2)
assert torch.allclose(norms, torch.ones_like(norms))

# 3. 降低学习率
optimizer = torch.optim.AdamW(params, lr=1e-5)  # 从小开始

# 4. 添加梯度裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

### **Q3: 训练速度慢？**

**优化方案：**
```python
# 1. 增加 num_workers
train_loader = DataLoader(..., num_workers=8, pin_memory=True)

# 2. 使用混合精度训练
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

with autocast():
    loss = compute_loss(...)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()

# 3. 增加 batch_size
# GPU 内存允许的话，增大 batch_size 提升效率
```

---

## 🎉 完成标志

当以下所有测试通过时，Week 2 完成：

```bash
cd /home/shipeng/PhysioTouch

# 运行所有测试
python scripts/test_stage2_model.py        # ✅ PASSED
python scripts/test_stage2_losses.py       # ✅ PASSED
python scripts/test_stage2_integration.py  # ✅ PASSED

# 尝试运行一个小规模训练
python Stage2_main.py \
    --stage 2a \
    --epochs 2 \
    --batch_size 8 \
    --debug_mode  # ✅ 成功完成 2 个 epoch
```

**恭喜！您已完成 Week 2，可以开始 Stage-2a 训练了！** 🚀

---

**文档状态：** ✅ 完整  
**最后更新：** 2025-11-01  
**版本：** v1.0

