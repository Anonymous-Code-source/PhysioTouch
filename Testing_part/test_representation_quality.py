#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-2b Phase-1 模型表征质量测试
功能：
1. 提取模型表征
2. t-SNE/UMAP 可视化
3. 分析同一触摸在不同传感器下是否聚在一起
4. 分析不同触摸是否分开
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm
import pickle

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.stage2_model import load_stage1_encoder, Stage2Model
from dataloader.build_dataloaders import build_stage2_dataloader
import util.misc as misc


class RepresentationExtractor:
    """表征提取器"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def extract(self, dataloader, max_samples=None):
        """
        提取表征
        
        Returns:
            representations: (N, D) 表征向量
            contact_ids: (N,) 触摸ID
            sensor_types: (N,) 传感器类型 (0=GelSight, 1=DIGIT, 2=DuraGel)
            group_labels: (N,) 数据组标签 (0=Fine, 1=Indoor, 2=Outdoor)
        """
        all_representations = []
        all_contact_ids = []
        all_sensor_types = []
        all_group_labels = []
        
        total_samples = 0
        
        for batch in tqdm(dataloader, desc="Extracting representations"):
            # 获取所有传感器的图像
            img_gelsight = batch['gelsight'].to(self.device)
            img_digit = batch['digit'].to(self.device)
            img_duragel = batch['duragel'].to(self.device)
            # 使用 object name 作为 contact_id
            contact_id = np.array([obj for obj in batch['object']])
            group_label = batch['group_label'].cpu().numpy()
            
            # 提取表征
            # Stage-1 期望 3 帧，从 [B, 4, 3, 224, 224] 切片为 [B, 3, 3, 224, 224]
            z_gelsight = self.model(img_gelsight[:, :3, :, :, :], sensor_type=None)
            z_digit = self.model(img_digit[:, :3, :, :, :], sensor_type=None)
            z_duragel = self.model(img_duragel[:, :3, :, :, :], sensor_type=None)
            
            # 保存
            batch_size = img_gelsight.shape[0]
            all_representations.append(z_gelsight.cpu().numpy())
            all_representations.append(z_digit.cpu().numpy())
            all_representations.append(z_duragel.cpu().numpy())
            
            all_contact_ids.extend([contact_id] * 3)
            all_sensor_types.extend([
                np.zeros(batch_size, dtype=int),  # GelSight
                np.ones(batch_size, dtype=int),   # DIGIT
                np.full(batch_size, 2, dtype=int) # DuraGel
            ])
            all_group_labels.extend([group_label] * 3)
            
            total_samples += batch_size
            if max_samples and total_samples >= max_samples:
                break
        
        representations = np.concatenate(all_representations, axis=0)
        contact_ids = np.concatenate(all_contact_ids, axis=0)
        sensor_types = np.concatenate(all_sensor_types, axis=0)
        group_labels = np.concatenate(all_group_labels, axis=0)
        
        return representations, contact_ids, sensor_types, group_labels


def visualize_tsne(representations, contact_ids, sensor_types, group_labels, output_dir):
    """使用 t-SNE 可视化表征空间"""
    print("\n" + "="*70)
    print("🎨 Running t-SNE visualization...")
    print("="*70)
    
    # 运行 t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    embeddings_2d = tsne.fit_transform(representations)
    
    # 准备数据
    sensor_names = ['GelSight', 'DIGIT', 'DuraGel']
    group_names = ['Fine', 'Indoor', 'Outdoor']
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(20, 18))
    
    # ========================================================================
    # 图1: 按传感器类型着色
    # ========================================================================
    ax = axes[0, 0]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    for sensor_id, sensor_name, color in zip([0, 1, 2], sensor_names, colors):
        mask = sensor_types == sensor_id
        ax.scatter(
            embeddings_2d[mask, 0], 
            embeddings_2d[mask, 1],
            c=color, 
            label=sensor_name,
            alpha=0.6, 
            s=20,
            edgecolors='white',
            linewidth=0.5
        )
    ax.set_title('Representation Space by Sensor Type', fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=12, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图2: 按数据组着色
    # ========================================================================
    ax = axes[0, 1]
    colors = ['#FFD93D', '#6BCB77', '#4D96FF']
    for group_id, group_name, color in zip([0, 1, 2], group_names, colors):
        mask = group_labels == group_id
        ax.scatter(
            embeddings_2d[mask, 0], 
            embeddings_2d[mask, 1],
            c=color, 
            label=group_name,
            alpha=0.6, 
            s=20,
            edgecolors='white',
            linewidth=0.5
        )
    ax.set_title('Representation Space by Data Group', fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=12, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图3: 按触摸ID着色（采样部分）
    # ========================================================================
    ax = axes[1, 0]
    unique_contacts = np.unique(contact_ids)
    n_sample_contacts = min(30, len(unique_contacts))  # 最多显示30个触摸
    sampled_contacts = np.random.choice(unique_contacts, n_sample_contacts, replace=False)
    
    cmap = plt.cm.get_cmap('tab20')
    for i, contact_id in enumerate(sampled_contacts):
        mask = contact_ids == contact_id
        ax.scatter(
            embeddings_2d[mask, 0], 
            embeddings_2d[mask, 1],
            c=[cmap(i % 20)],
            label=f'Contact {contact_id}' if i < 10 else None,  # 只显示前10个图例
            alpha=0.7, 
            s=50,
            edgecolors='black',
            linewidth=1
        )
    ax.set_title(f'Representation Space by Contact ID (sampled {n_sample_contacts})', 
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    if n_sample_contacts <= 10:
        ax.legend(fontsize=10, loc='best', framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图4: 高亮显示3个触摸的跨传感器聚类
    # ========================================================================
    ax = axes[1, 1]
    # 背景：所有点（灰色）
    ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
               c='lightgray', alpha=0.3, s=10)
    
    # 高亮3个触摸
    highlight_contacts = np.random.choice(unique_contacts, min(3, len(unique_contacts)), replace=False)
    colors_highlight = ['#FF6B6B', '#4ECDC4', '#FFD93D']
    
    for i, contact_id in enumerate(highlight_contacts):
        mask = contact_ids == contact_id
        
        # 为每个传感器绘制不同的标记
        for sensor_id, marker in zip([0, 1, 2], ['o', 's', '^']):
            sensor_mask = mask & (sensor_types == sensor_id)
            ax.scatter(
                embeddings_2d[sensor_mask, 0], 
                embeddings_2d[sensor_mask, 1],
                c=colors_highlight[i],
                marker=marker,
                label=f'Contact {contact_id} - {sensor_names[sensor_id]}',
                alpha=0.9, 
                s=100,
                edgecolors='black',
                linewidth=2
            )
    
    ax.set_title('Cross-Sensor Clustering (3 Contacts Highlighted)', 
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=9, loc='best', framealpha=0.95, ncol=1)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'tsne_visualization.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved t-SNE visualization to: {output_path}")
    plt.close()
    
    return embeddings_2d


def compute_clustering_metrics(representations, contact_ids, sensor_types):
    """计算聚类指标"""
    print("\n" + "="*70)
    print("📊 Computing clustering metrics...")
    print("="*70)
    
    from sklearn.metrics import silhouette_score
    from scipy.spatial.distance import pdist, squareform
    
    # 计算所有样本之间的距离
    distances = squareform(pdist(representations, metric='cosine'))
    
    # ========================================================================
    # 指标1: 同一触摸不同传感器的平均距离 vs 不同触摸的平均距离
    # ========================================================================
    same_contact_distances = []
    diff_contact_distances = []
    
    n_samples = len(contact_ids)
    for i in range(n_samples):
        for j in range(i+1, n_samples):
            if contact_ids[i] == contact_ids[j]:
                same_contact_distances.append(distances[i, j])
            else:
                diff_contact_distances.append(distances[i, j])
    
    avg_same_dist = np.mean(same_contact_distances)
    avg_diff_dist = np.mean(diff_contact_distances)
    
    print(f"\n📏 Distance Analysis:")
    print(f"   Average distance (same contact): {avg_same_dist:.4f}")
    print(f"   Average distance (diff contact): {avg_diff_dist:.4f}")
    print(f"   Ratio (diff/same): {avg_diff_dist/avg_same_dist:.4f}")
    print(f"   → Higher ratio = better separation")
    
    # ========================================================================
    # 指标2: Silhouette Score (按触摸ID聚类)
    # ========================================================================
    try:
        silhouette = silhouette_score(representations, contact_ids, metric='cosine')
        print(f"\n🎯 Silhouette Score (by contact_id): {silhouette:.4f}")
        print(f"   → Range: [-1, 1], higher is better")
        print(f"   → > 0.5: strong clustering")
        print(f"   → 0.2-0.5: moderate clustering")
        print(f"   → < 0.2: weak clustering")
    except Exception as e:
        print(f"⚠️  Could not compute silhouette score: {e}")
        silhouette = None
    
    # ========================================================================
    # 指标3: 同一触摸跨传感器的最近邻准确率
    # ========================================================================
    correct_nn = 0
    total_nn = 0
    
    for i in range(n_samples):
        # 找到最近邻（排除自己）
        dists = distances[i].copy()
        dists[i] = np.inf
        nearest_idx = np.argmin(dists)
        
        # 检查最近邻是否是同一个触摸
        if contact_ids[i] == contact_ids[nearest_idx]:
            correct_nn += 1
        total_nn += 1
    
    nn_accuracy = correct_nn / total_nn
    print(f"\n🎯 Nearest Neighbor Accuracy: {nn_accuracy:.2%}")
    print(f"   {correct_nn}/{total_nn} samples have same contact as nearest neighbor")
    
    metrics = {
        'avg_same_contact_dist': avg_same_dist,
        'avg_diff_contact_dist': avg_diff_dist,
        'distance_ratio': avg_diff_dist / avg_same_dist,
        'silhouette_score': silhouette,
        'nearest_neighbor_accuracy': nn_accuracy
    }
    
    return metrics


def analyze_sensor_invariance(representations, contact_ids, sensor_types):
    """分析传感器不变性"""
    print("\n" + "="*70)
    print("🔬 Analyzing sensor invariance...")
    print("="*70)
    
    sensor_names = ['GelSight', 'DIGIT', 'DuraGel']
    
    # 计算每个触摸在不同传感器下的表征相似度
    unique_contacts = np.unique(contact_ids)
    
    similarities = {
        'GelSight-DIGIT': [],
        'GelSight-DuraGel': [],
        'DIGIT-DuraGel': []
    }
    
    for contact in unique_contacts:
        mask = contact_ids == contact
        contact_representations = representations[mask]
        contact_sensors = sensor_types[mask]
        
        # 确保有所有三个传感器的数据
        if len(np.unique(contact_sensors)) < 3:
            continue
        
        # 获取每个传感器的表征
        repr_gelsight = contact_representations[contact_sensors == 0][0]
        repr_digit = contact_representations[contact_sensors == 1][0]
        repr_duragel = contact_representations[contact_sensors == 2][0]
        
        # 计算余弦相似度
        sim_gd = np.dot(repr_gelsight, repr_digit)
        sim_gdg = np.dot(repr_gelsight, repr_duragel)
        sim_ddg = np.dot(repr_digit, repr_duragel)
        
        similarities['GelSight-DIGIT'].append(sim_gd)
        similarities['GelSight-DuraGel'].append(sim_gdg)
        similarities['DIGIT-DuraGel'].append(sim_ddg)
    
    # 打印统计信息
    print(f"\n📊 Cross-Sensor Similarities (same contact):")
    for pair, sims in similarities.items():
        avg_sim = np.mean(sims)
        std_sim = np.std(sims)
        print(f"   {pair:20s}: {avg_sim:.4f} ± {std_sim:.4f}")
    
    overall_avg = np.mean([np.mean(sims) for sims in similarities.values()])
    print(f"\n   Overall Average: {overall_avg:.4f}")
    print(f"   → Higher similarity = better sensor invariance")
    print(f"   → Expected: > 0.7 for good invariance")
    
    return similarities


def main():
    parser = argparse.ArgumentParser(description='Test Stage-2b representation quality')
    parser.add_argument('--model_path', type=str, 
                       default='./log/stage2b_phase1/best.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--data_path', type=str,
                       default='./Tacquad/',
                       help='Path to data')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for extraction')
    parser.add_argument('--max_samples', type=int, default=500,
                       help='Maximum number of samples to extract (per batch, total will be 3x)')
    parser.add_argument('--output_dir', type=str,
                       default='./Testing_part/results',
                       help='Output directory for results')
    parser.add_argument('--save_features', action='store_true',
                       help='Save extracted features to file')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("🚀 Stage-2b Phase-1 Representation Quality Test")
    print("="*70)
    print(f"Model: {args.model_path}")
    print(f"Output: {args.output_dir}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # ========================================================================
    # 加载模型
    # ========================================================================
    print("\n📦 Loading model...")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    
    # 步骤 1: 加载 Stage-1 encoder
    stage1_model = load_stage1_encoder(
        checkpoint_path='./log/joint_alpha0.75_beta0.25/best.pth',
        device=device
    )
    
    # 步骤 2: 创建 Stage-2 model
    model = Stage2Model(
        stage1_model=stage1_model,
        freeze_blocks=8,
        projection_dim=128,
        use_discriminator=True
    )
    
    # 加载权重
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()
    print("✅ Model loaded successfully")
    
    # ========================================================================
    # 加载数据
    # ========================================================================
    print("\n📊 Loading validation data...")
    val_loader = build_stage2_dataloader(
        stage='2b',
        split='val',
        batch_size=args.batch_size,
        num_workers=8,
        pin_memory=True,
        data_sources=['Fine', 'Indoor', 'Outdoor'],
        data_root_fine=args.data_path,
        data_root_indoor=args.data_path,
        data_root_outdoor=args.data_path
    )
    print(f"✅ Loaded validation set with {len(val_loader.dataset)} samples, {len(val_loader)} batches")
    
    # ========================================================================
    # 提取表征
    # ========================================================================
    extractor = RepresentationExtractor(model, device)
    representations, contact_ids, sensor_types, group_labels = extractor.extract(
        val_loader, max_samples=args.max_samples
    )
    
    print(f"\n✅ Extracted representations:")
    print(f"   Shape: {representations.shape}")
    print(f"   Contacts: {len(np.unique(contact_ids))}")
    print(f"   Samples: {len(representations)} (= {len(np.unique(contact_ids))} contacts × 3 sensors)")
    
    # 保存特征（如果需要）
    if args.save_features:
        features_path = os.path.join(args.output_dir, 'extracted_features.pkl')
        with open(features_path, 'wb') as f:
            pickle.dump({
                'representations': representations,
                'contact_ids': contact_ids,
                'sensor_types': sensor_types,
                'group_labels': group_labels
            }, f)
        print(f"✅ Saved features to: {features_path}")
    
    # ========================================================================
    # 可视化
    # ========================================================================
    embeddings_2d = visualize_tsne(
        representations, contact_ids, sensor_types, group_labels, args.output_dir
    )
    
    # ========================================================================
    # 计算指标
    # ========================================================================
    clustering_metrics = compute_clustering_metrics(
        representations, contact_ids, sensor_types
    )
    
    sensor_similarities = analyze_sensor_invariance(
        representations, contact_ids, sensor_types
    )
    
    # ========================================================================
    # 保存结果
    # ========================================================================
    results = {
        'clustering_metrics': clustering_metrics,
        'sensor_similarities': sensor_similarities,
        'n_samples': len(representations),
        'n_contacts': len(np.unique(contact_ids))
    }
    
    results_path = os.path.join(args.output_dir, 'representation_quality_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n✅ Saved results to: {results_path}")
    
    # ========================================================================
    # 生成报告
    # ========================================================================
    report_path = os.path.join(args.output_dir, 'representation_quality_report.txt')
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("Stage-2b Phase-1 Representation Quality Test Report\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Model: {args.model_path}\n")
        f.write(f"Samples: {len(representations)} ({len(np.unique(contact_ids))} contacts × 3 sensors)\n\n")
        
        f.write("="*70 + "\n")
        f.write("Clustering Metrics\n")
        f.write("="*70 + "\n")
        for key, value in clustering_metrics.items():
            if value is not None:
                f.write(f"{key:30s}: {value:.4f}\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("Cross-Sensor Similarities (same contact)\n")
        f.write("="*70 + "\n")
        for pair, sims in sensor_similarities.items():
            avg_sim = np.mean(sims)
            std_sim = np.std(sims)
            f.write(f"{pair:20s}: {avg_sim:.4f} ± {std_sim:.4f}\n")
    
    print(f"✅ Saved report to: {report_path}")
    
    print("\n" + "="*70)
    print("✅ Test completed successfully!")
    print("="*70)
    print(f"\nResults saved to: {args.output_dir}")
    print(f"  - tsne_visualization.png")
    print(f"  - representation_quality_results.pkl")
    print(f"  - representation_quality_report.txt")
    if args.save_features:
        print(f"  - extracted_features.pkl")


if __name__ == '__main__':
    main()

