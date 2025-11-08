#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨传感器检索测试
功能：
1. 用一个传感器的图像作为查询
2. 在其他传感器的图像库中检索
3. 计算 Recall@K, mAP 等指标
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pickle

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.stage2_model import load_stage1_encoder, Stage2Model
from dataloader.build_dataloaders import build_stage2_dataloader


class CrossSensorRetrieval:
    """跨传感器检索评估器"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def extract_features(self, dataloader):
        """提取特征"""
        all_features = {
            'gelsight': [],
            'digit': [],
            'duragel': []
        }
        all_contact_ids = []
        all_group_labels = []
        
        for batch in tqdm(dataloader, desc="Extracting features"):
            # 提取特征
            img_gelsight = batch['gelsight'].to(self.device)
            img_digit = batch['digit'].to(self.device)
            img_duragel = batch['duragel'].to(self.device)
            
            # Stage-1 期望 3 帧，从 [B, 4, 3, 224, 224] 切片为 [B, 3, 3, 224, 224]
            z_gelsight = self.model(img_gelsight[:, :3, :, :, :], sensor_type=None)
            z_digit = self.model(img_digit[:, :3, :, :, :], sensor_type=None)
            z_duragel = self.model(img_duragel[:, :3, :, :, :], sensor_type=None)
            
            all_features['gelsight'].append(z_gelsight.cpu().numpy())
            all_features['digit'].append(z_digit.cpu().numpy())
            all_features['duragel'].append(z_duragel.cpu().numpy())
            
            # 使用 object name 作为 contact_id
            all_contact_ids.append(np.array([obj for obj in batch['object']]))
            all_group_labels.append(batch['group_label'].cpu().numpy())
        
        # 合并
        for key in all_features:
            all_features[key] = np.concatenate(all_features[key], axis=0)
        
        contact_ids = np.concatenate(all_contact_ids, axis=0)
        group_labels = np.concatenate(all_group_labels, axis=0)
        
        return all_features, contact_ids, group_labels
    
    def compute_similarity_matrix(self, query_features, gallery_features):
        """计算相似度矩阵（余弦相似度）"""
        # query_features: (N, D)
        # gallery_features: (M, D)
        # 返回: (N, M) 相似度矩阵
        return np.dot(query_features, gallery_features.T)
    
    def compute_recall_at_k(self, similarity_matrix, query_ids, gallery_ids, k_values=[1, 5, 10]):
        """
        计算 Recall@K
        
        Args:
            similarity_matrix: (N, M) 查询-候选 相似度矩阵
            query_ids: (N,) 查询样本的contact_id
            gallery_ids: (M,) 候选样本的contact_id
            k_values: K值列表
        
        Returns:
            recall_at_k: 字典 {K: recall值}
        """
        n_queries = similarity_matrix.shape[0]
        recall_at_k = {k: 0.0 for k in k_values}
        
        for i in range(n_queries):
            # 获取排序后的索引（降序）
            sorted_indices = np.argsort(similarity_matrix[i])[::-1]
            
            # 查找正确的匹配
            query_id = query_ids[i]
            
            for k in k_values:
                # 检查前K个结果中是否有正确的匹配
                top_k_ids = gallery_ids[sorted_indices[:k]]
                if query_id in top_k_ids:
                    recall_at_k[k] += 1.0
        
        # 计算平均
        for k in k_values:
            recall_at_k[k] /= n_queries
        
        return recall_at_k
    
    def compute_mean_average_precision(self, similarity_matrix, query_ids, gallery_ids):
        """
        计算 mAP (mean Average Precision)
        """
        n_queries = similarity_matrix.shape[0]
        average_precisions = []
        
        for i in range(n_queries):
            # 获取排序后的索引（降序）
            sorted_indices = np.argsort(similarity_matrix[i])[::-1]
            
            # 查找所有正确的匹配
            query_id = query_ids[i]
            relevant_items = gallery_ids == query_id
            n_relevant = np.sum(relevant_items)
            
            if n_relevant == 0:
                continue
            
            # 计算 Average Precision
            sorted_relevant = relevant_items[sorted_indices]
            precisions = []
            n_correct = 0
            
            for k in range(len(sorted_relevant)):
                if sorted_relevant[k]:
                    n_correct += 1
                    precision_at_k = n_correct / (k + 1)
                    precisions.append(precision_at_k)
            
            if precisions:
                average_precisions.append(np.mean(precisions))
        
        return np.mean(average_precisions) if average_precisions else 0.0
    
    def compute_rank1_accuracy(self, similarity_matrix, query_ids, gallery_ids):
        """计算 Rank-1 准确率（最近邻是否正确）"""
        n_queries = similarity_matrix.shape[0]
        correct = 0
        
        for i in range(n_queries):
            # 最相似的候选
            top1_idx = np.argmax(similarity_matrix[i])
            if gallery_ids[top1_idx] == query_ids[i]:
                correct += 1
        
        return correct / n_queries


def evaluate_retrieval(retriever, features, contact_ids, group_labels, output_dir):
    """评估跨传感器检索性能"""
    
    sensor_pairs = [
        ('gelsight', 'digit'),
        ('gelsight', 'duragel'),
        ('digit', 'gelsight'),
        ('digit', 'duragel'),
        ('duragel', 'gelsight'),
        ('duragel', 'digit')
    ]
    
    all_results = {}
    
    print("\n" + "="*70)
    print("🔍 Cross-Sensor Retrieval Evaluation")
    print("="*70)
    
    for query_sensor, gallery_sensor in sensor_pairs:
        print(f"\n📊 Query: {query_sensor.upper()} → Gallery: {gallery_sensor.upper()}")
        print("-" * 70)
        
        # 获取特征
        query_features = features[query_sensor]
        gallery_features = features[gallery_sensor]
        
        # 计算相似度矩阵
        similarity_matrix = retriever.compute_similarity_matrix(
            query_features, gallery_features
        )
        
        # 计算指标
        recall_at_k = retriever.compute_recall_at_k(
            similarity_matrix, contact_ids, contact_ids, k_values=[1, 5, 10, 20]
        )
        
        mAP = retriever.compute_mean_average_precision(
            similarity_matrix, contact_ids, contact_ids
        )
        
        rank1_acc = retriever.compute_rank1_accuracy(
            similarity_matrix, contact_ids, contact_ids
        )
        
        # 打印结果
        print(f"   Recall@1:  {recall_at_k[1]:.2%}")
        print(f"   Recall@5:  {recall_at_k[5]:.2%}")
        print(f"   Recall@10: {recall_at_k[10]:.2%}")
        print(f"   Recall@20: {recall_at_k[20]:.2%}")
        print(f"   mAP:       {mAP:.2%}")
        print(f"   Rank-1:    {rank1_acc:.2%}")
        
        # 保存结果
        all_results[f"{query_sensor}_to_{gallery_sensor}"] = {
            'recall_at_k': recall_at_k,
            'mAP': mAP,
            'rank1_accuracy': rank1_acc
        }
    
    return all_results


def visualize_retrieval_results(all_results, output_dir):
    """可视化检索结果"""
    
    # 准备数据
    sensor_pairs = list(all_results.keys())
    recall_1 = [all_results[pair]['recall_at_k'][1] for pair in sensor_pairs]
    recall_5 = [all_results[pair]['recall_at_k'][5] for pair in sensor_pairs]
    recall_10 = [all_results[pair]['recall_at_k'][10] for pair in sensor_pairs]
    mAP = [all_results[pair]['mAP'] for pair in sensor_pairs]
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # ========================================================================
    # 图1: Recall@K 对比
    # ========================================================================
    ax = axes[0, 0]
    x = np.arange(len(sensor_pairs))
    width = 0.25
    
    ax.bar(x - width, recall_1, width, label='Recall@1', color='#FF6B6B')
    ax.bar(x, recall_5, width, label='Recall@5', color='#4ECDC4')
    ax.bar(x + width, recall_10, width, label='Recall@10', color='#45B7D1')
    
    ax.set_xlabel('Sensor Pair', fontsize=12)
    ax.set_ylabel('Recall', fontsize=12)
    ax.set_title('Recall@K for Different Sensor Pairs', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([pair.replace('_to_', '→') for pair in sensor_pairs], 
                       rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])
    
    # ========================================================================
    # 图2: mAP 对比
    # ========================================================================
    ax = axes[0, 1]
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sensor_pairs)))
    bars = ax.bar(x, mAP, color=colors, edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for i, (bar, value) in enumerate(zip(bars, mAP)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.2%}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Sensor Pair', fontsize=12)
    ax.set_ylabel('mAP', fontsize=12)
    ax.set_title('Mean Average Precision (mAP)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([pair.replace('_to_', '→') for pair in sensor_pairs], 
                       rotation=45, ha='right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.1])
    
    # ========================================================================
    # 图3: 汇总热力图 (Recall@1)
    # ========================================================================
    ax = axes[1, 0]
    sensors = ['GelSight', 'DIGIT', 'DuraGel']
    recall_matrix = np.zeros((3, 3))
    
    mapping = {
        'gelsight': 0, 'digit': 1, 'duragel': 2
    }
    
    for pair, result in all_results.items():
        query, gallery = pair.split('_to_')
        i, j = mapping[query], mapping[gallery]
        recall_matrix[i, j] = result['recall_at_k'][1]
    
    im = ax.imshow(recall_matrix, cmap='YlOrRd', vmin=0, vmax=1)
    
    # 添加数值
    for i in range(3):
        for j in range(3):
            text = ax.text(j, i, f'{recall_matrix[i, j]:.2%}',
                          ha="center", va="center", color="black", 
                          fontsize=12, fontweight='bold')
    
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(sensors, fontsize=11)
    ax.set_yticklabels(sensors, fontsize=11)
    ax.set_xlabel('Gallery Sensor', fontsize=12)
    ax.set_ylabel('Query Sensor', fontsize=12)
    ax.set_title('Recall@1 Heatmap (Query → Gallery)', fontsize=14, fontweight='bold')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Recall@1', fontsize=11)
    
    # ========================================================================
    # 图4: 平均性能总结
    # ========================================================================
    ax = axes[1, 1]
    
    # 计算各传感器作为query的平均性能
    query_performance = {}
    for sensor in ['gelsight', 'digit', 'duragel']:
        query_pairs = [pair for pair in sensor_pairs if pair.startswith(sensor)]
        avg_recall1 = np.mean([all_results[pair]['recall_at_k'][1] for pair in query_pairs])
        avg_recall5 = np.mean([all_results[pair]['recall_at_k'][5] for pair in query_pairs])
        avg_map = np.mean([all_results[pair]['mAP'] for pair in query_pairs])
        query_performance[sensor] = {
            'Recall@1': avg_recall1,
            'Recall@5': avg_recall5,
            'mAP': avg_map
        }
    
    # 绘制分组柱状图
    metrics = ['Recall@1', 'Recall@5', 'mAP']
    x = np.arange(len(metrics))
    width = 0.25
    
    colors = ['#FF6B6B', '#4ECDC4', '#FFD93D']
    for i, (sensor, color) in enumerate(zip(['gelsight', 'digit', 'duragel'], colors)):
        values = [query_performance[sensor][m] for m in metrics]
        ax.bar(x + i*width, values, width, label=sensor.upper(), color=color)
    
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Average Retrieval Performance by Query Sensor', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'retrieval_results.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved retrieval visualization to: {output_path}")
    plt.close()


def analyze_failure_cases(retriever, features, contact_ids, output_dir, n_cases=5):
    """分析失败案例"""
    
    print("\n" + "="*70)
    print("🔍 Analyzing failure cases...")
    print("="*70)
    
    # 选择一个检索任务
    query_sensor = 'gelsight'
    gallery_sensor = 'digit'
    
    query_features = features[query_sensor]
    gallery_features = features[gallery_sensor]
    
    # 计算相似度
    similarity_matrix = retriever.compute_similarity_matrix(
        query_features, gallery_features
    )
    
    # 找出失败的案例
    failures = []
    for i in range(len(contact_ids)):
        top1_idx = np.argmax(similarity_matrix[i])
        if contact_ids[top1_idx] != contact_ids[i]:
            # 失败案例
            failures.append({
                'query_idx': i,
                'query_id': contact_ids[i],
                'predicted_idx': top1_idx,
                'predicted_id': contact_ids[top1_idx],
                'similarity': similarity_matrix[i, top1_idx],
                'true_similarity': similarity_matrix[i, i]  # 假设索引对应
            })
    
    print(f"\n   Total failures: {len(failures)} / {len(contact_ids)} ({len(failures)/len(contact_ids):.2%})")
    
    # 显示前N个失败案例
    if failures:
        failures = sorted(failures, key=lambda x: x['similarity'] - x['true_similarity'], reverse=True)
        print(f"\n   Top {min(n_cases, len(failures))} failure cases:")
        for i, case in enumerate(failures[:n_cases]):
            print(f"\n   Case {i+1}:")
            print(f"      Query ID: {case['query_id']}")
            print(f"      Predicted ID: {case['predicted_id']}")
            print(f"      Predicted similarity: {case['similarity']:.4f}")
            print(f"      True similarity: {case['true_similarity']:.4f}")
            print(f"      Difference: {case['similarity'] - case['true_similarity']:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Cross-sensor retrieval test')
    parser.add_argument('--model_path', type=str,
                       default='./log/stage2b_phase1/best.pth',
                       help='Path to trained model')
    parser.add_argument('--data_path', type=str,
                       default='./Tacquad/',
                       help='Path to data')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--output_dir', type=str,
                       default='./Testing_part/results',
                       help='Output directory')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("🚀 Cross-Sensor Retrieval Test")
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
    
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()
    print("✅ Model loaded")
    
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
    print(f"✅ Loaded validation set with {len(val_loader.dataset)} samples")
    
    # ========================================================================
    # 提取特征
    # ========================================================================
    retriever = CrossSensorRetrieval(model, device)
    features, contact_ids, group_labels = retriever.extract_features(val_loader)
    
    print(f"\n✅ Extracted features:")
    print(f"   GelSight: {features['gelsight'].shape}")
    print(f"   DIGIT: {features['digit'].shape}")
    print(f"   DuraGel: {features['duragel'].shape}")
    print(f"   Contacts: {len(np.unique(contact_ids))}")
    
    # ========================================================================
    # 评估检索性能
    # ========================================================================
    all_results = evaluate_retrieval(
        retriever, features, contact_ids, group_labels, args.output_dir
    )
    
    # ========================================================================
    # 可视化
    # ========================================================================
    visualize_retrieval_results(all_results, args.output_dir)
    
    # ========================================================================
    # 分析失败案例
    # ========================================================================
    gallery_ids = contact_ids  # 假设query和gallery的contact_ids相同
    analyze_failure_cases(retriever, features, contact_ids, args.output_dir)
    
    # ========================================================================
    # 保存结果
    # ========================================================================
    results_path = os.path.join(args.output_dir, 'retrieval_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump({
            'results': all_results,
            'features': features,
            'contact_ids': contact_ids,
            'group_labels': group_labels
        }, f)
    print(f"\n✅ Saved results to: {results_path}")
    
    # ========================================================================
    # 生成报告
    # ========================================================================
    report_path = os.path.join(args.output_dir, 'retrieval_report.txt')
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("Cross-Sensor Retrieval Test Report\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Model: {args.model_path}\n")
        f.write(f"Samples: {len(contact_ids)} contacts\n\n")
        
        for pair, result in all_results.items():
            f.write("="*70 + "\n")
            f.write(f"{pair.replace('_to_', ' → ')}\n")
            f.write("="*70 + "\n")
            f.write(f"Recall@1:  {result['recall_at_k'][1]:.2%}\n")
            f.write(f"Recall@5:  {result['recall_at_k'][5]:.2%}\n")
            f.write(f"Recall@10: {result['recall_at_k'][10]:.2%}\n")
            f.write(f"Recall@20: {result['recall_at_k'][20]:.2%}\n")
            f.write(f"mAP:       {result['mAP']:.2%}\n")
            f.write(f"Rank-1:    {result['rank1_accuracy']:.2%}\n\n")
        
        # 计算平均性能
        f.write("="*70 + "\n")
        f.write("Overall Average Performance\n")
        f.write("="*70 + "\n")
        avg_recall1 = np.mean([r['recall_at_k'][1] for r in all_results.values()])
        avg_recall5 = np.mean([r['recall_at_k'][5] for r in all_results.values()])
        avg_map = np.mean([r['mAP'] for r in all_results.values()])
        f.write(f"Average Recall@1:  {avg_recall1:.2%}\n")
        f.write(f"Average Recall@5:  {avg_recall5:.2%}\n")
        f.write(f"Average mAP:       {avg_map:.2%}\n")
    
    print(f"✅ Saved report to: {report_path}")
    
    print("\n" + "="*70)
    print("✅ Test completed!")
    print("="*70)
    print(f"\n📊 Overall Performance:")
    print(f"   Average Recall@1: {avg_recall1:.2%}")
    print(f"   Average Recall@5: {avg_recall5:.2%}")
    print(f"   Average mAP:      {avg_map:.2%}")
    
    # 给出性能评价
    print("\n🎯 Performance Assessment:")
    if avg_recall1 > 0.90:
        print("   ✅✅✅ EXCELLENT - Model has strong cross-sensor invariance!")
        print("   → Phase-2 is likely NOT needed")
    elif avg_recall1 > 0.80:
        print("   ✅✅ GOOD - Model has good cross-sensor invariance")
        print("   → Phase-2 is optional, depends on your requirements")
    elif avg_recall1 > 0.70:
        print("   ✅ ACCEPTABLE - Model has moderate cross-sensor invariance")
        print("   → Consider Phase-2 for improvement")
    else:
        print("   ⚠️  NEEDS IMPROVEMENT - Cross-sensor invariance is weak")
        print("   → Phase-2 is recommended")


if __name__ == '__main__':
    main()

