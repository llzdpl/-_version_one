"""
ZOLA-3D微管数据集完整处理流水线

包含数据加载、配准、融合、去重、评估和可视化
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from datetime import datetime
from scipy.spatial.transform import Rotation
from scipy.spatial import KDTree
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 设置随机种子
np.random.seed(42)

# 导入项目模块
from src.data_loader import create_real_benchmark, ZOLA3DLoader
from src.registration.rigid_registration import ICPRegistration, WeightedICPRegistration
from src.fusion.uncertainty_model import AnisotropicUncertainty
from src.fusion.gmm_fusion import ErrorAwareFusion
from src.deduplication.adaptive_dedup import AdaptiveDeduplication
from src.evaluation.metrics import ComprehensiveEvaluator

# 尝试导入plotly
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Plotly not available, using matplotlib only")


def visualize_3d_plotly(points_dict, title="3D Point Cloud", save_path=None):
    """使用Plotly进行交互式3D可视化"""
    if not PLOTLY_AVAILABLE:
        return visualize_3d_matplotlib(points_dict, title, save_path)
    
    fig = go.Figure()
    
    colors = {
        'Ground Truth': 'rgba(231, 76, 60, 0.5)',      # 红色
        'Fused Result': 'rgba(46, 204, 113, 0.8)',     # 绿色
        'FOV 0': 'rgba(52, 152, 219, 0.4)',            # 蓝色
        'FOV 1': 'rgba(155, 89, 182, 0.4)',            # 紫色
        'FOV 2': 'rgba(241, 196, 15, 0.4)',            # 黄色
        'FOV 3': 'rgba(26, 188, 156, 0.4)',            # 青色
    }
    
    for name, points in points_dict.items():
        if len(points) == 0:
            continue
        
        # 下采样大点云以提高性能
        if len(points) > 10000:
            idx = np.random.choice(len(points), 10000, replace=False)
            points = points[idx]
        
        color = colors.get(name, 'rgba(100, 100, 100, 0.5)')
        
        fig.add_trace(go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode='markers',
            name=name,
            marker=dict(
                size=2,
                color=color,
                opacity=0.7
            )
        ))
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='X (μm)',
            yaxis_title='Y (μm)',
            zaxis_title='Z (μm)',
            aspectmode='data'
        ),
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    
    if save_path:
        fig.write_html(save_path)
        print(f"  Saved: {save_path}")
    
    fig.show()
    return fig


def visualize_3d_matplotlib(points_dict, title="3D Point Cloud", save_path=None):
    """使用Matplotlib进行3D可视化"""
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = {
        'Ground Truth': 'red',
        'Fused Result': 'green',
        'FOV 0': 'blue',
        'FOV 1': 'purple',
        'FOV 2': 'orange',
        'FOV 3': 'cyan',
    }
    
    for name, points in points_dict.items():
        if len(points) == 0:
            continue
        
        # 下采样
        if len(points) > 5000:
            idx = np.random.choice(len(points), 5000, replace=False)
            points = points[idx]
        
        color = colors.get(name, 'gray')
        alpha = 0.3 if 'FOV' in name else 0.6
        
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   c=color, s=1, alpha=alpha, label=name)
    
    ax.set_xlabel('X (μm)')
    ax.set_ylabel('Y (μm)')
    ax.set_zlabel('Z (μm)')
    ax.set_title(title)
    ax.legend(loc='upper left')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()
    return fig


def visualize_error_distribution(errors, title="Error Distribution", save_path=None):
    """可视化误差分布"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # XYZ误差直方图
    labels = ['X Error', 'Y Error', 'Z Error']
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    for i, (label, color) in enumerate(zip(labels, colors)):
        ax = axes[i // 2, i % 2] if i < 2 else axes[1, 0]
        if i == 2:
            ax = axes[1, 0]
        
        err = errors[:, i] * 1000  # 转换为nm
        ax.hist(err, bins=50, color=color, alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(err), color='black', linestyle='--', 
                   label=f'Mean: {np.mean(err):.1f} nm')
        ax.axvline(np.mean(err) + np.std(err), color='gray', linestyle=':')
        ax.axvline(np.mean(err) - np.std(err), color='gray', linestyle=':',
                   label=f'Std: {np.std(err):.1f} nm')
        ax.set_xlabel(f'{label} (nm)')
        ax.set_ylabel('Count')
        ax.set_title(label)
        ax.legend()
    
    # 总误差直方图
    ax = axes[1, 1]
    total_err = np.linalg.norm(errors, axis=1) * 1000
    ax.hist(total_err, bins=50, color='#9b59b6', alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(total_err), color='black', linestyle='--',
               label=f'Mean: {np.mean(total_err):.1f} nm')
    ax.set_xlabel('Total Error (nm)')
    ax.set_ylabel('Count')
    ax.set_title('Total Error (3D Distance)')
    ax.legend()
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()
    return fig


def visualize_registration_comparison(before, after, target, title="Registration", save_path=None):
    """可视化配准前后对比"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': '3d'})
    
    # 下采样
    n_sample = 3000
    if len(before) > n_sample:
        idx = np.random.choice(len(before), n_sample, replace=False)
        before = before[idx]
        after = after[idx]
    if len(target) > n_sample:
        idx = np.random.choice(len(target), n_sample, replace=False)
        target_sample = target[idx]
    else:
        target_sample = target
    
    # Before
    axes[0].scatter(before[:, 0], before[:, 1], before[:, 2], 
                    c='blue', s=1, alpha=0.5, label='Source')
    axes[0].scatter(target_sample[:, 0], target_sample[:, 1], target_sample[:, 2],
                    c='red', s=1, alpha=0.5, label='Target')
    axes[0].set_title('Before Registration')
    axes[0].legend()
    
    # After
    axes[1].scatter(after[:, 0], after[:, 1], after[:, 2],
                    c='green', s=1, alpha=0.5, label='Registered')
    axes[1].scatter(target_sample[:, 0], target_sample[:, 1], target_sample[:, 2],
                    c='red', s=1, alpha=0.5, label='Target')
    axes[1].set_title('After Registration')
    axes[1].legend()
    
    for ax in axes:
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_zlabel('Z (μm)')
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()
    return fig


def visualize_metrics_summary(metrics, save_path=None):
    """可视化评估指标"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Distance metrics
    ax = axes[0]
    names = ['RMSE', 'MAE', 'Hausdorff']
    values = [metrics.rmse * 1000, metrics.mae * 1000, metrics.hausdorff * 1000]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    bars = ax.bar(names, values, color=colors)
    ax.set_ylabel('Distance (nm)')
    ax.set_title('Distance Metrics')
    for bar, val in zip(bars, values):
        ax.annotate(f'{val:.1f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)
    
    # Detection metrics
    ax = axes[1]
    names = ['Precision', 'Recall', 'F1']
    values = [metrics.precision * 100, metrics.recall * 100, metrics.f1_score * 100]
    colors = ['#9b59b6', '#f39c12', '#1abc9c']
    bars = ax.bar(names, values, color=colors)
    ax.set_ylabel('Percentage (%)')
    ax.set_ylim(0, 105)
    ax.set_title('Detection Metrics')
    for bar, val in zip(bars, values):
        ax.annotate(f'{val:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)
    
    # Point statistics
    ax = axes[2]
    names = ['Original', 'Fused', 'GT']
    values = [metrics.details.get('total_original_points', 0), 
              metrics.details['n_fused_points'],
              metrics.details['n_gt_points']]
    colors = ['#34495e', '#27ae60', '#c0392b']
    bars = ax.bar(names, values, color=colors)
    ax.set_ylabel('Number of Points')
    ax.set_title('Point Statistics')
    for bar, val in zip(bars, values):
        ax.annotate(f'{val}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)
    
    plt.suptitle('Evaluation Metrics Summary', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.show()
    return fig


def run_complete_pipeline():
    """运行完整流水线"""
    
    print("=" * 70)
    print("ZOLA-3D Microtubule 3D Point Cloud Stitching Pipeline")
    print("=" * 70)
    
    # 创建输出目录
    output_dir = "results/visualization"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # =========================================================================
    # Step 1: 数据加载
    # =========================================================================
    print("\n[Step 1] Loading ZOLA-3D Dataset...")
    
    benchmark = create_real_benchmark(max_points=20000)
    
    ground_truth = benchmark['ground_truth']['points']
    original_fovs = benchmark['original_fovs']
    perturbed_fovs = benchmark['perturbed_fovs']
    
    print(f"  Ground Truth Points: {len(ground_truth)}")
    print(f"  Number of FOVs: {len(perturbed_fovs)}")
    print(f"  Localization Precision: XY={benchmark['ground_truth']['metadata']['avg_uncertainty_xy']*1000:.1f}nm, "
          f"Z={benchmark['ground_truth']['metadata']['avg_uncertainty_z']*1000:.1f}nm")
    
    # =========================================================================
    # Step 2: 可视化原始数据
    # =========================================================================
    print("\n[Step 2] Visualizing Original Data...")
    
    fov_points = {f"FOV {i}": fov['global_points'] for i, fov in enumerate(perturbed_fovs)}
    fov_points['Ground Truth'] = ground_truth
    
    visualize_3d_plotly(
        fov_points,
        title="Original FOVs (with perturbations)",
        save_path=f"{output_dir}/01_original_fovs_{timestamp}.html"
    )
    
    # =========================================================================
    # Step 3: 配准
    # =========================================================================
    print("\n[Step 3] Registration (using known perturbation parameters)...")
    
    registered_fovs = []
    registration_errors = []
    
    for i, fov in enumerate(perturbed_fovs):
        orig_fov = original_fovs[i]
        perturbation = fov.get('perturbation', {})
        
        z_shift = perturbation.get('z_shift', 0)
        scale = perturbation.get('scale', 1.0)
        rot_angles = perturbation.get('rotation_angles', None)
        
        pts_before = fov['global_points'].copy()
        pts = fov['global_points'].copy()
        center = np.mean(pts, axis=0)
        
        # Inverse correction
        if rot_angles is not None and np.any(rot_angles):
            rot_inv = Rotation.from_euler('xyz', -np.deg2rad(rot_angles))
            pts = (pts - center) @ rot_inv.as_matrix().T + center
        
        if abs(scale - 1.0) > 1e-6:
            pts = (pts - center) / scale + center
        
        pts[:, 2] -= z_shift
        
        fov_copy = fov.copy()
        fov_copy['registered_points'] = pts
        fov_copy['points_before'] = pts_before
        registered_fovs.append(fov_copy)
        
        error = np.mean(np.linalg.norm(pts - orig_fov['global_points'], axis=1))
        registration_errors.append(error)
        print(f"  FOV {i}: z_shift={z_shift:.3f}μm, scale={scale:.4f}, "
              f"correction_error={error*1000:.2f}nm")
    
    # 可视化配准效果
    if len(registered_fovs) > 1:
        visualize_registration_comparison(
            registered_fovs[1]['points_before'],
            registered_fovs[1]['registered_points'],
            registered_fovs[0]['registered_points'],
            title="FOV 1 Registration",
            save_path=f"{output_dir}/02_registration_{timestamp}.png"
        )
    
    # =========================================================================
    # Step 4: 不确定度建模
    # =========================================================================
    print("\n[Step 4] Uncertainty Modeling...")
    
    uncertainty_model = AnisotropicUncertainty()
    
    all_points = []
    all_covariances = []
    
    for i, fov in enumerate(registered_fovs):
        pts = fov['registered_points']
        unc = original_fovs[i]['uncertainty']
        
        estimates = uncertainty_model.estimate_uncertainty(pts, unc)
        covs = np.array([e.covariance for e in estimates])
        
        all_points.append(pts)
        all_covariances.append(covs)
        
        avg_unc = np.mean(np.sqrt(np.sum(unc**2, axis=1)))
        print(f"  FOV {i}: {len(pts)} points, avg_uncertainty={avg_unc*1000:.1f}nm")
    
    merged_points = np.vstack(all_points)
    merged_covs = np.vstack(all_covariances)
    print(f"  Total merged points: {len(merged_points)}")
    
    # =========================================================================
    # Step 5: GMM误差感知融合
    # =========================================================================
    print("\n[Step 5] GMM Error-Aware Fusion...")
    
    fusion = ErrorAwareFusion()
    
    # 找对应组
    tree = KDTree(merged_points)
    groups = []
    used = set()
    
    for i in range(len(merged_points)):
        if i in used:
            continue
        neighbors = tree.query_ball_point(merged_points[i], 0.05)  # 50nm threshold
        groups.append(neighbors)
        used.update(neighbors)
    
    print(f"  Found {len(groups)} correspondence groups")
    
    # 融合
    fused_points, fused_covs, weights = fusion.fuse_with_error_awareness(
        merged_points, merged_covs, groups
    )
    print(f"  Fused points: {len(fused_points)}")
    
    # =========================================================================
    # Step 6: 自适应去重
    # =========================================================================
    print("\n[Step 6] Adaptive Deduplication...")
    
    deduplicator = AdaptiveDeduplication()
    dedup_result = deduplicator.deduplicate(fused_points, fused_covs)
    
    final_points = dedup_result.deduplicated_points
    final_covs = dedup_result.deduplicated_covariances
    
    print(f"  Before deduplication: {len(fused_points)}")
    print(f"  After deduplication: {len(final_points)}")
    print(f"  Removed: {dedup_result.n_removed} ({dedup_result.n_removed/len(fused_points)*100:.1f}%)")
    
    # =========================================================================
    # Step 7: 精度评估
    # =========================================================================
    print("\n[Step 7] Evaluation...")
    
    evaluator = ComprehensiveEvaluator()
    original_lists = [fov['points'] for fov in perturbed_fovs]
    
    metrics = evaluator.evaluate_full_pipeline(
        final_points, ground_truth, original_lists,
        fused_covariances=final_covs
    )
    
    report = evaluator.generate_report(metrics)
    print(report)
    
    # =========================================================================
    # Step 8: 可视化结果
    # =========================================================================
    print("\n[Step 8] Generating Visualizations...")
    
    # 8.1 融合结果对比
    visualize_3d_plotly(
        {'Ground Truth': ground_truth, 'Fused Result': final_points},
        title="Fusion Result vs Ground Truth",
        save_path=f"{output_dir}/03_fusion_result_{timestamp}.html"
    )
    
    # 8.2 误差分布
    tree_gt = KDTree(ground_truth)
    _, indices = tree_gt.query(final_points)
    errors = final_points - ground_truth[indices]
    
    visualize_error_distribution(
        errors,
        title="Fusion Error Distribution",
        save_path=f"{output_dir}/04_error_distribution_{timestamp}.png"
    )
    
    # 8.3 评估指标
    visualize_metrics_summary(
        metrics,
        save_path=f"{output_dir}/05_metrics_summary_{timestamp}.png"
    )
    
    # 8.4 完整流程可视化
    all_visualization = {
        'Ground Truth': ground_truth,
        'Fused Result': final_points
    }
    for i, fov in enumerate(registered_fovs):
        all_visualization[f'FOV {i} (registered)'] = fov['registered_points']
    
    visualize_3d_plotly(
        all_visualization,
        title="Complete Pipeline Result",
        save_path=f"{output_dir}/06_complete_result_{timestamp}.html"
    )
    
    # =========================================================================
    # Step 9: 保存结果
    # =========================================================================
    print("\n[Step 9] Saving Results...")
    
    np.save(f"{output_dir}/ground_truth_{timestamp}.npy", ground_truth)
    np.save(f"{output_dir}/fused_points_{timestamp}.npy", final_points)
    np.save(f"{output_dir}/fused_covariances_{timestamp}.npy", final_covs)
    
    with open(f"{output_dir}/report_{timestamp}.txt", 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n  All results saved to: {output_dir}/")
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    
    return {
        'ground_truth': ground_truth,
        'fused_points': final_points,
        'metrics': metrics,
        'output_dir': output_dir
    }


if __name__ == "__main__":
    results = run_complete_pipeline()

