"""
3D Microtubules Dataset Processing and Visualization

Dataset path: C:/Users/Administrator/datasets/3D microtubules
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime
from scipy.spatial.transform import Rotation
from scipy.spatial import KDTree
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# 设置随机种子
np.random.seed(42)

# 设置字体
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 导入项目模块
from src.fusion.uncertainty_model import AnisotropicUncertainty
from src.fusion.gmm_fusion import ErrorAwareFusion
from src.deduplication.adaptive_dedup import AdaptiveDeduplication
from src.evaluation.metrics import ComprehensiveEvaluator


@dataclass
class MT3DDataset:
    """3D微管数据集"""
    points: np.ndarray          # Nx3 [x, y, z] in μm
    uncertainty: np.ndarray     # Nx2 [xy_unc, z_unc] in μm
    metadata: Dict


class MT3DLoader:
    """3D Microtubules Data Loader"""
    
    def __init__(self, base_path: str = "C:/Users/Administrator/datasets/3D microtubules"):
        self.base_path = base_path
        
    def list_samples(self) -> List[str]:
        """列出所有可用样本"""
        samples = []
        for item in os.listdir(self.base_path):
            item_path = os.path.join(self.base_path, item)
            if os.path.isdir(item_path) and not item.startswith('_'):
                csv_path = os.path.join(item_path, 'data.csv')
                if os.path.exists(csv_path):
                    samples.append(item)
        return sorted(samples)
    
    def load_sample(self, sample_name: str, max_points: Optional[int] = None) -> MT3DDataset:
        """加载单个样本"""
        csv_path = os.path.join(self.base_path, sample_name, 'data.csv')
        
        print(f"Loading: {csv_path}")
        df = pd.read_csv(csv_path)
        
        print(f"  Total localizations: {len(df)}")
        
        # 提取坐标 (nm -> μm)
        x = df['x [nm]'].values / 1000.0
        y = df['y [nm]'].values / 1000.0
        z = df['z [nm]'].values / 1000.0
        
        # 提取不确定度 (nm -> μm)
        unc_xy = df['uncertainty_xy [nm]'].values / 1000.0
        unc_z = df['uncertainty_z [nm]'].values / 1000.0
        
        points = np.column_stack([x, y, z])
        uncertainty = np.column_stack([unc_xy, unc_z])
        
        # 可选下采样
        if max_points is not None and len(points) > max_points:
            idx = np.random.choice(len(points), max_points, replace=False)
            points = points[idx]
            uncertainty = uncertainty[idx]
            print(f"  Downsampled to: {max_points} points")
        
        print(f"  Data range: X=[{x.min():.2f}, {x.max():.2f}] μm")
        print(f"              Y=[{y.min():.2f}, {y.max():.2f}] μm")
        print(f"              Z=[{z.min():.2f}, {z.max():.2f}] μm")
        print(f"  Avg uncertainty: XY={unc_xy.mean()*1000:.1f}nm, Z={unc_z.mean()*1000:.1f}nm")
        
        metadata = {
            'sample_name': sample_name,
            'total_points': len(df),
            'avg_uncertainty_xy': np.mean(unc_xy),
            'avg_uncertainty_z': np.mean(unc_z),
        }
        
        return MT3DDataset(points=points, uncertainty=uncertainty, metadata=metadata)


class FOVGenerator:
    """视场分割和扰动生成器"""
    
    def __init__(self, grid: Tuple[int, int] = (2, 2), overlap: float = 0.5):
        self.grid = grid
        self.overlap = overlap
        
    def split_fovs(self, dataset: MT3DDataset) -> Tuple[List[Dict], Dict]:
        """将数据集分割为多个FOV"""
        points = dataset.points
        uncertainty = dataset.uncertainty
        
        x_min, x_max = points[:, 0].min(), points[:, 0].max()
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        z_min, z_max = points[:, 2].min(), points[:, 2].max()
        
        # 计算FOV大小（含重叠）
        x_range = x_max - x_min
        y_range = y_max - y_min
        
        fov_width = x_range / (self.grid[0] - self.overlap * (self.grid[0] - 1))
        fov_height = y_range / (self.grid[1] - self.overlap * (self.grid[1] - 1))
        
        step_x = fov_width * (1 - self.overlap)
        step_y = fov_height * (1 - self.overlap)
        
        print(f"\nFOV splitting: {self.grid[0]}x{self.grid[1]} grid, {self.overlap*100:.0f}% overlap")
        print(f"  FOV size: {fov_width:.1f} x {fov_height:.1f} μm")
        
        fovs = []
        for i in range(self.grid[0]):
            for j in range(self.grid[1]):
                fov_x_min = x_min + i * step_x
                fov_x_max = fov_x_min + fov_width
                fov_y_min = y_min + j * step_y
                fov_y_max = fov_y_min + fov_height
                
                # 筛选FOV内的点
                mask = ((points[:, 0] >= fov_x_min) & (points[:, 0] <= fov_x_max) &
                        (points[:, 1] >= fov_y_min) & (points[:, 1] <= fov_y_max))
                
                fov_points = points[mask].copy()
                fov_unc = uncertainty[mask].copy()
                
                fov_id = i * self.grid[1] + j
                print(f"  FOV {fov_id}: {len(fov_points)} points")
                
                fovs.append({
                    'id': fov_id,
                    'points': fov_points,
                    'global_points': fov_points.copy(),
                    'uncertainty': fov_unc,
                    'bounds': [fov_x_min, fov_x_max, fov_y_min, fov_y_max]
                })
        
        ground_truth = {
            'points': points,
            'uncertainty': uncertainty,
            'metadata': dataset.metadata
        }
        
        return fovs, ground_truth
    
    def apply_perturbations(self, fovs: List[Dict], 
                           z_range: Tuple[float, float] = (-0.2, 0.2),
                           scale_range: Tuple[float, float] = (0.99, 1.01),
                           rotation_range: float = 1.0) -> List[Dict]:
        """对FOV应用扰动"""
        print("\nApplying perturbations:")
        
        perturbed_fovs = []
        for fov in fovs:
            pts = fov['global_points'].copy()
            center = np.mean(pts, axis=0)
            
            # Z轴偏移
            z_shift = np.random.uniform(z_range[0], z_range[1])
            
            # 缩放
            scale = np.random.uniform(scale_range[0], scale_range[1])
            
            # 旋转
            rot_angles = np.random.uniform(-rotation_range, rotation_range, 3)
            
            # 应用扰动
            pts = (pts - center) * scale + center
            
            if np.any(np.abs(rot_angles) > 0.01):
                rot = Rotation.from_euler('xyz', np.deg2rad(rot_angles))
                pts = (pts - center) @ rot.as_matrix().T + center
            
            pts[:, 2] += z_shift
            
            perturbed_fov = fov.copy()
            perturbed_fov['global_points'] = pts
            perturbed_fov['perturbation'] = {
                'z_shift': z_shift,
                'scale': scale,
                'rotation_angles': rot_angles
            }
            perturbed_fovs.append(perturbed_fov)
            
            print(f"  FOV {fov['id']}: z_shift={z_shift:.3f}μm, scale={scale:.4f}")
        
        return perturbed_fovs


def create_density_map(points, bins=500, sigma=0.5, xlim=None, ylim=None):
    """创建2D密度图"""
    if xlim is None:
        xlim = [points[:, 0].min(), points[:, 0].max()]
    if ylim is None:
        ylim = [points[:, 1].min(), points[:, 1].max()]
    
    H, xedges, yedges = np.histogram2d(
        points[:, 0], points[:, 1],
        bins=bins,
        range=[xlim, ylim]
    )
    
    H = gaussian_filter(H.T, sigma=sigma)
    return H, xedges, yedges


def visualize_dataset(dataset: MT3DDataset, output_dir: str, timestamp: str, title_prefix: str = ""):
    """可视化数据集"""
    points = dataset.points
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor('white')
    
    xlim = [points[:, 0].min() - 0.5, points[:, 0].max() + 0.5]
    ylim = [points[:, 1].min() - 0.5, points[:, 1].max() + 0.5]
    zlim = [points[:, 2].min() - 0.1, points[:, 2].max() + 0.1]
    
    # XY投影
    H, xedges, yedges = create_density_map(points[:, :2], bins=600, sigma=0.5, xlim=xlim, ylim=ylim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    im = axes[0].imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                        origin='lower', cmap='gray_r', aspect='equal',
                        norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
    axes[0].set_xlabel('X (μm)', fontsize=11)
    axes[0].set_ylabel('Y (μm)', fontsize=11)
    axes[0].set_title('XY Projection', fontsize=12, fontweight='bold')
    
    # XZ投影
    xz_pts = points[:, [0, 2]]
    H, xedges, yedges = create_density_map(xz_pts, bins=600, sigma=0.5, 
                                            xlim=xlim, ylim=zlim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    axes[1].imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                   origin='lower', cmap='gray_r', aspect='equal',
                   norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
    axes[1].set_xlabel('X (μm)', fontsize=11)
    axes[1].set_ylabel('Z (μm)', fontsize=11)
    axes[1].set_title('XZ Projection', fontsize=12, fontweight='bold')
    
    # YZ投影
    yz_pts = points[:, [1, 2]]
    H, xedges, yedges = create_density_map(yz_pts, bins=600, sigma=0.5,
                                            xlim=ylim, ylim=zlim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    axes[2].imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                   origin='lower', cmap='gray_r', aspect='equal',
                   norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
    axes[2].set_xlabel('Y (μm)', fontsize=11)
    axes[2].set_ylabel('Z (μm)', fontsize=11)
    axes[2].set_title('YZ Projection', fontsize=12, fontweight='bold')
    
    plt.suptitle(f'{title_prefix}3D Microtubules ({len(points)} localizations)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = f"{output_dir}/mt3d_01_original_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()


def visualize_fovs(fovs: List[Dict], ground_truth: Dict, output_dir: str, timestamp: str):
    """可视化FOV分割 - 匹配用户参考图片风格"""
    gt_pts = ground_truth['points']
    
    # 转换为nm单位显示
    scale = 1000  # μm to nm
    gt_pts_nm = gt_pts * scale
    
    xlim_nm = [gt_pts_nm[:, 0].min() - 500, gt_pts_nm[:, 0].max() + 500]
    ylim_nm = [gt_pts_nm[:, 1].min() - 500, gt_pts_nm[:, 1].max() + 500]
    
    # FOV颜色：蓝、绿、红、橙（匹配参考图）
    colors = ['#1E90FF', '#32CD32', '#DC143C', '#FF8C00']
    
    # ========== 左右双图布局 ==========
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    fig.patch.set_facecolor('white')
    
    # 左图：不同颜色的FOV点云
    ax1 = axes[0]
    for i, fov in enumerate(fovs):
        pts_nm = fov['global_points'] * scale
        color = colors[i % len(colors)]
        
        # 下采样显示以提高性能
        if len(pts_nm) > 50000:
            idx = np.random.choice(len(pts_nm), 50000, replace=False)
            pts_display = pts_nm[idx]
        else:
            pts_display = pts_nm
        
        row = i // 2
        col = i % 2
        label = f'fov_{row}_{col} ({len(fov["global_points"]):,} pts)'
        ax1.scatter(pts_display[:, 0], pts_display[:, 1], c=color, s=0.3, alpha=0.6, label=label)
    
    ax1.set_xlabel('X (nm)', fontsize=12)
    ax1.set_ylabel('Y (nm)', fontsize=12)
    ax1.set_title('FOV Data (Different Colors)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', markerscale=8, fontsize=10)
    ax1.set_xlim(xlim_nm)
    ax1.set_ylim(ylim_nm)
    ax1.set_aspect('equal')
    
    # 右图：FOV边界框
    ax2 = axes[1]
    
    # 绘制灰色背景点云
    if len(gt_pts_nm) > 100000:
        idx = np.random.choice(len(gt_pts_nm), 100000, replace=False)
        bg_pts = gt_pts_nm[idx]
    else:
        bg_pts = gt_pts_nm
    ax2.scatter(bg_pts[:, 0], bg_pts[:, 1], c='gray', s=0.1, alpha=0.3)
    
    # 绘制FOV边界框（虚线）
    for i, fov in enumerate(fovs):
        bounds = np.array(fov['bounds']) * scale
        color = colors[i % len(colors)]
        row = i // 2
        col = i % 2
        
        rect = Rectangle((bounds[0], bounds[2]), bounds[1]-bounds[0], bounds[3]-bounds[2],
                         linewidth=2, edgecolor=color, facecolor='none', linestyle='--')
        ax2.add_patch(rect)
        
        # 标注FOV名称
        ax2.text(bounds[1]-500, bounds[3]-500, f'fov_{row}_{col}',
                ha='right', va='top', fontsize=11, fontweight='bold', color=color)
    
    ax2.set_xlabel('X (nm)', fontsize=12)
    ax2.set_ylabel('Y (nm)', fontsize=12)
    ax2.set_title('FOV Boundaries', fontsize=14, fontweight='bold')
    ax2.set_xlim(xlim_nm)
    ax2.set_ylim(ylim_nm)
    ax2.set_aspect('equal')
    
    plt.suptitle('FOV Split Results', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = f"{output_dir}/mt3d_02_fov_overview_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    # ========== 各FOV独立密度图 ==========
    n_fovs = len(fovs)
    n_cols = min(n_fovs, 2)
    n_rows = (n_fovs + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 6*n_rows))
    fig.patch.set_facecolor('black')  # 黑色背景
    if n_fovs == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, fov in enumerate(fovs):
        ax = axes[i]
        ax.set_facecolor('black')
        pts = fov['global_points']
        color = colors[i % len(colors)]
        
        fov_xlim = [pts[:, 0].min()-0.3, pts[:, 0].max()+0.3]
        fov_ylim = [pts[:, 1].min()-0.3, pts[:, 1].max()+0.3]
        
        # 使用hot colormap（黑底红橙黄）
        H, xedges, yedges = create_density_map(pts[:, :2], bins=400, sigma=0.4,
                                                xlim=fov_xlim, ylim=fov_ylim)
        vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
        
        ax.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                  origin='lower', cmap='hot', aspect='equal',
                  norm=PowerNorm(gamma=0.4, vmin=0, vmax=vmax))
        
        ax.set_xlabel('X (μm)', fontsize=10, color='white')
        ax.set_ylabel('Y (μm)', fontsize=10, color='white')
        ax.set_title(f'FOV {i}: {len(pts):,} localizations', fontsize=11, 
                    fontweight='bold', color='white')
        ax.tick_params(colors='white')
        
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)
    
    for i in range(n_fovs, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Individual FOV Density Maps', fontsize=14, fontweight='bold', y=1.01, color='white')
    plt.tight_layout()
    
    save_path = f"{output_dir}/mt3d_03_fov_individual_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='black')
    print(f"  Saved: {save_path}")
    plt.close()


def visualize_fusion_result(ground_truth: Dict, fused_points: np.ndarray, 
                           output_dir: str, timestamp: str):
    """可视化融合结果 - 匹配用户参考图片风格"""
    gt_pts = ground_truth['points']
    
    xlim = [min(gt_pts[:, 0].min(), fused_points[:, 0].min()) - 0.5,
            max(gt_pts[:, 0].max(), fused_points[:, 0].max()) + 0.5]
    ylim = [min(gt_pts[:, 1].min(), fused_points[:, 1].min()) - 0.5,
            max(gt_pts[:, 1].max(), fused_points[:, 1].max()) + 0.5]
    
    # 2行3列布局
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    fig.patch.set_facecolor('white')
    
    # 下采样用于散点图显示
    n_sample = 80000
    if len(gt_pts) > n_sample:
        gt_idx = np.random.choice(len(gt_pts), n_sample, replace=False)
        gt_sample = gt_pts[gt_idx]
    else:
        gt_sample = gt_pts
    
    if len(fused_points) > n_sample:
        fused_idx = np.random.choice(len(fused_points), n_sample, replace=False)
        fused_sample = fused_points[fused_idx]
    else:
        fused_sample = fused_points
    
    # ========== 第一行：散点图 ==========
    # 原始数据（红色）
    axes[0, 0].scatter(gt_sample[:, 0], gt_sample[:, 1], c='#DC143C', s=0.3, alpha=0.6)
    axes[0, 0].set_xlabel('X (μm)', fontsize=11)
    axes[0, 0].set_ylabel('Y (μm)', fontsize=11)
    axes[0, 0].set_title(f'Original ({len(gt_pts):,} locs)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlim(xlim)
    axes[0, 0].set_ylim(ylim)
    axes[0, 0].set_aspect('equal')
    
    # 融合结果（蓝色）
    axes[0, 1].scatter(fused_sample[:, 0], fused_sample[:, 1], c='#1E90FF', s=0.3, alpha=0.6)
    axes[0, 1].set_xlabel('X (μm)', fontsize=11)
    axes[0, 1].set_ylabel('Y (μm)', fontsize=11)
    axes[0, 1].set_title(f'Fused ({len(fused_points):,} locs)', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlim(xlim)
    axes[0, 1].set_ylim(ylim)
    axes[0, 1].set_aspect('equal')
    
    # Overlay（红色+蓝色叠加）
    axes[0, 2].scatter(gt_sample[:, 0], gt_sample[:, 1], c='#DC143C', s=0.3, alpha=0.4, label='Original')
    axes[0, 2].scatter(fused_sample[:, 0], fused_sample[:, 1], c='#1E90FF', s=0.3, alpha=0.4, label='Fused')
    axes[0, 2].set_xlabel('X (μm)', fontsize=11)
    axes[0, 2].set_ylabel('Y (μm)', fontsize=11)
    axes[0, 2].set_title('Overlay', fontsize=12, fontweight='bold')
    axes[0, 2].legend(loc='upper right', markerscale=8)
    axes[0, 2].set_xlim(xlim)
    axes[0, 2].set_ylim(ylim)
    axes[0, 2].set_aspect('equal')
    
    # ========== 第二行：密度图 + 误差分布 ==========
    # 原始密度图（黑底hot colormap）
    axes[1, 0].set_facecolor('black')
    H_gt, xedges, yedges = create_density_map(gt_pts[:, :2], bins=600, sigma=0.5,
                                               xlim=xlim, ylim=ylim)
    vmax = np.percentile(H_gt[H_gt > 0], 99.5) if np.any(H_gt > 0) else 1
    axes[1, 0].imshow(H_gt, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                      origin='lower', cmap='hot', aspect='equal',
                      norm=PowerNorm(gamma=0.45, vmin=0, vmax=vmax))
    axes[1, 0].set_xlabel('X (μm)', fontsize=11)
    axes[1, 0].set_ylabel('Y (μm)', fontsize=11)
    axes[1, 0].set_title('Original Density', fontsize=12, fontweight='bold')
    
    # 融合密度图
    axes[1, 1].set_facecolor('black')
    H_fused, _, _ = create_density_map(fused_points[:, :2], bins=600, sigma=0.5,
                                        xlim=xlim, ylim=ylim)
    vmax = np.percentile(H_fused[H_fused > 0], 99.5) if np.any(H_fused > 0) else 1
    axes[1, 1].imshow(H_fused, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                      origin='lower', cmap='hot', aspect='equal',
                      norm=PowerNorm(gamma=0.45, vmin=0, vmax=vmax))
    axes[1, 1].set_xlabel('X (μm)', fontsize=11)
    axes[1, 1].set_ylabel('Y (μm)', fontsize=11)
    axes[1, 1].set_title('Fused Density', fontsize=12, fontweight='bold')
    
    # 误差分布直方图
    # 计算最近邻误差
    tree = KDTree(gt_pts)
    distances, _ = tree.query(fused_points, k=1)
    errors_nm = distances * 1000  # 转为nm
    median_error = np.median(errors_nm)
    
    axes[1, 2].hist(errors_nm, bins=100, color='#4169E1', alpha=0.7, edgecolor='black', linewidth=0.5)
    axes[1, 2].axvline(median_error, color='red', linestyle='--', linewidth=2, 
                       label=f'Median: {median_error:.1f} nm')
    axes[1, 2].set_xlabel('Distance (nm)', fontsize=11)
    axes[1, 2].set_ylabel('Count', fontsize=11)
    axes[1, 2].set_title('Alignment Error', fontsize=12, fontweight='bold')
    axes[1, 2].legend(loc='upper right')
    axes[1, 2].ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    sample_name = ground_truth.get('metadata', {}).get('sample_name', '3D Microtubules')
    plt.suptitle(f'{sample_name} - Accuracy Comparison', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    save_path = f"{output_dir}/mt3d_04_fusion_comparison_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()


def visualize_metrics(metrics, ground_truth: Dict, fused_points: np.ndarray,
                     output_dir: str, timestamp: str):
    """可视化评估指标"""
    gt_pts = ground_truth['points']
    
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor('white')
    
    # 创建网格布局
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.35)
    
    # ========== 1. 距离指标柱状图 ==========
    ax1 = fig.add_subplot(gs[0, 0])
    distance_names = ['RMSE', 'MAE', 'Hausdorff']
    distance_values = [metrics.rmse * 1000, metrics.mae * 1000, metrics.hausdorff * 1000]  # nm
    colors1 = ['#3498db', '#2ecc71', '#e74c3c']
    
    bars1 = ax1.bar(distance_names, distance_values, color=colors1, edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Distance (nm)', fontsize=11)
    ax1.set_title('Distance Metrics', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, max(distance_values) * 1.3)
    
    for bar, val in zip(bars1, distance_values):
        ax1.annotate(f'{val:.1f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha='center', fontsize=11, fontweight='bold')
    
    # ========== 2. 检测指标柱状图 ==========
    ax2 = fig.add_subplot(gs[0, 1])
    detect_names = ['Precision', 'Recall', 'F1-Score']
    detect_values = [metrics.precision * 100, metrics.recall * 100, metrics.f1_score * 100]
    colors2 = ['#9b59b6', '#f39c12', '#1abc9c']
    
    bars2 = ax2.bar(detect_names, detect_values, color=colors2, edgecolor='black', linewidth=1.2)
    ax2.set_ylabel('Percentage (%)', fontsize=11)
    ax2.set_title('Detection Metrics', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, 110)
    
    for bar, val in zip(bars2, detect_values):
        ax2.annotate(f'{val:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha='center', fontsize=11, fontweight='bold')
    
    # ========== 3. 点云统计 ==========
    ax3 = fig.add_subplot(gs[0, 2])
    stat_names = ['Original', 'Fused', 'Final']
    n_original = metrics.details.get('total_original_points', len(gt_pts))
    n_fused = metrics.details['n_fused_points']
    n_gt = metrics.details['n_gt_points']
    stat_values = [n_gt, n_original, n_fused]
    colors3 = ['#c0392b', '#27ae60', '#2980b9']
    
    bars3 = ax3.bar(stat_names, stat_values, color=colors3, edgecolor='black', linewidth=1.2)
    ax3.set_ylabel('Number of Points', fontsize=11)
    ax3.set_title('Point Statistics', fontsize=13, fontweight='bold')
    ax3.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    for bar, val in zip(bars3, stat_values):
        ax3.annotate(f'{val:,}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha='center', fontsize=10, fontweight='bold')
    
    # ========== 4. 压缩率饼图 ==========
    ax4 = fig.add_subplot(gs[0, 3])
    compression = metrics.details.get('compression_ratio', n_fused / n_original * 100)
    sizes = [compression, 100 - compression]
    labels = [f'Retained\n{compression:.1f}%', f'Removed\n{100-compression:.1f}%']
    colors4 = ['#2ecc71', '#e74c3c']
    explode = (0.05, 0)
    
    ax4.pie(sizes, explode=explode, labels=labels, colors=colors4, autopct='',
            shadow=True, startangle=90)
    ax4.set_title('Compression Ratio', fontsize=13, fontweight='bold')
    
    # ========== 5. XYZ方向误差分布 ==========
    # 计算误差
    tree = KDTree(gt_pts)
    _, indices = tree.query(fused_points, k=1)
    errors = (fused_points - gt_pts[indices]) * 1000  # nm
    
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.hist(errors[:, 0], bins=80, color='#e74c3c', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax5.axvline(np.mean(errors[:, 0]), color='black', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(errors[:, 0]):.1f} nm')
    ax5.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
    ax5.set_xlabel('X Error (nm)', fontsize=11)
    ax5.set_ylabel('Count', fontsize=11)
    ax5.set_title(f'X Error Distribution (σ={np.std(errors[:, 0]):.1f} nm)', fontsize=12, fontweight='bold')
    ax5.legend(loc='upper right')
    ax5.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    ax6 = fig.add_subplot(gs[1, 1])
    ax6.hist(errors[:, 1], bins=80, color='#2ecc71', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax6.axvline(np.mean(errors[:, 1]), color='black', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(errors[:, 1]):.1f} nm')
    ax6.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
    ax6.set_xlabel('Y Error (nm)', fontsize=11)
    ax6.set_ylabel('Count', fontsize=11)
    ax6.set_title(f'Y Error Distribution (σ={np.std(errors[:, 1]):.1f} nm)', fontsize=12, fontweight='bold')
    ax6.legend(loc='upper right')
    ax6.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    ax7 = fig.add_subplot(gs[1, 2])
    ax7.hist(errors[:, 2], bins=80, color='#3498db', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax7.axvline(np.mean(errors[:, 2]), color='black', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(errors[:, 2]):.1f} nm')
    ax7.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
    ax7.set_xlabel('Z Error (nm)', fontsize=11)
    ax7.set_ylabel('Count', fontsize=11)
    ax7.set_title(f'Z Error Distribution (σ={np.std(errors[:, 2]):.1f} nm)', fontsize=12, fontweight='bold')
    ax7.legend(loc='upper right')
    ax7.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    # ========== 6. 总误差分布 ==========
    ax8 = fig.add_subplot(gs[1, 3])
    total_errors = np.linalg.norm(errors, axis=1)
    ax8.hist(total_errors, bins=80, color='#9b59b6', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax8.axvline(np.mean(total_errors), color='black', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(total_errors):.1f} nm')
    ax8.axvline(np.median(total_errors), color='red', linestyle=':', linewidth=2,
                label=f'Median: {np.median(total_errors):.1f} nm')
    ax8.set_xlabel('3D Distance (nm)', fontsize=11)
    ax8.set_ylabel('Count', fontsize=11)
    ax8.set_title(f'Total Error (RMSE={metrics.rmse*1000:.1f} nm)', fontsize=12, fontweight='bold')
    ax8.legend(loc='upper right')
    ax8.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    plt.suptitle('Evaluation Metrics Summary', fontsize=16, fontweight='bold', y=0.98)
    
    save_path = f"{output_dir}/mt3d_06_metrics_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()


def visualize_pipeline_summary(ground_truth: Dict, fovs: List[Dict], 
                               fused_points: np.ndarray, output_dir: str, timestamp: str):
    """生成流水线总结图"""
    gt_pts = ground_truth['points']
    
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor('white')
    
    gs = fig.add_gridspec(2, 4, hspace=0.25, wspace=0.25)
    
    xlim = [gt_pts[:, 0].min()-0.5, gt_pts[:, 0].max()+0.5]
    ylim = [gt_pts[:, 1].min()-0.5, gt_pts[:, 1].max()+0.5]
    
    # 原始数据
    ax1 = fig.add_subplot(gs[0, 0:2])
    H, xedges, yedges = create_density_map(gt_pts[:, :2], bins=500, sigma=0.4,
                                            xlim=xlim, ylim=ylim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    ax1.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
               origin='lower', cmap='gray_r', aspect='equal',
               norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
    ax1.set_xlabel('X (μm)', fontsize=10)
    ax1.set_ylabel('Y (μm)', fontsize=10)
    ax1.set_title(f'1. Original Data\n({len(gt_pts)} localizations)', fontsize=12, fontweight='bold')
    
    # FOVs
    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']
    for i in range(min(4, len(fovs))):
        row = i // 2
        col = 2 + i % 2
        ax = fig.add_subplot(gs[row, col])
        pts = fovs[i]['global_points']
        
        fov_xlim = [pts[:, 0].min()-0.3, pts[:, 0].max()+0.3]
        fov_ylim = [pts[:, 1].min()-0.3, pts[:, 1].max()+0.3]
        
        H, xedges, yedges = create_density_map(pts[:, :2], bins=350, sigma=0.4,
                                                xlim=fov_xlim, ylim=fov_ylim)
        vmax = np.percentile(H[H > 0], 98) if np.any(H > 0) else 1
        ax.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                  origin='lower', cmap='gray_r', aspect='equal',
                  norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
        
        ax.set_xlabel('X (μm)', fontsize=9)
        ax.set_ylabel('Y (μm)', fontsize=9)
        ax.set_title(f'2. FOV {i}\n({len(pts)} pts)', fontsize=11, fontweight='bold')
        
        for spine in ax.spines.values():
            spine.set_edgecolor(colors[i])
            spine.set_linewidth(2.5)
    
    # 融合结果
    ax6 = fig.add_subplot(gs[1, 0:2])
    H, xedges, yedges = create_density_map(fused_points[:, :2], bins=500, sigma=0.4,
                                            xlim=xlim, ylim=ylim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    ax6.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
               origin='lower', cmap='gray_r', aspect='equal',
               norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
    ax6.set_xlabel('X (μm)', fontsize=10)
    ax6.set_ylabel('Y (μm)', fontsize=10)
    ax6.set_title(f'3. Fused Result\n({len(fused_points)} localizations)', fontsize=12, fontweight='bold')
    
    plt.suptitle('3D Microtubules Point Cloud Stitching Pipeline', 
                fontsize=16, fontweight='bold', y=0.98)
    
    fig.text(0.48, 0.52, '→', fontsize=36, ha='center', va='center', 
             transform=fig.transFigure, color='#333333')
    fig.text(0.48, 0.47, 'Segmentation', fontsize=11, ha='center', va='center',
             transform=fig.transFigure)
    
    fig.text(0.75, 0.52, '↓', fontsize=36, ha='center', va='center',
             transform=fig.transFigure, color='#333333')
    fig.text(0.82, 0.52, 'Registration\n& Fusion', fontsize=11, ha='center', va='center',
             transform=fig.transFigure)
    
    save_path = f"{output_dir}/mt3d_05_pipeline_summary_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()


def run_pipeline():
    """运行完整流水线"""
    
    print("=" * 70)
    print("3D Microtubules Point Cloud Stitching Pipeline")
    print("=" * 70)
    
    # 创建输出目录
    output_dir = "results/mt3d_visualization"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # =========================================================================
    # Step 1: 加载数据
    # =========================================================================
    print("\n[Step 1] Loading 3D Microtubules Dataset...")
    
    loader = MT3DLoader()
    samples = loader.list_samples()
    print(f"  Available samples: {samples}")
    
    # 使用第一个样本 - 使用全部原始数据
    sample_name = samples[0]
    dataset = loader.load_sample(sample_name, max_points=None)  # 不限制，使用全部1,424,236个点
    
    # =========================================================================
    # Step 2: 可视化原始数据
    # =========================================================================
    print("\n[Step 2] Visualizing original data...")
    visualize_dataset(dataset, output_dir, timestamp, f"{sample_name} - ")
    
    # =========================================================================
    # Step 3: FOV分割
    # =========================================================================
    print("\n[Step 3] FOV Segmentation...")
    
    fov_gen = FOVGenerator(grid=(2, 2), overlap=0.15)  # 15%重叠度
    original_fovs, ground_truth = fov_gen.split_fovs(dataset)
    
    # =========================================================================
    # Step 4: 应用扰动
    # =========================================================================
    print("\n[Step 4] Applying perturbations...")
    perturbed_fovs = fov_gen.apply_perturbations(original_fovs)
    
    # 可视化FOV
    print("\n[Step 5] Visualizing FOVs...")
    visualize_fovs(perturbed_fovs, ground_truth, output_dir, timestamp)
    
    # =========================================================================
    # Step 6: 配准 (使用已知参数)
    # =========================================================================
    print("\n[Step 6] Registration (using known perturbation parameters)...")
    
    registered_fovs = []
    for i, fov in enumerate(perturbed_fovs):
        perturbation = fov.get('perturbation', {})
        
        z_shift = perturbation.get('z_shift', 0)
        scale = perturbation.get('scale', 1.0)
        rot_angles = perturbation.get('rotation_angles', None)
        
        pts = fov['global_points'].copy()
        center = np.mean(pts, axis=0)
        
        # 逆变换
        if rot_angles is not None and np.any(rot_angles):
            rot_inv = Rotation.from_euler('xyz', -np.deg2rad(rot_angles))
            pts = (pts - center) @ rot_inv.as_matrix().T + center
        
        if abs(scale - 1.0) > 1e-6:
            pts = (pts - center) / scale + center
        
        pts[:, 2] -= z_shift
        
        fov_copy = fov.copy()
        fov_copy['registered_points'] = pts
        registered_fovs.append(fov_copy)
        
        print(f"  FOV {i}: corrected z_shift={z_shift:.3f}μm, scale={scale:.4f}")
    
    # =========================================================================
    # Step 7: 不确定度建模和融合（只在重叠区域去重）
    # =========================================================================
    print("\n[Step 7] Uncertainty modeling and overlap-only fusion...")
    
    uncertainty_model = AnisotropicUncertainty()
    
    # 收集所有FOV的点和不确定度，并标记来源
    all_points = []
    all_covariances = []
    all_fov_ids = []  # 标记每个点来自哪个FOV
    all_bounds = []   # 记录每个FOV的边界
    
    for i, fov in enumerate(registered_fovs):
        pts = fov['registered_points']
        unc = original_fovs[i]['uncertainty']
        
        estimates = uncertainty_model.estimate_uncertainty(pts, unc)
        covs = np.array([e.covariance for e in estimates])
        
        all_points.append(pts)
        all_covariances.append(covs)
        all_fov_ids.append(np.full(len(pts), i))
        all_bounds.append(fov['bounds'])
    
    merged_points = np.vstack(all_points)
    merged_covs = np.vstack(all_covariances)
    merged_fov_ids = np.concatenate(all_fov_ids)
    
    print(f"  Merged points: {len(merged_points)}")
    
    # 识别重叠区域：点在多个FOV边界内
    def is_in_overlap(point, bounds_list, fov_id):
        """检查点是否在其他FOV的边界内（即重叠区域）"""
        x, y, z = point
        for i, bounds in enumerate(bounds_list):
            if i == fov_id:
                continue
            # bounds = [x_min, x_max, y_min, y_max]
            if bounds[0] <= x <= bounds[1] and bounds[2] <= y <= bounds[3]:
                return True
        return False
    
    # 标记重叠区域的点
    overlap_mask = np.zeros(len(merged_points), dtype=bool)
    for i in range(len(merged_points)):
        overlap_mask[i] = is_in_overlap(merged_points[i], all_bounds, merged_fov_ids[i])
    
    n_overlap = overlap_mask.sum()
    n_non_overlap = (~overlap_mask).sum()
    print(f"  Overlap region points: {n_overlap} ({n_overlap/len(merged_points)*100:.1f}%)")
    print(f"  Non-overlap region points: {n_non_overlap} ({n_non_overlap/len(merged_points)*100:.1f}%)")
    
    # 分离重叠和非重叠区域的点
    overlap_points = merged_points[overlap_mask]
    overlap_covs = merged_covs[overlap_mask]
    non_overlap_points = merged_points[~overlap_mask]
    non_overlap_covs = merged_covs[~overlap_mask]
    
    # 只对重叠区域进行融合去重（使用互近邻校验）
    if len(overlap_points) > 0:
        fusion = ErrorAwareFusion()
        tree = KDTree(overlap_points)
        
        correspondence_threshold = 0.015  # 15nm阈值
        
        # ========== 互近邻校验（Mutual Nearest Neighbor） ==========
        print(f"  Using Mutual Nearest Neighbor (MNN) verification...")
        
        # Step 1: 找到每个点的最近邻
        distances, nearest_indices = tree.query(overlap_points, k=2)  # k=2因为第一个是自己
        nearest_neighbor = nearest_indices[:, 1]  # 排除自己
        nearest_distance = distances[:, 1]
        
        # Step 2: 互近邻校验 - 只有A->B且B->A才是有效对应
        mutual_pairs = set()
        for i in range(len(overlap_points)):
            j = nearest_neighbor[i]
            # 检查是否互为最近邻，且距离在阈值内
            if nearest_neighbor[j] == i and nearest_distance[i] < correspondence_threshold:
                pair = tuple(sorted([i, j]))
                mutual_pairs.add(pair)
        
        print(f"  Found {len(mutual_pairs)} mutual nearest neighbor pairs")
        
        # Step 3: 构建对应组（互近邻对合并为一组）
        groups = []
        used = set()
        
        # 先处理互近邻对
        for i, j in mutual_pairs:
            if i not in used and j not in used:
                groups.append([i, j])
                used.add(i)
                used.add(j)
        
        # 剩余的点各自成组（不参与融合）
        for i in range(len(overlap_points)):
            if i not in used:
                groups.append([i])
                used.add(i)
        
        n_fused_groups = sum(1 for g in groups if len(g) > 1)
        n_single_groups = sum(1 for g in groups if len(g) == 1)
        print(f"  Correspondence groups: {n_fused_groups} pairs + {n_single_groups} singles")
        
        fused_overlap_pts, fused_overlap_covs, _ = fusion.fuse_with_error_awareness(
            overlap_points, overlap_covs, groups
        )
        print(f"  Fused overlap points: {len(fused_overlap_pts)}")
    else:
        fused_overlap_pts = np.array([]).reshape(0, 3)
        fused_overlap_covs = np.array([]).reshape(0, 3, 3)
    
    # 合并：融合后的重叠点 + 原始非重叠点
    if len(fused_overlap_pts) > 0 and len(non_overlap_points) > 0:
        final_points = np.vstack([fused_overlap_pts, non_overlap_points])
        final_covs = np.vstack([fused_overlap_covs, non_overlap_covs])
    elif len(fused_overlap_pts) > 0:
        final_points = fused_overlap_pts
        final_covs = fused_overlap_covs
    else:
        final_points = non_overlap_points
        final_covs = non_overlap_covs
    
    print(f"  Final fused points: {len(final_points)}")
    
    # =========================================================================
    # Step 8: 统计（跳过全局去重，只保留重叠区域去重的结果）
    # =========================================================================
    print("\n[Step 8] Fusion Statistics...")
    
    n_removed = len(merged_points) - len(final_points)
    compression = len(final_points) / len(merged_points) * 100
    
    print(f"  Before fusion: {len(merged_points)}")
    print(f"  After fusion: {len(final_points)}")
    print(f"  Removed (overlap duplicates): {n_removed} ({n_removed/len(merged_points)*100:.1f}%)")
    print(f"  Retention rate: {compression:.1f}%")
    
    # =========================================================================
    # Step 9: 评估
    # =========================================================================
    print("\n[Step 9] Evaluation...")
    
    evaluator = ComprehensiveEvaluator()
    original_lists = [fov['points'] for fov in perturbed_fovs]
    
    metrics = evaluator.evaluate_full_pipeline(
        final_points, ground_truth['points'], original_lists,
        fused_covariances=final_covs
    )
    
    report = evaluator.generate_report(metrics)
    print(report)
    
    # =========================================================================
    # Step 10: 可视化结果
    # =========================================================================
    print("\n[Step 10] Generating visualizations...")
    
    visualize_fusion_result(ground_truth, final_points, output_dir, timestamp)
    visualize_metrics(metrics, ground_truth, final_points, output_dir, timestamp)
    visualize_pipeline_summary(ground_truth, perturbed_fovs, final_points, output_dir, timestamp)
    
    # 保存结果
    np.save(f"{output_dir}/ground_truth_{timestamp}.npy", ground_truth['points'])
    np.save(f"{output_dir}/fused_points_{timestamp}.npy", final_points)
    
    with open(f"{output_dir}/report_{timestamp}.txt", 'w', encoding='utf-8') as f:
        f.write(report)
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED!")
    print(f"All results saved to: {output_dir}/")
    print("=" * 70)
    
    # 列出生成的文件
    print("\nGenerated files:")
    for f in sorted(os.listdir(output_dir)):
        if timestamp in f:
            print(f"  - {f}")
    
    return {
        'ground_truth': ground_truth,
        'fused_points': final_points,
        'metrics': metrics
    }


if __name__ == "__main__":
    results = run_pipeline()

