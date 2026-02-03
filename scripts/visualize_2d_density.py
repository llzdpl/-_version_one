"""
ZOLA-3D微管数据集 2D密度图可视化

包含:
1. 原始数据2D密度图
2. 分割的FOV图
3. 拼接结果2D密度图
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial import KDTree

# 设置随机种子
np.random.seed(42)

# 使用英文字体避免乱码
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 导入项目模块
from src.data_loader import create_real_benchmark, ZOLA3DLoader
from src.fusion.uncertainty_model import AnisotropicUncertainty
from src.fusion.gmm_fusion import ErrorAwareFusion
from src.deduplication.adaptive_dedup import AdaptiveDeduplication


def create_density_map(points, bins=500, sigma=0.8, xlim=None, ylim=None):
    """创建2D密度图"""
    if xlim is None:
        xlim = [points[:, 0].min(), points[:, 0].max()]
    if ylim is None:
        ylim = [points[:, 1].min(), points[:, 1].max()]
    
    # 创建2D直方图
    H, xedges, yedges = np.histogram2d(
        points[:, 0], points[:, 1],
        bins=bins,
        range=[xlim, ylim]
    )
    
    # 轻微高斯平滑
    H = gaussian_filter(H.T, sigma=sigma)
    
    return H, xedges, yedges


def plot_density_single(ax, points, title, bins=500, sigma=0.8, 
                        cmap='gray_r', xlim=None, ylim=None, colorbar=True,
                        gamma=0.4, vmax_percentile=99.5):
    """
    绘制单个密度图 - 清晰模式
    
    gamma: 幂次变换参数，<1使暗部更明显
    vmax_percentile: 最大值百分位数，避免过曝
    """
    H, xedges, yedges = create_density_map(points, bins, sigma, xlim, ylim)
    
    # 使用百分位数作为最大值，避免极值导致过曝
    vmax = np.percentile(H[H > 0], vmax_percentile) if np.any(H > 0) else 1
    vmin = 0
    
    # 使用幂次归一化，使对比度更好
    norm = PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
    
    im = ax.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                   origin='lower', cmap=cmap, norm=norm, aspect='equal',
                   interpolation='bilinear')
    
    ax.set_xlabel('X (um)', fontsize=11)
    ax.set_ylabel('Y (um)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    if colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.08)
        cbar = plt.colorbar(im, cax=cax)
        cbar.set_label('Density', fontsize=9)
    
    return im


def visualize_original_data(ground_truth, output_dir, timestamp):
    """可视化原始数据2D密度图"""
    print("\n[1] Generating original data 2D density maps...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor('white')
    
    # XY投影 - 使用深色背景风格
    plot_density_single(axes[0], ground_truth[:, :2], 
                       'Original Data - XY Projection',
                       bins=500, sigma=0.6, cmap='gray_r',
                       gamma=0.35, vmax_percentile=99)
    
    # XZ投影
    xz_points = ground_truth[:, [0, 2]]
    plot_density_single(axes[1], xz_points,
                       'Original Data - XZ Projection',
                       bins=500, sigma=0.6, cmap='gray_r',
                       gamma=0.35, vmax_percentile=99)
    axes[1].set_ylabel('Z (um)', fontsize=11)
    
    # YZ投影
    yz_points = ground_truth[:, [1, 2]]
    plot_density_single(axes[2], yz_points,
                       'Original Data - YZ Projection',
                       bins=500, sigma=0.6, cmap='gray_r',
                       gamma=0.35, vmax_percentile=99)
    axes[2].set_xlabel('Y (um)', fontsize=11)
    axes[2].set_ylabel('Z (um)', fontsize=11)
    
    plt.suptitle(f'ZOLA-3D Microtubule Dataset ({len(ground_truth)} localizations)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = f"{output_dir}/2d_01_original_data_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    return fig


def visualize_fov_segmentation(ground_truth, fovs, output_dir, timestamp):
    """可视化FOV分割"""
    print("\n[2] Generating FOV segmentation maps...")
    
    n_fovs = len(fovs)
    n_cols = min(n_fovs, 2)
    n_rows = (n_fovs + 1) // 2
    
    # 计算全局范围
    xlim = [ground_truth[:, 0].min() - 1, ground_truth[:, 0].max() + 1]
    ylim = [ground_truth[:, 1].min() - 1, ground_truth[:, 1].max() + 1]
    
    # ========== Figure 1: 全局视图 + FOV边界 ==========
    fig1, ax1 = plt.subplots(1, 1, figsize=(12, 10))
    fig1.patch.set_facecolor('white')
    
    # 绘制原始数据密度图作为背景
    H, xedges, yedges = create_density_map(ground_truth[:, :2], bins=500, sigma=0.5,
                                            xlim=xlim, ylim=ylim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    ax1.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
               origin='lower', cmap='gray_r', alpha=0.6, aspect='equal',
               norm=PowerNorm(gamma=0.4, vmin=0, vmax=vmax))
    
    # FOV颜色 - 使用更鲜艳的颜色
    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#17becf']
    
    for i, fov in enumerate(fovs):
        pts = fov['global_points']
        color = colors[i % len(colors)]
        
        # 绘制FOV点
        ax1.scatter(pts[:, 0], pts[:, 1], c=color, s=0.3, alpha=0.5, label=f'FOV {i} ({len(pts)} pts)')
        
        # 绘制FOV边界框
        x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
        x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
        rect = Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                         linewidth=2.5, edgecolor=color, facecolor='none',
                         linestyle='-')
        ax1.add_patch(rect)
        
        # 标注FOV编号
        ax1.text((x_min + x_max) / 2, y_max + 0.8, f'FOV {i}',
                ha='center', fontsize=12, fontweight='bold', color=color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax1.set_xlabel('X (um)', fontsize=12)
    ax1.set_ylabel('Y (um)', fontsize=12)
    ax1.set_title(f'Field of View Segmentation ({n_fovs} FOVs)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', markerscale=8, fontsize=10)
    ax1.set_xlim(xlim)
    ax1.set_ylim(ylim)
    
    plt.tight_layout()
    save_path = f"{output_dir}/2d_02_fov_overview_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    # ========== Figure 2: 各FOV密度图 ==========
    fig2, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows))
    fig2.patch.set_facecolor('white')
    if n_fovs == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, fov in enumerate(fovs):
        ax = axes[i]
        pts = fov['global_points']
        color = colors[i % len(colors)]
        
        # 计算FOV范围
        fov_xlim = [pts[:, 0].min() - 0.3, pts[:, 0].max() + 0.3]
        fov_ylim = [pts[:, 1].min() - 0.3, pts[:, 1].max() + 0.3]
        
        # 创建密度图
        H, xedges, yedges = create_density_map(pts[:, :2], bins=400, sigma=0.5,
                                                xlim=fov_xlim, ylim=fov_ylim)
        vmax = np.percentile(H[H > 0], 98) if np.any(H > 0) else 1
        
        im = ax.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                       origin='lower', cmap='gray_r', aspect='equal',
                       norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax),
                       interpolation='bilinear')
        
        ax.set_xlabel('X (um)', fontsize=11)
        ax.set_ylabel('Y (um)', fontsize=11)
        ax.set_title(f'FOV {i}: {len(pts)} localizations', fontsize=12, fontweight='bold')
        
        # 添加颜色条
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.08)
        plt.colorbar(im, cax=cax, label='Density')
        
        # 添加边框颜色
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)
    
    # 隐藏多余的子图
    for i in range(n_fovs, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Individual FOV Density Maps', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    save_path = f"{output_dir}/2d_03_fov_individual_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    # ========== Figure 3: FOV Z深度着色 ==========
    fig3, axes3 = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows))
    fig3.patch.set_facecolor('white')
    if n_fovs == 1:
        axes3 = [axes3]
    else:
        axes3 = axes3.flatten()
    
    for i, fov in enumerate(fovs):
        ax = axes3[i]
        pts = fov['global_points']
        
        # 按Z值着色 - 使用更清晰的颜色映射
        scatter = ax.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], 
                            s=0.5, cmap='RdYlBu_r', alpha=0.8,
                            vmin=pts[:, 2].min(), vmax=pts[:, 2].max())
        
        ax.set_xlabel('X (um)', fontsize=11)
        ax.set_ylabel('Y (um)', fontsize=11)
        ax.set_title(f'FOV {i}: Z-depth coloring', fontsize=12, fontweight='bold')
        ax.set_facecolor('#f0f0f0')
        
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.08)
        cbar = plt.colorbar(scatter, cax=cax)
        cbar.set_label('Z (um)', fontsize=10)
    
    for i in range(n_fovs, len(axes3)):
        axes3[i].set_visible(False)
    
    plt.suptitle('FOV Z-Depth Visualization', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    save_path = f"{output_dir}/2d_04_fov_zdepth_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    return fig1, fig2, fig3


def visualize_fusion_result(ground_truth, fused_points, output_dir, timestamp):
    """可视化拼接结果"""
    print("\n[3] Generating fusion result 2D density maps...")
    
    # 计算全局范围
    all_points = np.vstack([ground_truth, fused_points])
    xlim = [all_points[:, 0].min() - 0.5, all_points[:, 0].max() + 0.5]
    ylim = [all_points[:, 1].min() - 0.5, all_points[:, 1].max() + 0.5]
    
    # ========== Figure 1: Ground Truth vs Fused (XY) ==========
    fig1, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig1.patch.set_facecolor('white')
    
    # Ground Truth - 清晰的灰度图
    plot_density_single(axes[0], ground_truth[:, :2],
                       f'Ground Truth ({len(ground_truth)} pts)',
                       bins=500, sigma=0.5, cmap='gray_r',
                       xlim=xlim, ylim=ylim, gamma=0.35, vmax_percentile=99)
    
    # Fused Result
    plot_density_single(axes[1], fused_points[:, :2],
                       f'Fused Result ({len(fused_points)} pts)',
                       bins=500, sigma=0.5, cmap='gray_r',
                       xlim=xlim, ylim=ylim, gamma=0.35, vmax_percentile=99)
    
    # Overlay - 红绿通道
    H_gt, xedges, yedges = create_density_map(ground_truth[:, :2], bins=500, sigma=0.5,
                                               xlim=xlim, ylim=ylim)
    H_fused, _, _ = create_density_map(fused_points[:, :2], bins=500, sigma=0.5,
                                        xlim=xlim, ylim=ylim)
    
    # 归一化到0-1范围，使用幂次变换
    def norm_power(H, gamma=0.4, percentile=99):
        vmax = np.percentile(H[H > 0], percentile) if np.any(H > 0) else 1
        H_norm = np.clip(H / vmax, 0, 1)
        return np.power(H_norm, gamma)
    
    H_gt_norm = norm_power(H_gt)
    H_fused_norm = norm_power(H_fused)
    
    # 创建RGB图像 (GT为品红色, Fused为绿色, 重叠为白色)
    rgb_image = np.zeros((*H_gt.shape, 3))
    rgb_image[:, :, 0] = H_gt_norm       # Red channel - GT
    rgb_image[:, :, 1] = H_fused_norm    # Green channel - Fused
    rgb_image[:, :, 2] = H_gt_norm       # Blue channel - GT (makes magenta)
    
    axes[2].imshow(rgb_image, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                   origin='lower', aspect='equal')
    axes[2].set_xlabel('X (um)', fontsize=11)
    axes[2].set_ylabel('Y (um)', fontsize=11)
    axes[2].set_title('Overlay (Magenta=GT, Green=Fused, White=Match)', 
                     fontsize=12, fontweight='bold')
    
    plt.suptitle('Fusion Result Comparison - XY Projection', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    save_path = f"{output_dir}/2d_05_fusion_comparison_xy_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    # ========== Figure 2: XZ和YZ投影 ==========
    fig2, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig2.patch.set_facecolor('white')
    
    # XZ投影
    gt_xz = ground_truth[:, [0, 2]]
    fused_xz = fused_points[:, [0, 2]]
    xz_xlim = [min(gt_xz[:, 0].min(), fused_xz[:, 0].min()) - 0.5,
               max(gt_xz[:, 0].max(), fused_xz[:, 0].max()) + 0.5]
    xz_ylim = [min(gt_xz[:, 1].min(), fused_xz[:, 1].min()) - 0.2,
               max(gt_xz[:, 1].max(), fused_xz[:, 1].max()) + 0.2]
    
    plot_density_single(axes[0, 0], gt_xz, 'Ground Truth - XZ',
                       bins=500, sigma=0.5, cmap='gray_r',
                       xlim=xz_xlim, ylim=xz_ylim, gamma=0.35)
    axes[0, 0].set_ylabel('Z (um)', fontsize=11)
    
    plot_density_single(axes[0, 1], fused_xz, 'Fused Result - XZ',
                       bins=500, sigma=0.5, cmap='gray_r',
                       xlim=xz_xlim, ylim=xz_ylim, gamma=0.35)
    axes[0, 1].set_ylabel('Z (um)', fontsize=11)
    
    # XZ overlay
    H_gt_xz, xedges_xz, yedges_xz = create_density_map(gt_xz, bins=500, sigma=0.5,
                                                         xlim=xz_xlim, ylim=xz_ylim)
    H_fused_xz, _, _ = create_density_map(fused_xz, bins=500, sigma=0.5,
                                           xlim=xz_xlim, ylim=xz_ylim)
    H_gt_xz_norm = norm_power(H_gt_xz)
    H_fused_xz_norm = norm_power(H_fused_xz)
    rgb_xz = np.zeros((*H_gt_xz.shape, 3))
    rgb_xz[:, :, 0] = H_gt_xz_norm
    rgb_xz[:, :, 1] = H_fused_xz_norm
    rgb_xz[:, :, 2] = H_gt_xz_norm
    axes[0, 2].imshow(rgb_xz, extent=[xedges_xz[0], xedges_xz[-1], yedges_xz[0], yedges_xz[-1]],
                      origin='lower', aspect='equal')
    axes[0, 2].set_xlabel('X (um)', fontsize=11)
    axes[0, 2].set_ylabel('Z (um)', fontsize=11)
    axes[0, 2].set_title('XZ Overlay', fontsize=12, fontweight='bold')
    
    # YZ投影
    gt_yz = ground_truth[:, [1, 2]]
    fused_yz = fused_points[:, [1, 2]]
    yz_xlim = [min(gt_yz[:, 0].min(), fused_yz[:, 0].min()) - 0.5,
               max(gt_yz[:, 0].max(), fused_yz[:, 0].max()) + 0.5]
    yz_ylim = xz_ylim
    
    plot_density_single(axes[1, 0], gt_yz, 'Ground Truth - YZ',
                       bins=500, sigma=0.5, cmap='gray_r',
                       xlim=yz_xlim, ylim=yz_ylim, gamma=0.35)
    axes[1, 0].set_xlabel('Y (um)', fontsize=11)
    axes[1, 0].set_ylabel('Z (um)', fontsize=11)
    
    plot_density_single(axes[1, 1], fused_yz, 'Fused Result - YZ',
                       bins=500, sigma=0.5, cmap='gray_r',
                       xlim=yz_xlim, ylim=yz_ylim, gamma=0.35)
    axes[1, 1].set_xlabel('Y (um)', fontsize=11)
    axes[1, 1].set_ylabel('Z (um)', fontsize=11)
    
    # YZ overlay
    H_gt_yz, xedges_yz, yedges_yz = create_density_map(gt_yz, bins=500, sigma=0.5,
                                                         xlim=yz_xlim, ylim=yz_ylim)
    H_fused_yz, _, _ = create_density_map(fused_yz, bins=500, sigma=0.5,
                                           xlim=yz_xlim, ylim=yz_ylim)
    H_gt_yz_norm = norm_power(H_gt_yz)
    H_fused_yz_norm = norm_power(H_fused_yz)
    rgb_yz = np.zeros((*H_gt_yz.shape, 3))
    rgb_yz[:, :, 0] = H_gt_yz_norm
    rgb_yz[:, :, 1] = H_fused_yz_norm
    rgb_yz[:, :, 2] = H_gt_yz_norm
    axes[1, 2].imshow(rgb_yz, extent=[xedges_yz[0], xedges_yz[-1], yedges_yz[0], yedges_yz[-1]],
                      origin='lower', aspect='equal')
    axes[1, 2].set_xlabel('Y (um)', fontsize=11)
    axes[1, 2].set_ylabel('Z (um)', fontsize=11)
    axes[1, 2].set_title('YZ Overlay', fontsize=12, fontweight='bold')
    
    plt.suptitle('Fusion Result Comparison - All Projections', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    save_path = f"{output_dir}/2d_06_fusion_all_projections_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    # ========== Figure 3: 高分辨率细节对比 ==========
    fig3, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig3.patch.set_facecolor('white')
    
    # 选择一个有数据的区域进行放大
    x_center = (xlim[0] + xlim[1]) / 2
    y_center = (ylim[0] + ylim[1]) / 2
    zoom_size = 8  # μm
    zoom_xlim = [x_center - zoom_size/2, x_center + zoom_size/2]
    zoom_ylim = [y_center - zoom_size/2, y_center + zoom_size/2]
    
    # 筛选区域内的点
    gt_mask = ((ground_truth[:, 0] >= zoom_xlim[0]) & (ground_truth[:, 0] <= zoom_xlim[1]) &
               (ground_truth[:, 1] >= zoom_ylim[0]) & (ground_truth[:, 1] <= zoom_ylim[1]))
    fused_mask = ((fused_points[:, 0] >= zoom_xlim[0]) & (fused_points[:, 0] <= zoom_xlim[1]) &
                  (fused_points[:, 1] >= zoom_ylim[0]) & (fused_points[:, 1] <= zoom_ylim[1]))
    
    gt_zoom = ground_truth[gt_mask]
    fused_zoom = fused_points[fused_mask]
    
    if len(gt_zoom) > 50 and len(fused_zoom) > 50:
        plot_density_single(axes[0], gt_zoom[:, :2],
                           f'Ground Truth (zoomed, {len(gt_zoom)} pts)',
                           bins=300, sigma=0.4, cmap='gray_r',
                           xlim=zoom_xlim, ylim=zoom_ylim, gamma=0.3)
        
        plot_density_single(axes[1], fused_zoom[:, :2],
                           f'Fused Result (zoomed, {len(fused_zoom)} pts)',
                           bins=300, sigma=0.4, cmap='gray_r',
                           xlim=zoom_xlim, ylim=zoom_ylim, gamma=0.3)
        
        plt.suptitle(f'High Resolution Detail Comparison ({zoom_size}x{zoom_size} um region)', 
                    fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        
        save_path = f"{output_dir}/2d_07_fusion_detail_{timestamp}.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {save_path}")
    plt.close()
    
    return fig1, fig2


def visualize_pipeline_summary(ground_truth, perturbed_fovs, fused_points, output_dir, timestamp):
    """生成流水线总结图"""
    print("\n[4] Generating pipeline summary...")
    
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor('white')
    
    # 创建网格布局
    gs = fig.add_gridspec(2, 4, hspace=0.25, wspace=0.25)
    
    # 计算全局范围
    xlim = [ground_truth[:, 0].min() - 0.5, ground_truth[:, 0].max() + 0.5]
    ylim = [ground_truth[:, 1].min() - 0.5, ground_truth[:, 1].max() + 0.5]
    
    # 1. 原始数据 (大图)
    ax1 = fig.add_subplot(gs[0, 0:2])
    H, xedges, yedges = create_density_map(ground_truth[:, :2], bins=400, sigma=0.5,
                                            xlim=xlim, ylim=ylim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    ax1.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
               origin='lower', cmap='gray_r', aspect='equal',
               norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
    ax1.set_xlabel('X (um)', fontsize=10)
    ax1.set_ylabel('Y (um)', fontsize=10)
    ax1.set_title(f'1. Original Data\n({len(ground_truth)} localizations)', fontsize=12, fontweight='bold')
    
    # 2-5. 四个FOV
    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']
    for i in range(min(4, len(perturbed_fovs))):
        row = i // 2
        col = 2 + i % 2
        ax = fig.add_subplot(gs[row, col])
        pts = perturbed_fovs[i]['global_points']
        
        fov_xlim = [pts[:, 0].min() - 0.3, pts[:, 0].max() + 0.3]
        fov_ylim = [pts[:, 1].min() - 0.3, pts[:, 1].max() + 0.3]
        
        H, xedges, yedges = create_density_map(pts[:, :2], bins=300, sigma=0.5,
                                                xlim=fov_xlim, ylim=fov_ylim)
        vmax = np.percentile(H[H > 0], 98) if np.any(H > 0) else 1
        ax.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                  origin='lower', cmap='gray_r', aspect='equal',
                  norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
        
        ax.set_xlabel('X (um)', fontsize=9)
        ax.set_ylabel('Y (um)', fontsize=9)
        ax.set_title(f'2. FOV {i}\n({len(pts)} pts)', fontsize=11, fontweight='bold')
        
        for spine in ax.spines.values():
            spine.set_edgecolor(colors[i])
            spine.set_linewidth(2.5)
    
    # 6. 拼接结果 (大图)
    ax6 = fig.add_subplot(gs[1, 0:2])
    H, xedges, yedges = create_density_map(fused_points[:, :2], bins=400, sigma=0.5,
                                            xlim=xlim, ylim=ylim)
    vmax = np.percentile(H[H > 0], 99) if np.any(H > 0) else 1
    ax6.imshow(H, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
               origin='lower', cmap='gray_r', aspect='equal',
               norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax))
    ax6.set_xlabel('X (um)', fontsize=10)
    ax6.set_ylabel('Y (um)', fontsize=10)
    ax6.set_title(f'3. Fused Result\n({len(fused_points)} localizations)', fontsize=12, fontweight='bold')
    
    plt.suptitle('ZOLA-3D Microtubule Point Cloud Stitching Pipeline', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # 添加流程箭头
    fig.text(0.48, 0.52, '→', fontsize=36, ha='center', va='center', 
             transform=fig.transFigure, color='#333333')
    fig.text(0.48, 0.47, 'Segmentation', fontsize=11, ha='center', va='center',
             transform=fig.transFigure, color='#333333')
    
    fig.text(0.75, 0.52, '↓', fontsize=36, ha='center', va='center',
             transform=fig.transFigure, color='#333333')
    fig.text(0.82, 0.52, 'Registration\n& Fusion', fontsize=11, ha='center', va='center',
             transform=fig.transFigure, color='#333333')
    
    save_path = f"{output_dir}/2d_08_pipeline_summary_{timestamp}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {save_path}")
    plt.close()
    
    return fig


def run_visualization():
    """运行完整可视化"""
    
    print("=" * 70)
    print("ZOLA-3D Microtubule 2D Density Visualization")
    print("=" * 70)
    
    # 创建输出目录
    output_dir = "results/visualization"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 加载数据
    print("\n[0] Loading ZOLA-3D Dataset...")
    benchmark = create_real_benchmark(max_points=20000)
    
    ground_truth = benchmark['ground_truth']['points']
    original_fovs = benchmark['original_fovs']
    perturbed_fovs = benchmark['perturbed_fovs']
    
    print(f"  Ground Truth: {len(ground_truth)} points")
    print(f"  FOVs: {len(perturbed_fovs)}")
    
    # 执行配准和融合 (使用已知参数)
    print("\n[0.5] Running registration and fusion...")
    from scipy.spatial.transform import Rotation
    
    registered_fovs = []
    for i, fov in enumerate(perturbed_fovs):
        orig_fov = original_fovs[i]
        perturbation = fov.get('perturbation', {})
        
        z_shift = perturbation.get('z_shift', 0)
        scale = perturbation.get('scale', 1.0)
        rot_angles = perturbation.get('rotation_angles', None)
        
        pts = fov['global_points'].copy()
        center = np.mean(pts, axis=0)
        
        if rot_angles is not None and np.any(rot_angles):
            rot_inv = Rotation.from_euler('xyz', -np.deg2rad(rot_angles))
            pts = (pts - center) @ rot_inv.as_matrix().T + center
        
        if abs(scale - 1.0) > 1e-6:
            pts = (pts - center) / scale + center
        
        pts[:, 2] -= z_shift
        
        fov_copy = fov.copy()
        fov_copy['registered_points'] = pts
        registered_fovs.append(fov_copy)
    
    # 融合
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
    
    merged_points = np.vstack(all_points)
    merged_covs = np.vstack(all_covariances)
    
    fusion = ErrorAwareFusion()
    tree = KDTree(merged_points)
    groups = []
    used = set()
    for i in range(len(merged_points)):
        if i in used:
            continue
        neighbors = tree.query_ball_point(merged_points[i], 0.05)
        groups.append(neighbors)
        used.update(neighbors)
    
    fused_points, fused_covs, _ = fusion.fuse_with_error_awareness(merged_points, merged_covs, groups)
    
    # 去重
    deduplicator = AdaptiveDeduplication()
    dedup_result = deduplicator.deduplicate(fused_points, fused_covs)
    final_points = dedup_result.deduplicated_points
    
    print(f"  Fused points: {len(final_points)}")
    
    # 生成可视化
    visualize_original_data(ground_truth, output_dir, timestamp)
    visualize_fov_segmentation(ground_truth, perturbed_fovs, output_dir, timestamp)
    visualize_fusion_result(ground_truth, final_points, output_dir, timestamp)
    visualize_pipeline_summary(ground_truth, perturbed_fovs, final_points, output_dir, timestamp)
    
    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETED!")
    print(f"All images saved to: {output_dir}/")
    print("=" * 70)
    
    # 列出所有生成的文件
    print("\nGenerated files:")
    for f in sorted(os.listdir(output_dir)):
        if f.startswith('2d_') and timestamp in f:
            print(f"  - {f}")


if __name__ == "__main__":
    run_visualization()
