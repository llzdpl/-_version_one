"""
可视化模块

功能：
1. 3D点云可视化
2. 配准过程可视化
3. 融合结果可视化
4. 评估结果可视化
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import yaml

# 尝试导入可选的可视化库
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False


class PointCloudVisualizer:
    """点云可视化器"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化可视化器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.vis_config = self.config['visualization']
        self.colors = self.vis_config['colors']
        
    def plot_matplotlib(
        self, 
        points_list: List[np.ndarray],
        labels: List[str] = None,
        colors: List[str] = None,
        title: str = "3D Point Cloud",
        save_path: str = None,
        figsize: Tuple[int, int] = (12, 10)
    ):
        """
        使用Matplotlib绘制3D点云
        
        Args:
            points_list: 点云列表
            labels: 标签列表
            colors: 颜色列表
            title: 标题
            save_path: 保存路径
            figsize: 图片大小
        """
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        if labels is None:
            labels = [f'Point Cloud {i}' for i in range(len(points_list))]
        if colors is None:
            cmap = plt.cm.get_cmap('tab10')
            colors = [cmap(i % 10) for i in range(len(points_list))]
            
        for points, label, color in zip(points_list, labels, colors):
            ax.scatter(
                points[:, 0], points[:, 1], points[:, 2],
                c=[color], label=label, s=self.vis_config['point_size'], alpha=0.6
            )
            
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_zlabel('Z (μm)')
        ax.set_title(title)
        ax.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图片已保存到: {save_path}")
            
        plt.show()
        
    def plot_plotly(
        self, 
        points_list: List[np.ndarray],
        labels: List[str] = None,
        colors: List[str] = None,
        title: str = "3D Point Cloud",
        save_path: str = None,
        show_uncertainty: bool = False,
        covariances: List[np.ndarray] = None
    ):
        """
        使用Plotly绘制交互式3D点云
        
        Args:
            points_list: 点云列表
            labels: 标签列表
            colors: 颜色列表
            title: 标题
            save_path: 保存路径
            show_uncertainty: 是否显示不确定度
            covariances: 协方差矩阵列表
        """
        if not PLOTLY_AVAILABLE:
            print("Plotly不可用，使用Matplotlib代替")
            return self.plot_matplotlib(points_list, labels, colors, title, save_path)
            
        if labels is None:
            labels = [f'Point Cloud {i}' for i in range(len(points_list))]
        if colors is None:
            colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
            colors = colors[:len(points_list)]
            
        fig = go.Figure()
        
        for idx, (points, label, color) in enumerate(zip(points_list, labels, colors)):
            # 主点云
            fig.add_trace(go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode='markers',
                name=label,
                marker=dict(
                    size=self.vis_config['point_size'],
                    color=color,
                    opacity=0.7
                )
            ))
            
            # 不确定度椭球
            if show_uncertainty and covariances is not None and idx < len(covariances):
                covs = covariances[idx]
                # 只显示部分点的椭球
                for i in range(0, min(50, len(points)), 10):
                    self._add_uncertainty_ellipsoid(
                        fig, points[i], covs[i], color, alpha=0.2
                    )
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X (μm)',
                yaxis_title='Y (μm)',
                zaxis_title='Z (μm)',
                aspectmode='data'
            ),
            legend=dict(x=0.02, y=0.98)
        )
        
        if save_path:
            if save_path.endswith('.html'):
                fig.write_html(save_path)
            else:
                fig.write_image(save_path)
            print(f"图片已保存到: {save_path}")
            
        fig.show()
        
    def _add_uncertainty_ellipsoid(
        self, 
        fig, 
        center: np.ndarray,
        covariance: np.ndarray,
        color: str,
        alpha: float = 0.3,
        n_points: int = 20
    ):
        """
        添加不确定度椭球
        
        Args:
            fig: Plotly图形对象
            center: 椭球中心
            covariance: 协方差矩阵
            color: 颜色
            alpha: 透明度
            n_points: 网格点数
        """
        # 特征分解
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        
        # 生成单位球
        u = np.linspace(0, 2 * np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)
        
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones(n_points), np.cos(v))
        
        # 变换到椭球
        for i in range(n_points):
            for j in range(n_points):
                point = np.array([x[i,j], y[i,j], z[i,j]])
                # 缩放和旋转
                scaled = point * np.sqrt(eigenvalues) * 2  # 2σ椭球
                rotated = eigenvectors @ scaled
                x[i,j] = rotated[0] + center[0]
                y[i,j] = rotated[1] + center[1]
                z[i,j] = rotated[2] + center[2]
        
        fig.add_trace(go.Surface(
            x=x, y=y, z=z,
            colorscale=[[0, color], [1, color]],
            showscale=False,
            opacity=alpha,
            showlegend=False
        ))
        
    def plot_registration_comparison(
        self, 
        source: np.ndarray,
        target: np.ndarray,
        transformed_source: np.ndarray,
        title: str = "Registration Comparison"
    ):
        """
        可视化配准前后对比
        
        Args:
            source: 原始源点云
            target: 目标点云
            transformed_source: 变换后的源点云
            title: 标题
        """
        if PLOTLY_AVAILABLE:
            fig = make_subplots(
                rows=1, cols=2,
                specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
                subplot_titles=['配准前', '配准后']
            )
            
            # 配准前
            fig.add_trace(
                go.Scatter3d(
                    x=source[:, 0], y=source[:, 1], z=source[:, 2],
                    mode='markers', name='Source',
                    marker=dict(size=2, color='blue', opacity=0.6)
                ),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter3d(
                    x=target[:, 0], y=target[:, 1], z=target[:, 2],
                    mode='markers', name='Target',
                    marker=dict(size=2, color='red', opacity=0.6)
                ),
                row=1, col=1
            )
            
            # 配准后
            fig.add_trace(
                go.Scatter3d(
                    x=transformed_source[:, 0], y=transformed_source[:, 1], z=transformed_source[:, 2],
                    mode='markers', name='Transformed Source',
                    marker=dict(size=2, color='green', opacity=0.6)
                ),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter3d(
                    x=target[:, 0], y=target[:, 1], z=target[:, 2],
                    mode='markers', name='Target',
                    marker=dict(size=2, color='red', opacity=0.6)
                ),
                row=1, col=2
            )
            
            fig.update_layout(title=title, height=600)
            fig.show()
        else:
            fig, axes = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': '3d'})
            
            # 配准前
            axes[0].scatter(source[:, 0], source[:, 1], source[:, 2], c='blue', s=1, alpha=0.6, label='Source')
            axes[0].scatter(target[:, 0], target[:, 1], target[:, 2], c='red', s=1, alpha=0.6, label='Target')
            axes[0].set_title('配准前')
            axes[0].legend()
            
            # 配准后
            axes[1].scatter(transformed_source[:, 0], transformed_source[:, 1], transformed_source[:, 2], 
                           c='green', s=1, alpha=0.6, label='Transformed')
            axes[1].scatter(target[:, 0], target[:, 1], target[:, 2], c='red', s=1, alpha=0.6, label='Target')
            axes[1].set_title('配准后')
            axes[1].legend()
            
            plt.suptitle(title)
            plt.tight_layout()
            plt.show()


class ResultVisualizer:
    """结果可视化器"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化结果可视化器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
    def plot_error_distribution(
        self, 
        errors: np.ndarray,
        title: str = "Error Distribution",
        save_path: str = None
    ):
        """
        绘制误差分布
        
        Args:
            errors: 误差数组
            title: 标题
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        labels = ['X Error', 'Y Error', 'Z Error']
        colors = ['#3498db', '#2ecc71', '#e74c3c']
        
        for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
            ax.hist(errors[:, i], bins=50, color=color, alpha=0.7, edgecolor='black')
            ax.axvline(np.mean(errors[:, i]), color='black', linestyle='--', 
                      label=f'Mean: {np.mean(errors[:, i]):.4f}')
            ax.axvline(np.mean(errors[:, i]) + np.std(errors[:, i]), color='gray', linestyle=':',
                      label=f'Std: {np.std(errors[:, i]):.4f}')
            ax.axvline(np.mean(errors[:, i]) - np.std(errors[:, i]), color='gray', linestyle=':')
            ax.set_xlabel(f'{label} (μm)')
            ax.set_ylabel('Count')
            ax.set_title(label)
            ax.legend()
            
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        plt.show()
        
    def plot_metrics_comparison(
        self, 
        metrics_dict: Dict[str, Dict],
        metric_names: List[str] = None,
        title: str = "Methods Comparison"
    ):
        """
        绘制不同方法的指标对比
        
        Args:
            metrics_dict: {方法名: {指标名: 值}}
            metric_names: 要比较的指标
            title: 标题
        """
        if metric_names is None:
            metric_names = ['rmse', 'mae', 'precision', 'recall', 'f1_score']
            
        methods = list(metrics_dict.keys())
        n_metrics = len(metric_names)
        
        fig, axes = plt.subplots(1, n_metrics, figsize=(4*n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]
            
        x = np.arange(len(methods))
        width = 0.6
        
        for i, (ax, metric) in enumerate(zip(axes, metric_names)):
            values = [metrics_dict[m].get(metric, 0) for m in methods]
            bars = ax.bar(x, values, width, color=plt.cm.viridis(i/n_metrics))
            
            ax.set_ylabel(metric.upper())
            ax.set_xticks(x)
            ax.set_xticklabels(methods, rotation=45, ha='right')
            ax.set_title(metric.upper())
            
            # 添加数值标签
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.annotate(f'{val:.3f}',
                           xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
                
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
        
    def plot_pr_curve(
        self, 
        precisions: np.ndarray,
        recalls: np.ndarray,
        title: str = "Precision-Recall Curve",
        save_path: str = None
    ):
        """
        绘制PR曲线
        
        Args:
            precisions: 精确率数组
            recalls: 召回率数组
            title: 标题
            save_path: 保存路径
        """
        plt.figure(figsize=(8, 6))
        plt.plot(recalls, precisions, 'b-', linewidth=2)
        plt.fill_between(recalls, precisions, alpha=0.2)
        
        # 计算AP
        sorted_indices = np.argsort(recalls)
        sorted_recalls = recalls[sorted_indices]
        sorted_precisions = precisions[sorted_indices]
        ap = np.trapz(sorted_precisions, sorted_recalls)
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'{title} (AP={ap:.3f})')
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        plt.show()
        
    def plot_fusion_process(
        self, 
        fov_points_list: List[np.ndarray],
        fused_points: np.ndarray,
        ground_truth: np.ndarray = None,
        title: str = "Fusion Process"
    ):
        """
        可视化融合过程
        
        Args:
            fov_points_list: 各视场点云列表
            fused_points: 融合后点云
            ground_truth: Ground truth（可选）
            title: 标题
        """
        if PLOTLY_AVAILABLE:
            n_fovs = len(fov_points_list)
            
            fig = go.Figure()
            
            # 各视场点云
            colors = plt.cm.tab10(np.linspace(0, 1, n_fovs))
            for i, (pts, color) in enumerate(zip(fov_points_list, colors)):
                fig.add_trace(go.Scatter3d(
                    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                    mode='markers', name=f'FOV {i}',
                    marker=dict(size=2, color=f'rgb({int(color[0]*255)},{int(color[1]*255)},{int(color[2]*255)})', 
                               opacity=0.4),
                    visible=True
                ))
            
            # 融合结果
            fig.add_trace(go.Scatter3d(
                x=fused_points[:, 0], y=fused_points[:, 1], z=fused_points[:, 2],
                mode='markers', name='Fused',
                marker=dict(size=3, color='green', opacity=0.8),
                visible=True
            ))
            
            # Ground truth
            if ground_truth is not None:
                fig.add_trace(go.Scatter3d(
                    x=ground_truth[:, 0], y=ground_truth[:, 1], z=ground_truth[:, 2],
                    mode='markers', name='Ground Truth',
                    marker=dict(size=2, color='red', opacity=0.3),
                    visible=True
                ))
            
            fig.update_layout(
                title=title,
                scene=dict(
                    xaxis_title='X (μm)',
                    yaxis_title='Y (μm)',
                    zaxis_title='Z (μm)'
                )
            )
            
            fig.show()
        else:
            print("Plotly不可用，使用简化的Matplotlib可视化")
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            # 各视场（使用不同颜色）
            for i, pts in enumerate(fov_points_list):
                ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, alpha=0.3, label=f'FOV {i}')
            
            # 融合结果
            ax.scatter(fused_points[:, 0], fused_points[:, 1], fused_points[:, 2],
                      s=3, c='green', alpha=0.8, label='Fused')
            
            # Ground truth
            if ground_truth is not None:
                ax.scatter(ground_truth[:, 0], ground_truth[:, 1], ground_truth[:, 2],
                          s=1, c='red', alpha=0.3, label='Ground Truth')
            
            ax.set_xlabel('X (μm)')
            ax.set_ylabel('Y (μm)')
            ax.set_zlabel('Z (μm)')
            ax.legend()
            ax.set_title(title)
            plt.show()


class InteractiveVisualizer:
    """交互式可视化器（使用Open3D）"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化交互式可视化器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
    def visualize_open3d(
        self, 
        points_list: List[np.ndarray],
        colors_list: List[Tuple[float, float, float]] = None,
        window_name: str = "Point Cloud Viewer"
    ):
        """
        使用Open3D进行交互式可视化
        
        Args:
            points_list: 点云列表
            colors_list: 颜色列表 (RGB, 0-1)
            window_name: 窗口名称
        """
        if not OPEN3D_AVAILABLE:
            print("Open3D不可用，无法进行交互式可视化")
            return
            
        if colors_list is None:
            colors_list = [
                (0.2, 0.8, 0.2),  # green
                (0.2, 0.6, 0.9),  # blue
                (0.9, 0.3, 0.2),  # red
                (0.9, 0.6, 0.1),  # orange
            ]
            
        pcds = []
        for i, points in enumerate(points_list):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            
            color = colors_list[i % len(colors_list)]
            pcd.paint_uniform_color(color)
            
            pcds.append(pcd)
            
        o3d.visualization.draw_geometries(
            pcds,
            window_name=window_name,
            width=1200,
            height=800
        )
        
    def visualize_with_normals(
        self, 
        points: np.ndarray,
        estimate_normals: bool = True,
        radius: float = 0.1,
        max_nn: int = 30
    ):
        """
        可视化带法向量的点云
        
        Args:
            points: 点云
            estimate_normals: 是否估计法向量
            radius: 法向量估计半径
            max_nn: 最大近邻数
        """
        if not OPEN3D_AVAILABLE:
            print("Open3D不可用")
            return
            
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        if estimate_normals:
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=radius, max_nn=max_nn
                )
            )
            
        o3d.visualization.draw_geometries([pcd], point_show_normal=True)


if __name__ == "__main__":
    # 测试可视化模块
    np.random.seed(42)
    
    # 生成测试数据
    n_points = 200
    
    # 模拟多个视场
    fov1 = np.random.rand(n_points, 3) * 5
    fov2 = np.random.rand(n_points, 3) * 5 + np.array([3, 0, 0])
    fov3 = np.random.rand(n_points, 3) * 5 + np.array([0, 3, 0])
    
    # 模拟融合结果
    fused = np.vstack([fov1, fov2, fov3])
    fused = fused[::2]  # 简化
    
    # Ground truth
    gt = np.random.rand(400, 3) * 8
    
    # 测试点云可视化
    visualizer = PointCloudVisualizer()
    
    print("测试Matplotlib可视化...")
    visualizer.plot_matplotlib(
        [fov1, fov2, fov3],
        labels=['FOV 1', 'FOV 2', 'FOV 3'],
        title="Multiple FOVs"
    )
    
    # 测试结果可视化
    result_viz = ResultVisualizer()
    
    # 模拟误差
    errors = np.random.randn(100, 3) * np.array([0.02, 0.02, 0.05])
    
    print("测试误差分布可视化...")
    result_viz.plot_error_distribution(errors, title="Localization Errors")
    
    # 模拟多方法对比
    metrics_dict = {
        'ICP': {'rmse': 0.045, 'mae': 0.032, 'precision': 0.92, 'recall': 0.88, 'f1_score': 0.90},
        'CPD': {'rmse': 0.038, 'mae': 0.028, 'precision': 0.94, 'recall': 0.91, 'f1_score': 0.925},
        'Hybrid': {'rmse': 0.035, 'mae': 0.025, 'precision': 0.95, 'recall': 0.93, 'f1_score': 0.94}
    }
    
    print("测试方法对比可视化...")
    result_viz.plot_metrics_comparison(metrics_dict, title="Registration Methods Comparison")

