"""
刚性配准算法模块

实现基于ICP的刚性点云配准
"""

import numpy as np
from typing import Tuple, Optional, Dict
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from dataclasses import dataclass
import yaml


@dataclass
class RegistrationResult:
    """配准结果数据结构"""
    transformation: np.ndarray      # 4x4变换矩阵
    rotation: np.ndarray            # 3x3旋转矩阵
    translation: np.ndarray         # 3x1平移向量
    scale: float                    # 尺度因子
    fitness: float                  # 配准质量(内点比例)
    rmse: float                     # 均方根误差
    iterations: int                 # 迭代次数
    converged: bool                 # 是否收敛


class RigidRegistration:
    """刚性配准基类"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化刚性配准器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.reg_config = self.config['registration']['rigid']
        
    def register(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        init_transform: Optional[np.ndarray] = None
    ) -> RegistrationResult:
        """
        执行刚性配准
        
        Args:
            source: 源点云 (N x 3)
            target: 目标点云 (M x 3)
            init_transform: 初始变换矩阵 (4 x 4)
            
        Returns:
            配准结果
        """
        raise NotImplementedError
        
    def transform_points(
        self, 
        points: np.ndarray, 
        transformation: np.ndarray
    ) -> np.ndarray:
        """
        应用变换矩阵
        
        Args:
            points: 输入点云 (N x 3)
            transformation: 4x4变换矩阵
            
        Returns:
            变换后的点云
        """
        N = len(points)
        homogeneous = np.hstack([points, np.ones((N, 1))])
        transformed = (transformation @ homogeneous.T).T
        return transformed[:, :3]


class ICPRegistration(RigidRegistration):
    """
    迭代最近点(ICP)配准算法
    
    实现点到点和点到面ICP变体
    """
    
    def __init__(
        self, 
        config_path: str = "config/config.yaml",
        use_point_to_plane: bool = False
    ):
        """
        初始化ICP配准器
        
        Args:
            config_path: 配置文件路径
            use_point_to_plane: 是否使用点到面ICP
        """
        super().__init__(config_path)
        self.use_point_to_plane = use_point_to_plane
        
    def _find_correspondences(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        max_dist: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        找到最近邻对应关系
        
        Args:
            source: 源点云
            target: 目标点云
            max_dist: 最大对应距离
            
        Returns:
            source_indices: 源点索引
            target_indices: 目标点索引
            distances: 对应距离
        """
        tree = KDTree(target)
        distances, indices = tree.query(source, k=1)
        
        # 过滤超过最大距离的对应
        valid_mask = distances < max_dist
        
        source_indices = np.where(valid_mask)[0]
        target_indices = indices[valid_mask]
        valid_distances = distances[valid_mask]
        
        return source_indices, target_indices, valid_distances
    
    def _compute_rigid_transform(
        self, 
        source_pts: np.ndarray, 
        target_pts: np.ndarray,
        weights: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算刚性变换（SVD方法）
        
        Args:
            source_pts: 源点
            target_pts: 目标点
            weights: 权重
            
        Returns:
            rotation: 3x3旋转矩阵
            translation: 3x1平移向量
        """
        if weights is None:
            weights = np.ones(len(source_pts))
        weights = weights / np.sum(weights)
        
        # 计算加权质心
        source_centroid = np.sum(weights[:, np.newaxis] * source_pts, axis=0)
        target_centroid = np.sum(weights[:, np.newaxis] * target_pts, axis=0)
        
        # 中心化
        source_centered = source_pts - source_centroid
        target_centered = target_pts - target_centroid
        
        # 加权协方差矩阵
        H = np.zeros((3, 3))
        for i in range(len(source_pts)):
            H += weights[i] * np.outer(source_centered[i], target_centered[i])
        
        # SVD分解
        U, S, Vt = np.linalg.svd(H)
        
        # 计算旋转矩阵
        R = Vt.T @ U.T
        
        # 处理反射情况
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
            
        # 计算平移
        t = target_centroid - R @ source_centroid
        
        return R, t
    
    def _compute_transform_with_scale(
        self, 
        source_pts: np.ndarray, 
        target_pts: np.ndarray,
        weights: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        计算带尺度的刚性变换（Umeyama算法）
        
        Args:
            source_pts: 源点
            target_pts: 目标点
            weights: 权重
            
        Returns:
            rotation: 3x3旋转矩阵
            translation: 3x1平移向量
            scale: 尺度因子
        """
        if weights is None:
            weights = np.ones(len(source_pts))
        weights = weights / np.sum(weights)
        
        # 计算加权质心
        source_centroid = np.sum(weights[:, np.newaxis] * source_pts, axis=0)
        target_centroid = np.sum(weights[:, np.newaxis] * target_pts, axis=0)
        
        # 中心化
        source_centered = source_pts - source_centroid
        target_centered = target_pts - target_centroid
        
        # 计算加权方差
        source_var = np.sum(weights * np.sum(source_centered**2, axis=1))
        
        # 加权协方差矩阵
        H = np.zeros((3, 3))
        for i in range(len(source_pts)):
            H += weights[i] * np.outer(source_centered[i], target_centered[i])
        
        # SVD分解
        U, S, Vt = np.linalg.svd(H)
        
        # 计算旋转矩阵
        R = Vt.T @ U.T
        
        # 处理反射情况
        if np.linalg.det(R) < 0:
            S[-1] *= -1
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        
        # 计算尺度
        scale = np.sum(S) / source_var if source_var > 0 else 1.0
        
        # 计算平移
        t = target_centroid - scale * R @ source_centroid
        
        return R, t, scale
    
    def register(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        init_transform: Optional[np.ndarray] = None,
        estimate_scale: bool = False,
        weights: Optional[np.ndarray] = None
    ) -> RegistrationResult:
        """
        执行ICP配准
        
        Args:
            source: 源点云 (N x 3)
            target: 目标点云 (M x 3)
            init_transform: 初始变换矩阵 (4 x 4)
            estimate_scale: 是否估计尺度
            weights: 源点权重（基于不确定度）
            
        Returns:
            配准结果
        """
        max_iterations = int(self.reg_config['max_iterations'])
        tolerance = float(self.reg_config['tolerance'])
        max_dist = float(self.reg_config['max_correspondence_distance'])
        
        # 初始化变换
        if init_transform is not None:
            current_transform = init_transform.copy()
        else:
            current_transform = np.eye(4)
            
        current_source = self.transform_points(source, current_transform)
        
        prev_rmse = float('inf')
        scale = 1.0
        converged = False
        
        for iteration in range(max_iterations):
            # 找对应关系
            src_idx, tgt_idx, distances = self._find_correspondences(
                current_source, target, max_dist
            )
            
            if len(src_idx) < 3:
                break
                
            # 计算RMSE
            rmse = np.sqrt(np.mean(distances**2))
            
            # 检查收敛
            if abs(prev_rmse - rmse) < tolerance:
                converged = True
                break
                
            prev_rmse = rmse
            
            # 获取对应点权重
            if weights is not None:
                corr_weights = weights[src_idx]
            else:
                corr_weights = None
            
            # 计算变换
            if estimate_scale:
                R, t, scale = self._compute_transform_with_scale(
                    current_source[src_idx],
                    target[tgt_idx],
                    corr_weights
                )
            else:
                R, t = self._compute_rigid_transform(
                    current_source[src_idx],
                    target[tgt_idx],
                    corr_weights
                )
                scale = 1.0
            
            # 更新变换矩阵
            delta_transform = np.eye(4)
            delta_transform[:3, :3] = scale * R
            delta_transform[:3, 3] = t
            
            current_transform = delta_transform @ current_transform
            current_source = self.transform_points(source, current_transform)
        
        # 最终评估
        src_idx, tgt_idx, distances = self._find_correspondences(
            current_source, target, max_dist
        )
        
        fitness = len(src_idx) / len(source)
        final_rmse = np.sqrt(np.mean(distances**2)) if len(distances) > 0 else float('inf')
        
        return RegistrationResult(
            transformation=current_transform,
            rotation=current_transform[:3, :3] / scale if scale != 0 else current_transform[:3, :3],
            translation=current_transform[:3, 3],
            scale=scale,
            fitness=fitness,
            rmse=final_rmse,
            iterations=iteration + 1,
            converged=converged
        )


class WeightedICPRegistration(ICPRegistration):
    """
    加权ICP配准
    
    根据定位不确定度对点进行加权
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        super().__init__(config_path)
        
    def compute_weights_from_uncertainty(
        self, 
        uncertainties: np.ndarray
    ) -> np.ndarray:
        """
        根据不确定度计算权重
        
        Args:
            uncertainties: 不确定度 (N x 3)
            
        Returns:
            权重数组
        """
        # 使用不确定度的逆作为权重
        total_uncertainty = np.sqrt(np.sum(uncertainties**2, axis=1))
        weights = 1.0 / (total_uncertainty + 1e-10)
        
        # 归一化
        weights = weights / np.sum(weights) * len(weights)
        
        return weights
    
    def register_with_uncertainty(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        source_uncertainty: np.ndarray,
        target_uncertainty: Optional[np.ndarray] = None,
        init_transform: Optional[np.ndarray] = None,
        estimate_scale: bool = True
    ) -> RegistrationResult:
        """
        考虑不确定度的ICP配准
        
        Args:
            source: 源点云
            target: 目标点云
            source_uncertainty: 源点不确定度
            target_uncertainty: 目标点不确定度
            init_transform: 初始变换
            estimate_scale: 是否估计尺度
            
        Returns:
            配准结果
        """
        weights = self.compute_weights_from_uncertainty(source_uncertainty)
        
        return self.register(
            source, target, 
            init_transform=init_transform,
            estimate_scale=estimate_scale,
            weights=weights
        )


class RANSACRegistration(RigidRegistration):
    """
    RANSAC鲁棒配准
    
    用于处理存在外点的情况
    """
    
    def __init__(
        self, 
        config_path: str = "config/config.yaml",
        n_samples: int = 3,
        n_iterations: int = 1000,
        inlier_threshold: float = 0.1
    ):
        """
        初始化RANSAC配准器
        
        Args:
            config_path: 配置文件路径
            n_samples: 每次采样点数
            n_iterations: 迭代次数
            inlier_threshold: 内点阈值
        """
        super().__init__(config_path)
        self.n_samples = n_samples
        self.n_iterations = n_iterations
        self.inlier_threshold = inlier_threshold
        
    def register(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        init_transform: Optional[np.ndarray] = None
    ) -> RegistrationResult:
        """
        执行RANSAC配准
        """
        best_transform = np.eye(4)
        best_inliers = 0
        best_rmse = float('inf')
        
        # 建立目标点KD树
        tree = KDTree(target)
        
        for _ in range(self.n_iterations):
            # 随机采样
            src_indices = np.random.choice(len(source), self.n_samples, replace=False)
            src_samples = source[src_indices]
            
            # 找最近邻
            _, tgt_indices = tree.query(src_samples)
            tgt_samples = target[tgt_indices]
            
            # 计算变换
            icp = ICPRegistration(self.config_path if hasattr(self, 'config_path') else "config/config.yaml")
            R, t = icp._compute_rigid_transform(src_samples, tgt_samples)
            
            # 构建变换矩阵
            transform = np.eye(4)
            transform[:3, :3] = R
            transform[:3, 3] = t
            
            # 评估内点
            transformed = self.transform_points(source, transform)
            distances, _ = tree.query(transformed)
            
            inliers = np.sum(distances < self.inlier_threshold)
            rmse = np.sqrt(np.mean(distances[distances < self.inlier_threshold]**2)) \
                   if inliers > 0 else float('inf')
            
            if inliers > best_inliers or (inliers == best_inliers and rmse < best_rmse):
                best_transform = transform
                best_inliers = inliers
                best_rmse = rmse
        
        # 使用内点进行精细配准
        transformed = self.transform_points(source, best_transform)
        distances, _ = tree.query(transformed)
        inlier_mask = distances < self.inlier_threshold
        
        return RegistrationResult(
            transformation=best_transform,
            rotation=best_transform[:3, :3],
            translation=best_transform[:3, 3],
            scale=1.0,
            fitness=best_inliers / len(source),
            rmse=best_rmse,
            iterations=self.n_iterations,
            converged=True
        )


if __name__ == "__main__":
    # 测试刚性配准
    np.random.seed(42)
    
    # 生成测试数据
    source = np.random.rand(100, 3) * 10
    
    # 应用已知变换
    true_angle = np.deg2rad(5)
    true_R = Rotation.from_euler('z', true_angle).as_matrix()
    true_t = np.array([0.5, 0.3, 0.2])
    
    target = (source @ true_R.T) + true_t
    target += np.random.randn(*target.shape) * 0.01  # 添加噪声
    
    # 配准
    icp = ICPRegistration()
    result = icp.register(source, target, estimate_scale=False)
    
    print(f"ICP配准结果:")
    print(f"  Fitness: {result.fitness:.4f}")
    print(f"  RMSE: {result.rmse:.4f}")
    print(f"  迭代次数: {result.iterations}")
    print(f"  收敛: {result.converged}")

