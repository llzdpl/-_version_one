"""
定位不确定度建模模块

功能：
1. 各向异性不确定度建模
2. 配准误差传播
3. 不确定度融合与更新
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from scipy.linalg import sqrtm, inv
from scipy.stats import chi2
from dataclasses import dataclass
import yaml


@dataclass
class UncertaintyEstimate:
    """不确定度估计结果"""
    covariance: np.ndarray          # 协方差矩阵
    confidence_ellipsoid: Dict       # 置信椭球参数
    effective_sigma: float          # 等效标准差
    is_anisotropic: bool            # 是否各向异性


class UncertaintyModel:
    """不确定度建模基类"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化不确定度模型
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.unc_config = self.config['uncertainty']
        
    def estimate_uncertainty(
        self, 
        points: np.ndarray,
        sigma: Optional[np.ndarray] = None
    ) -> List[UncertaintyEstimate]:
        """
        估计点云的不确定度
        
        Args:
            points: 点云坐标
            sigma: 已知的不确定度（可选）
            
        Returns:
            不确定度估计列表
        """
        raise NotImplementedError
        
    def compute_confidence_ellipsoid(
        self, 
        covariance: np.ndarray,
        confidence: float = 0.95
    ) -> Dict:
        """
        计算置信椭球参数
        
        Args:
            covariance: 协方差矩阵
            confidence: 置信水平
            
        Returns:
            椭球参数字典
        """
        # 特征分解
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        
        # 确保特征值为正
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        
        # 卡方分布临界值
        chi2_val = chi2.ppf(confidence, df=3)
        
        # 半轴长度
        radii = np.sqrt(eigenvalues * chi2_val)
        
        return {
            'radii': radii,
            'axes': eigenvectors,
            'eigenvalues': eigenvalues,
            'chi2_threshold': chi2_val
        }


class AnisotropicUncertainty(UncertaintyModel):
    """
    各向异性不确定度模型
    
    考虑XY和Z方向不同的定位精度
    """
    
    def __init__(
        self, 
        config_path: str = "config/config.yaml",
        sigma_xy: Optional[float] = None,
        sigma_z: Optional[float] = None
    ):
        """
        初始化各向异性不确定度模型
        
        Args:
            config_path: 配置文件路径
            sigma_xy: XY方向标准差
            sigma_z: Z方向标准差
        """
        super().__init__(config_path)
        
        loc_config = self.config['data_generation']['localization']
        self.sigma_xy = sigma_xy or loc_config['sigma_xy']
        self.sigma_z = sigma_z or loc_config['sigma_z']
        
    def build_covariance_matrix(
        self, 
        sigma_xy: float, 
        sigma_z: float
    ) -> np.ndarray:
        """
        构建各向异性协方差矩阵
        
        Args:
            sigma_xy: XY方向标准差
            sigma_z: Z方向标准差
            
        Returns:
            3x3协方差矩阵
        """
        return np.diag([sigma_xy**2, sigma_xy**2, sigma_z**2])
    
    def estimate_uncertainty(
        self, 
        points: np.ndarray,
        sigma: Optional[np.ndarray] = None
    ) -> List[UncertaintyEstimate]:
        """
        估计各向异性不确定度
        
        Args:
            points: 点云坐标
            sigma: 已知不确定度 (N x 3) 或 (N x 2) [xy, z]
            
        Returns:
            不确定度估计列表
        """
        n_points = len(points)
        estimates = []
        
        for i in range(n_points):
            if sigma is not None:
                if sigma.shape[1] == 3:
                    s_xy = (sigma[i, 0] + sigma[i, 1]) / 2
                    s_z = sigma[i, 2]
                else:
                    s_xy = sigma[i, 0]
                    s_z = sigma[i, 1]
            else:
                s_xy = self.sigma_xy
                s_z = self.sigma_z
                
            cov = self.build_covariance_matrix(s_xy, s_z)
            ellipsoid = self.compute_confidence_ellipsoid(
                cov, self.unc_config['confidence_level']
            )
            
            # 等效标准差（几何平均）
            effective_sigma = (s_xy * s_xy * s_z) ** (1/3)
            
            estimates.append(UncertaintyEstimate(
                covariance=cov,
                confidence_ellipsoid=ellipsoid,
                effective_sigma=effective_sigma,
                is_anisotropic=abs(s_xy - s_z) > 1e-6
            ))
            
        return estimates
    
    def compute_weighted_average(
        self, 
        points: List[np.ndarray],
        covariances: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于不确定度的加权平均
        
        Args:
            points: 重复观测的点列表
            covariances: 对应的协方差矩阵列表
            
        Returns:
            融合点坐标, 融合后协方差
        """
        # 信息矩阵融合 (逆协方差加权)
        info_sum = np.zeros((3, 3))
        weighted_sum = np.zeros(3)
        
        for pt, cov in zip(points, covariances):
            info = inv(cov)
            info_sum += info
            weighted_sum += info @ pt
            
        # 融合后的协方差和均值
        fused_cov = inv(info_sum)
        fused_point = fused_cov @ weighted_sum
        
        return fused_point, fused_cov


class PropagatedUncertainty(UncertaintyModel):
    """
    配准误差传播模型
    
    将配准过程中的误差传播到点云不确定度
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化误差传播模型
        """
        super().__init__(config_path)
        
    def propagate_through_rigid_transform(
        self, 
        points: np.ndarray,
        covariances: np.ndarray,
        rotation: np.ndarray,
        rotation_uncertainty: Optional[np.ndarray] = None,
        translation_uncertainty: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        通过刚性变换传播不确定度
        
        Args:
            points: 原始点云
            covariances: 原始协方差矩阵 (N x 3 x 3)
            rotation: 旋转矩阵
            rotation_uncertainty: 旋转不确定度（角度标准差）
            translation_uncertainty: 平移不确定度
            
        Returns:
            传播后的协方差矩阵 (N x 3 x 3)
        """
        n_points = len(points)
        propagated_cov = np.zeros((n_points, 3, 3))
        
        for i in range(n_points):
            # 点坐标的不确定度通过旋转传播
            # Cov(R*x) = R * Cov(x) * R^T
            point_cov = covariances[i]
            rotated_cov = rotation @ point_cov @ rotation.T
            
            # 加入旋转不确定度（一阶近似）
            if rotation_uncertainty is not None:
                # 旋转误差对点坐标的影响
                pt = points[i]
                
                # 使用反对称矩阵表示小角度旋转
                # δ(R*x) ≈ [x]× * δθ, 其中[x]×是反对称矩阵
                skew = np.array([
                    [0, -pt[2], pt[1]],
                    [pt[2], 0, -pt[0]],
                    [-pt[1], pt[0], 0]
                ])
                
                # 旋转不确定度对协方差的贡献
                rot_cov_contrib = skew @ np.diag(rotation_uncertainty**2) @ skew.T
                rotated_cov += rot_cov_contrib
                
            # 加入平移不确定度
            if translation_uncertainty is not None:
                rotated_cov += np.diag(translation_uncertainty**2)
                
            propagated_cov[i] = rotated_cov
            
        return propagated_cov
    
    def propagate_through_nonrigid_transform(
        self, 
        points: np.ndarray,
        covariances: np.ndarray,
        displacement_field: np.ndarray,
        displacement_uncertainty: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        通过非刚性变换传播不确定度
        
        Args:
            points: 原始点云
            covariances: 原始协方差矩阵
            displacement_field: 位移场
            displacement_uncertainty: 位移场不确定度
            
        Returns:
            传播后的协方差矩阵
        """
        n_points = len(points)
        propagated_cov = covariances.copy()
        
        if displacement_uncertainty is not None:
            for i in range(n_points):
                # 位移场不确定度直接加到点的协方差
                disp_cov = np.diag(displacement_uncertainty[i]**2)
                propagated_cov[i] += disp_cov
                
        return propagated_cov
    
    def estimate_registration_uncertainty(
        self, 
        source: np.ndarray,
        target: np.ndarray,
        transformed_source: np.ndarray,
        residuals: Optional[np.ndarray] = None
    ) -> Dict:
        """
        从配准残差估计配准不确定度
        
        Args:
            source: 源点云
            target: 目标点云
            transformed_source: 变换后的源点云
            residuals: 配准残差
            
        Returns:
            配准不确定度参数
        """
        if residuals is None:
            # 计算残差
            from scipy.spatial import KDTree
            tree = KDTree(target)
            distances, _ = tree.query(transformed_source)
            residuals = distances
            
        # 估计整体配准误差
        rmse = np.sqrt(np.mean(residuals**2))
        
        # 估计各方向的残差分布
        # (简化：假设残差服从各向同性高斯分布)
        sigma_registration = rmse / np.sqrt(3)
        
        # 估计旋转不确定度（基于点云尺度）
        source_scale = np.std(source, axis=0)
        rotation_uncertainty = sigma_registration / np.mean(source_scale)
        
        return {
            'rmse': rmse,
            'sigma_registration': sigma_registration,
            'rotation_uncertainty': np.full(3, rotation_uncertainty),
            'translation_uncertainty': np.full(3, sigma_registration)
        }


class UncertaintyFusion:
    """
    不确定度融合策略
    
    融合多个视场重叠区域的点云及其不确定度
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化不确定度融合
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.aniso_model = AnisotropicUncertainty(config_path)
        self.propagation_model = PropagatedUncertainty(config_path)
        
    def fuse_overlapping_points(
        self, 
        points_list: List[np.ndarray],
        covariances_list: List[np.ndarray],
        correspondences: List[Tuple[int, int]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        融合重叠区域的对应点
        
        Args:
            points_list: 各视场点云列表
            covariances_list: 各视场协方差列表
            correspondences: 对应关系列表 [(view_idx, point_idx), ...]
            
        Returns:
            融合后的点云, 融合后的协方差
        """
        # 按对应组分组
        correspondence_groups = {}
        for i, corr in enumerate(correspondences):
            group_id = corr  # 简化：使用对应关系作为组ID
            if group_id not in correspondence_groups:
                correspondence_groups[group_id] = []
            correspondence_groups[group_id].append(i)
            
        fused_points = []
        fused_covariances = []
        
        for group_id, indices in correspondence_groups.items():
            # 收集该组的所有点和协方差
            group_points = []
            group_covs = []
            
            for idx in indices:
                view_idx, point_idx = correspondences[idx]
                group_points.append(points_list[view_idx][point_idx])
                group_covs.append(covariances_list[view_idx][point_idx])
            
            # 信息矩阵融合
            fused_pt, fused_cov = self.aniso_model.compute_weighted_average(
                group_points, group_covs
            )
            
            fused_points.append(fused_pt)
            fused_covariances.append(fused_cov)
            
        return np.array(fused_points), np.array(fused_covariances)
    
    def compute_mahalanobis_distance(
        self, 
        point1: np.ndarray,
        point2: np.ndarray,
        cov1: np.ndarray,
        cov2: np.ndarray
    ) -> float:
        """
        计算考虑不确定度的马氏距离
        
        Args:
            point1, point2: 两个点
            cov1, cov2: 对应的协方差矩阵
            
        Returns:
            马氏距离
        """
        diff = point1 - point2
        combined_cov = cov1 + cov2
        
        try:
            inv_cov = inv(combined_cov)
            dist = np.sqrt(diff @ inv_cov @ diff)
        except np.linalg.LinAlgError:
            # 协方差矩阵奇异，回退到欧氏距离
            dist = np.linalg.norm(diff)
            
        return dist
    
    def uncertainty_aware_matching(
        self, 
        points1: np.ndarray,
        points2: np.ndarray,
        cov1: np.ndarray,
        cov2: np.ndarray,
        threshold: float = 3.0  # 马氏距离阈值
    ) -> List[Tuple[int, int, float]]:
        """
        基于不确定度的点匹配
        
        Args:
            points1, points2: 两组点云
            cov1, cov2: 对应的协方差
            threshold: 匹配阈值（马氏距离）
            
        Returns:
            匹配列表 [(idx1, idx2, distance), ...]
        """
        matches = []
        
        for i, (p1, c1) in enumerate(zip(points1, cov1)):
            best_j = -1
            best_dist = float('inf')
            
            for j, (p2, c2) in enumerate(zip(points2, cov2)):
                dist = self.compute_mahalanobis_distance(p1, p2, c1, c2)
                
                if dist < threshold and dist < best_dist:
                    best_dist = dist
                    best_j = j
                    
            if best_j >= 0:
                matches.append((i, best_j, best_dist))
                
        return matches


if __name__ == "__main__":
    # 测试不确定度建模
    np.random.seed(42)
    
    # 生成测试数据
    points = np.random.rand(10, 3) * 5
    sigma = np.column_stack([
        np.full(10, 0.02),  # sigma_x
        np.full(10, 0.02),  # sigma_y
        np.full(10, 0.05)   # sigma_z
    ])
    
    # 测试各向异性不确定度
    aniso_model = AnisotropicUncertainty()
    estimates = aniso_model.estimate_uncertainty(points, sigma)
    
    print("各向异性不确定度估计:")
    print(f"  第一个点的协方差:\n{estimates[0].covariance}")
    print(f"  椭球半轴: {estimates[0].confidence_ellipsoid['radii']}")
    print(f"  等效标准差: {estimates[0].effective_sigma:.4f}")
    
    # 测试加权融合
    pt1 = np.array([1.0, 2.0, 3.0])
    pt2 = np.array([1.05, 1.95, 3.1])
    cov1 = np.diag([0.02**2, 0.02**2, 0.05**2])
    cov2 = np.diag([0.03**2, 0.03**2, 0.04**2])
    
    fused_pt, fused_cov = aniso_model.compute_weighted_average(
        [pt1, pt2], [cov1, cov2]
    )
    
    print(f"\n加权融合结果:")
    print(f"  原始点1: {pt1}")
    print(f"  原始点2: {pt2}")
    print(f"  融合点: {fused_pt}")
    print(f"  融合后标准差: {np.sqrt(np.diag(fused_cov))}")

