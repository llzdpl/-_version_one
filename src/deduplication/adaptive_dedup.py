"""
自适应阈值与3D去重模块

功能：
1. 自适应阈值去重
2. 基于密度的去重
3. 考虑不确定度的去重
4. 多尺度去重策略
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from scipy.spatial import KDTree
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import inv
from sklearn.cluster import DBSCAN
from dataclasses import dataclass
import yaml


@dataclass
class DeduplicationResult:
    """去重结果"""
    deduplicated_points: np.ndarray      # 去重后的点云
    deduplicated_covariances: np.ndarray  # 去重后的协方差
    cluster_labels: np.ndarray            # 聚类标签
    n_removed: int                        # 移除的点数
    n_clusters: int                       # 聚类数
    merge_info: List[Dict]                # 合并信息


class AdaptiveDeduplication:
    """
    自适应阈值去重
    
    根据局部点云密度和不确定度自适应调整去重阈值
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化自适应去重器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.dedup_config = self.config['deduplication']
        
    def compute_local_density(
        self, 
        points: np.ndarray,
        k: int = 10
    ) -> np.ndarray:
        """
        计算局部点密度
        
        Args:
            points: 点云
            k: 邻居数
            
        Returns:
            密度数组
        """
        tree = KDTree(points)
        distances, _ = tree.query(points, k=min(k+1, len(points)))
        
        # 使用k近邻平均距离的倒数作为密度估计
        avg_dist = np.mean(distances[:, 1:], axis=1)  # 排除自身
        density = 1.0 / (avg_dist + 1e-10)
        
        return density
    
    def compute_adaptive_threshold(
        self, 
        points: np.ndarray,
        covariances: Optional[np.ndarray] = None,
        density: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        计算自适应阈值
        
        Args:
            points: 点云
            covariances: 协方差矩阵
            density: 局部密度
            
        Returns:
            每个点的自适应阈值
        """
        base_threshold = self.dedup_config['base_threshold']
        min_threshold = self.dedup_config['adaptive_params']['min_threshold']
        max_threshold = self.dedup_config['adaptive_params']['max_threshold']
        density_factor = self.dedup_config['adaptive_params']['density_factor']
        z_weight = self.dedup_config['z_weight']
        
        n_points = len(points)
        thresholds = np.full(n_points, base_threshold)
        
        # 根据密度调整阈值
        if density is None:
            density = self.compute_local_density(points)
            
        # 归一化密度
        density_norm = (density - density.min()) / (density.max() - density.min() + 1e-10)
        
        # 高密度区域使用较小阈值
        thresholds -= density_factor * density_norm * base_threshold
        
        # 根据不确定度调整阈值
        if covariances is not None:
            for i in range(n_points):
                # 使用协方差的迹作为不确定度度量
                trace = np.trace(covariances[i])
                uncertainty_scale = np.sqrt(trace) / 3
                
                # 高不确定度区域使用较大阈值
                thresholds[i] += uncertainty_scale
        
        # 限制阈值范围
        thresholds = np.clip(thresholds, min_threshold, max_threshold)
        
        return thresholds
    
    def deduplicate(
        self, 
        points: np.ndarray,
        covariances: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None
    ) -> DeduplicationResult:
        """
        执行自适应去重
        
        Args:
            points: 点云
            covariances: 协方差矩阵
            weights: 点权重（用于加权融合）
            
        Returns:
            去重结果
        """
        n_points = len(points)
        
        if covariances is None:
            covariances = np.array([np.eye(3) * 0.01 for _ in range(n_points)])
        if weights is None:
            weights = np.ones(n_points)
            
        # 计算自适应阈值
        thresholds = self.compute_adaptive_threshold(points, covariances)
        
        # 使用KD树进行邻域搜索
        tree = KDTree(points)
        
        processed = np.zeros(n_points, dtype=bool)
        cluster_labels = np.full(n_points, -1)
        current_cluster = 0
        
        deduplicated_points = []
        deduplicated_covs = []
        merge_info = []
        
        # 按权重排序处理（高权重点优先）
        order = np.argsort(-weights)
        
        for i in order:
            if processed[i]:
                continue
                
            # 找邻域内的点
            threshold = thresholds[i]
            neighbors = tree.query_ball_point(points[i], threshold)
            
            # 过滤已处理的点
            neighbors = [j for j in neighbors if not processed[j]]
            
            if len(neighbors) == 0:
                continue
                
            # 标记为当前聚类
            for j in neighbors:
                cluster_labels[j] = current_cluster
                processed[j] = True
            
            # 加权融合
            neighbor_pts = points[neighbors]
            neighbor_covs = covariances[neighbors]
            neighbor_weights = weights[neighbors]
            
            # 信息矩阵融合
            fused_pt, fused_cov = self._weighted_fusion(
                neighbor_pts, neighbor_covs, neighbor_weights
            )
            
            deduplicated_points.append(fused_pt)
            deduplicated_covs.append(fused_cov)
            
            merge_info.append({
                'cluster_id': current_cluster,
                'merged_indices': neighbors,
                'n_merged': len(neighbors),
                'threshold_used': threshold
            })
            
            current_cluster += 1
        
        # 处理未分配的点
        for i in range(n_points):
            if cluster_labels[i] == -1:
                deduplicated_points.append(points[i])
                deduplicated_covs.append(covariances[i])
                cluster_labels[i] = current_cluster
                merge_info.append({
                    'cluster_id': current_cluster,
                    'merged_indices': [i],
                    'n_merged': 1,
                    'threshold_used': thresholds[i]
                })
                current_cluster += 1
        
        return DeduplicationResult(
            deduplicated_points=np.array(deduplicated_points),
            deduplicated_covariances=np.array(deduplicated_covs),
            cluster_labels=cluster_labels,
            n_removed=n_points - len(deduplicated_points),
            n_clusters=current_cluster,
            merge_info=merge_info
        )
    
    def _weighted_fusion(
        self, 
        points: np.ndarray,
        covariances: np.ndarray,
        weights: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        加权融合多个点
        
        Args:
            points: 点坐标
            covariances: 协方差矩阵
            weights: 权重
            
        Returns:
            融合点, 融合协方差
        """
        # 归一化权重
        weights = weights / np.sum(weights)
        
        # 信息矩阵融合
        info_sum = np.zeros((3, 3))
        weighted_sum = np.zeros(3)
        
        for pt, cov, w in zip(points, covariances, weights):
            try:
                info = inv(cov) * w
                info_sum += info
                weighted_sum += info @ pt
            except np.linalg.LinAlgError:
                continue
        
        if np.linalg.det(info_sum) > 1e-10:
            fused_cov = inv(info_sum)
            fused_pt = fused_cov @ weighted_sum
        else:
            # 回退到简单加权平均
            fused_pt = np.average(points, weights=weights, axis=0)
            fused_cov = np.average(covariances, weights=weights, axis=0)
            
        return fused_pt, fused_cov


class DensityBasedDeduplication:
    """
    基于密度的去重 (DBSCAN)
    
    使用DBSCAN聚类进行去重
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化密度去重器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.dedup_config = self.config['deduplication']
        
    def deduplicate(
        self, 
        points: np.ndarray,
        covariances: Optional[np.ndarray] = None,
        eps: Optional[float] = None,
        min_samples: int = 2
    ) -> DeduplicationResult:
        """
        执行DBSCAN去重
        
        Args:
            points: 点云
            covariances: 协方差矩阵
            eps: DBSCAN邻域半径
            min_samples: 最小样本数
            
        Returns:
            去重结果
        """
        if eps is None:
            eps = self.dedup_config['base_threshold']
            
        n_points = len(points)
        
        if covariances is None:
            covariances = np.array([np.eye(3) * 0.01 for _ in range(n_points)])
        
        # Z方向加权的距离矩阵
        z_weight = self.dedup_config['z_weight']
        weighted_points = points.copy()
        weighted_points[:, 2] *= z_weight
        
        # DBSCAN聚类
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(weighted_points)
        labels = clustering.labels_
        
        # 对每个聚类取质心
        unique_labels = set(labels)
        deduplicated_points = []
        deduplicated_covs = []
        merge_info = []
        
        cluster_id = 0
        for label in unique_labels:
            mask = labels == label
            cluster_pts = points[mask]
            cluster_covs = covariances[mask]
            
            if label == -1:
                # 噪声点单独保留
                for i, (pt, cov) in enumerate(zip(cluster_pts, cluster_covs)):
                    deduplicated_points.append(pt)
                    deduplicated_covs.append(cov)
                    merge_info.append({
                        'cluster_id': cluster_id,
                        'merged_indices': [np.where(mask)[0][i]],
                        'n_merged': 1,
                        'is_noise': True
                    })
                    cluster_id += 1
            else:
                # 融合聚类内的点
                centroid = np.mean(cluster_pts, axis=0)
                
                # 信息矩阵融合协方差
                info_sum = np.zeros((3, 3))
                for cov in cluster_covs:
                    try:
                        info_sum += inv(cov)
                    except:
                        info_sum += np.eye(3) * 100
                
                try:
                    fused_cov = inv(info_sum)
                except:
                    fused_cov = np.mean(cluster_covs, axis=0)
                
                deduplicated_points.append(centroid)
                deduplicated_covs.append(fused_cov)
                merge_info.append({
                    'cluster_id': cluster_id,
                    'merged_indices': np.where(mask)[0].tolist(),
                    'n_merged': np.sum(mask),
                    'is_noise': False
                })
                cluster_id += 1
        
        return DeduplicationResult(
            deduplicated_points=np.array(deduplicated_points),
            deduplicated_covariances=np.array(deduplicated_covs),
            cluster_labels=labels,
            n_removed=n_points - len(deduplicated_points),
            n_clusters=cluster_id,
            merge_info=merge_info
        )


class UncertaintyAwareDeduplication:
    """
    考虑不确定度的去重
    
    使用马氏距离进行去重判断
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化不确定度感知去重器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.dedup_config = self.config['deduplication']
        
    def mahalanobis_distance(
        self, 
        p1: np.ndarray, 
        p2: np.ndarray,
        cov1: np.ndarray, 
        cov2: np.ndarray
    ) -> float:
        """
        计算马氏距离
        
        Args:
            p1, p2: 两点坐标
            cov1, cov2: 协方差矩阵
            
        Returns:
            马氏距离
        """
        diff = p1 - p2
        combined_cov = cov1 + cov2
        
        try:
            inv_cov = inv(combined_cov)
            dist = np.sqrt(diff @ inv_cov @ diff)
        except:
            dist = np.linalg.norm(diff)
            
        return dist
    
    def deduplicate(
        self, 
        points: np.ndarray,
        covariances: np.ndarray,
        mahal_threshold: float = 3.0  # 3σ准则
    ) -> DeduplicationResult:
        """
        执行基于马氏距离的去重
        
        Args:
            points: 点云
            covariances: 协方差矩阵
            mahal_threshold: 马氏距离阈值
            
        Returns:
            去重结果
        """
        n_points = len(points)
        
        # 使用层次聚类
        # 首先构建距离矩阵
        dist_matrix = np.zeros((n_points, n_points))
        
        for i in range(n_points):
            for j in range(i+1, n_points):
                dist = self.mahalanobis_distance(
                    points[i], points[j],
                    covariances[i], covariances[j]
                )
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist
        
        # 转换为压缩距离矩阵
        condensed_dist = []
        for i in range(n_points):
            for j in range(i+1, n_points):
                condensed_dist.append(dist_matrix[i, j])
        condensed_dist = np.array(condensed_dist)
        
        # 层次聚类
        if len(condensed_dist) > 0:
            Z = linkage(condensed_dist, method='average')
            labels = fcluster(Z, t=mahal_threshold, criterion='distance') - 1
        else:
            labels = np.array([0])
        
        # 对每个聚类融合
        unique_labels = np.unique(labels)
        deduplicated_points = []
        deduplicated_covs = []
        merge_info = []
        
        for label in unique_labels:
            mask = labels == label
            cluster_pts = points[mask]
            cluster_covs = covariances[mask]
            
            # 信息矩阵融合
            info_sum = np.zeros((3, 3))
            weighted_sum = np.zeros(3)
            
            for pt, cov in zip(cluster_pts, cluster_covs):
                try:
                    info = inv(cov)
                    info_sum += info
                    weighted_sum += info @ pt
                except:
                    continue
            
            if np.linalg.det(info_sum) > 1e-10:
                fused_cov = inv(info_sum)
                fused_pt = fused_cov @ weighted_sum
            else:
                fused_pt = np.mean(cluster_pts, axis=0)
                fused_cov = np.mean(cluster_covs, axis=0)
            
            deduplicated_points.append(fused_pt)
            deduplicated_covs.append(fused_cov)
            merge_info.append({
                'cluster_id': int(label),
                'merged_indices': np.where(mask)[0].tolist(),
                'n_merged': np.sum(mask)
            })
        
        return DeduplicationResult(
            deduplicated_points=np.array(deduplicated_points),
            deduplicated_covariances=np.array(deduplicated_covs),
            cluster_labels=labels,
            n_removed=n_points - len(deduplicated_points),
            n_clusters=len(unique_labels),
            merge_info=merge_info
        )


class MultiScaleDeduplication:
    """
    多尺度去重策略
    
    在不同尺度上进行去重，处理不同密度的区域
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化多尺度去重器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.dedup_config = self.config['deduplication']
        self.adaptive_dedup = AdaptiveDeduplication(config_path)
        
    def deduplicate(
        self, 
        points: np.ndarray,
        covariances: Optional[np.ndarray] = None,
        scales: List[float] = None
    ) -> DeduplicationResult:
        """
        执行多尺度去重
        
        Args:
            points: 点云
            covariances: 协方差矩阵
            scales: 尺度列表（从大到小）
            
        Returns:
            去重结果
        """
        if scales is None:
            base = self.dedup_config['base_threshold']
            scales = [base * 4, base * 2, base]
            
        n_points = len(points)
        
        if covariances is None:
            covariances = np.array([np.eye(3) * 0.01 for _ in range(n_points)])
        
        current_pts = points.copy()
        current_covs = covariances.copy()
        total_removed = 0
        all_merge_info = []
        
        for scale in scales:
            # 在当前尺度去重
            tree = KDTree(current_pts)
            
            processed = np.zeros(len(current_pts), dtype=bool)
            new_pts = []
            new_covs = []
            
            for i in range(len(current_pts)):
                if processed[i]:
                    continue
                    
                neighbors = tree.query_ball_point(current_pts[i], scale)
                neighbors = [j for j in neighbors if not processed[j]]
                
                if len(neighbors) <= 1:
                    new_pts.append(current_pts[i])
                    new_covs.append(current_covs[i])
                    processed[i] = True
                    continue
                
                # 融合
                neighbor_pts = current_pts[neighbors]
                neighbor_covs = current_covs[neighbors]
                
                fused_pt, fused_cov = self.adaptive_dedup._weighted_fusion(
                    neighbor_pts, neighbor_covs,
                    np.ones(len(neighbors))
                )
                
                new_pts.append(fused_pt)
                new_covs.append(fused_cov)
                
                for j in neighbors:
                    processed[j] = True
                    
                all_merge_info.append({
                    'scale': scale,
                    'n_merged': len(neighbors)
                })
            
            removed_this_scale = len(current_pts) - len(new_pts)
            total_removed += removed_this_scale
            
            current_pts = np.array(new_pts)
            current_covs = np.array(new_covs)
        
        return DeduplicationResult(
            deduplicated_points=current_pts,
            deduplicated_covariances=current_covs,
            cluster_labels=np.arange(len(current_pts)),
            n_removed=n_points - len(current_pts),
            n_clusters=len(current_pts),
            merge_info=all_merge_info
        )


if __name__ == "__main__":
    # 测试去重模块
    np.random.seed(42)
    
    # 生成测试数据：包含重复点的点云
    n_base = 50
    base_points = np.random.rand(n_base, 3) * 5
    
    # 添加重复点（小扰动）
    duplicates = base_points[:20] + np.random.randn(20, 3) * 0.03
    points = np.vstack([base_points, duplicates])
    
    covariances = np.array([np.diag([0.02, 0.02, 0.05])**2 for _ in range(len(points))])
    
    print(f"原始点数: {len(points)}")
    
    # 测试自适应去重
    adaptive = AdaptiveDeduplication()
    result = adaptive.deduplicate(points, covariances)
    print(f"\n自适应去重:")
    print(f"  去重后点数: {len(result.deduplicated_points)}")
    print(f"  移除点数: {result.n_removed}")
    print(f"  聚类数: {result.n_clusters}")
    
    # 测试密度去重
    density_dedup = DensityBasedDeduplication()
    result = density_dedup.deduplicate(points, covariances)
    print(f"\n密度去重 (DBSCAN):")
    print(f"  去重后点数: {len(result.deduplicated_points)}")
    print(f"  移除点数: {result.n_removed}")
    
    # 测试不确定度感知去重
    uncertainty_dedup = UncertaintyAwareDeduplication()
    result = uncertainty_dedup.deduplicate(points, covariances)
    print(f"\n不确定度感知去重:")
    print(f"  去重后点数: {len(result.deduplicated_points)}")
    print(f"  移除点数: {result.n_removed}")
    
    # 测试多尺度去重
    multiscale = MultiScaleDeduplication()
    result = multiscale.deduplicate(points, covariances)
    print(f"\n多尺度去重:")
    print(f"  去重后点数: {len(result.deduplicated_points)}")
    print(f"  移除点数: {result.n_removed}")

