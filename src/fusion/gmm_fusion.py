"""
GMM误差感知融合模块

功能：
1. 基于高斯混合模型(GMM)的点云融合
2. 误差感知的概率融合
3. 贝叶斯融合框架
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal
from scipy.spatial import KDTree
from scipy.linalg import inv
from dataclasses import dataclass
import yaml


@dataclass
class GMMFusionResult:
    """GMM融合结果"""
    fused_points: np.ndarray           # 融合后的点云
    fused_covariances: np.ndarray      # 融合后的协方差
    weights: np.ndarray                # 点权重
    gmm_components: int                # GMM分量数
    log_likelihood: float              # 对数似然
    membership_probs: np.ndarray       # 成员概率


class GMMFusion:
    """
    基于GMM的点云融合
    
    使用高斯混合模型表示点云分布，实现概率融合
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化GMM融合器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.gmm_config = self.config['gmm_fusion']
        
    def fit_gmm(
        self, 
        points: np.ndarray,
        n_components: Optional[int] = None,
        covariances: Optional[np.ndarray] = None
    ) -> GaussianMixture:
        """
        拟合GMM模型
        
        Args:
            points: 点云数据
            n_components: GMM分量数
            covariances: 先验协方差（用于初始化）
            
        Returns:
            拟合好的GMM模型
        """
        if n_components is None:
            # 自动选择分量数（使用BIC）
            n_range = range(*self.gmm_config['n_components_range'])
            best_bic = float('inf')
            best_gmm = None
            
            for n in n_range:
                gmm = GaussianMixture(
                    n_components=n,
                    covariance_type=self.gmm_config['covariance_type'],
                    max_iter=self.gmm_config['max_iterations'],
                    tol=self.gmm_config['tolerance'],
                    random_state=42
                )
                gmm.fit(points)
                bic = gmm.bic(points)
                
                if bic < best_bic:
                    best_bic = bic
                    best_gmm = gmm
                    
            return best_gmm
        else:
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type=self.gmm_config['covariance_type'],
                max_iter=self.gmm_config['max_iterations'],
                tol=self.gmm_config['tolerance'],
                random_state=42
            )
            gmm.fit(points)
            return gmm
    
    def fuse_point_clouds(
        self, 
        points_list: List[np.ndarray],
        covariances_list: Optional[List[np.ndarray]] = None
    ) -> GMMFusionResult:
        """
        融合多个点云
        
        Args:
            points_list: 点云列表
            covariances_list: 协方差列表（可选）
            
        Returns:
            融合结果
        """
        # 合并所有点云
        all_points = np.vstack(points_list)
        
        # 拟合GMM
        gmm = self.fit_gmm(all_points)
        
        # 获取GMM参数
        means = gmm.means_
        covariances = gmm.covariances_
        weights = gmm.weights_
        
        # 使用GMM均值作为融合点
        fused_points = means
        
        # 协方差作为融合后的不确定度
        if gmm.covariance_type == 'full':
            fused_covariances = covariances
        elif gmm.covariance_type == 'diag':
            fused_covariances = np.array([np.diag(cov) for cov in covariances])
        else:
            fused_covariances = np.array([np.eye(3) * cov for cov in covariances])
        
        # 计算成员概率
        membership_probs = gmm.predict_proba(all_points)
        
        return GMMFusionResult(
            fused_points=fused_points,
            fused_covariances=fused_covariances,
            weights=weights,
            gmm_components=gmm.n_components,
            log_likelihood=gmm.score(all_points) * len(all_points),
            membership_probs=membership_probs
        )
    
    def local_gmm_fusion(
        self, 
        points: np.ndarray,
        covariances: np.ndarray,
        neighborhood_radius: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        局部GMM融合
        
        对每个局部邻域进行GMM融合
        
        Args:
            points: 点云
            covariances: 协方差
            neighborhood_radius: 邻域半径
            
        Returns:
            融合后的点云和协方差
        """
        tree = KDTree(points)
        n_points = len(points)
        
        fused_points = []
        fused_covs = []
        processed = np.zeros(n_points, dtype=bool)
        
        for i in range(n_points):
            if processed[i]:
                continue
                
            # 找邻域内的点
            neighbors = tree.query_ball_point(points[i], neighborhood_radius)
            
            if len(neighbors) < 2:
                fused_points.append(points[i])
                fused_covs.append(covariances[i])
                processed[i] = True
                continue
                
            # 对邻域点进行加权融合
            neighbor_pts = points[neighbors]
            neighbor_covs = covariances[neighbors]
            
            # 信息矩阵融合
            info_sum = np.zeros((3, 3))
            weighted_sum = np.zeros(3)
            
            for pt, cov in zip(neighbor_pts, neighbor_covs):
                try:
                    info = inv(cov)
                    info_sum += info
                    weighted_sum += info @ pt
                except np.linalg.LinAlgError:
                    continue
            
            if np.linalg.det(info_sum) > 1e-10:
                fused_cov = inv(info_sum)
                fused_pt = fused_cov @ weighted_sum
            else:
                fused_pt = np.mean(neighbor_pts, axis=0)
                fused_cov = np.mean(neighbor_covs, axis=0)
            
            fused_points.append(fused_pt)
            fused_covs.append(fused_cov)
            
            # 标记已处理的点
            for idx in neighbors:
                processed[idx] = True
                
        return np.array(fused_points), np.array(fused_covs)


class ErrorAwareFusion:
    """
    误差感知融合
    
    根据定位误差和配准误差进行加权融合
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化误差感知融合器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.gmm_config = self.config['gmm_fusion']
        
    def compute_error_weights(
        self, 
        covariances: np.ndarray,
        registration_errors: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        计算误差权重
        
        Args:
            covariances: 协方差矩阵 (N x 3 x 3)
            registration_errors: 配准误差
            
        Returns:
            权重数组
        """
        n_points = len(covariances)
        weights = np.zeros(n_points)
        
        for i in range(n_points):
            # 使用协方差矩阵的行列式作为不确定度度量
            det = np.linalg.det(covariances[i])
            
            # 权重与不确定度成反比
            weights[i] = 1.0 / (det ** (1/6) + 1e-10)  # 开六次方使尺度合理
            
        # 加入配准误差
        if registration_errors is not None:
            reg_weights = 1.0 / (registration_errors + 1e-10)
            weights *= reg_weights
            
        # 归一化
        weights /= np.sum(weights)
        
        return weights
    
    def fuse_with_error_awareness(
        self, 
        points: np.ndarray,
        covariances: np.ndarray,
        correspondence_groups: List[List[int]],
        registration_errors: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        误差感知融合
        
        Args:
            points: 点云
            covariances: 协方差
            correspondence_groups: 对应组（同一物理点的索引列表）
            registration_errors: 配准误差
            
        Returns:
            融合点云, 融合协方差, 融合权重
        """
        fused_points = []
        fused_covs = []
        fused_weights = []
        
        for group in correspondence_groups:
            if len(group) == 1:
                # 单个点直接保留
                idx = group[0]
                fused_points.append(points[idx])
                fused_covs.append(covariances[idx])
                fused_weights.append(1.0)
                continue
                
            # 获取组内点的数据
            group_pts = points[group]
            group_covs = covariances[group]
            
            if registration_errors is not None:
                group_reg_errors = registration_errors[group]
            else:
                group_reg_errors = None
                
            # 计算组内权重
            group_weights = self.compute_error_weights(group_covs, group_reg_errors)
            
            # 加权融合
            # 使用信息矩阵方法
            info_sum = np.zeros((3, 3))
            weighted_sum = np.zeros(3)
            
            for pt, cov, w in zip(group_pts, group_covs, group_weights):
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
                fused_pt = np.average(group_pts, weights=group_weights, axis=0)
                fused_cov = np.average(group_covs, weights=group_weights, axis=0)
            
            fused_points.append(fused_pt)
            fused_covs.append(fused_cov)
            fused_weights.append(np.sum(group_weights))
            
        return (
            np.array(fused_points), 
            np.array(fused_covs), 
            np.array(fused_weights)
        )
    
    def probabilistic_correspondence_fusion(
        self, 
        points1: np.ndarray,
        points2: np.ndarray,
        cov1: np.ndarray,
        cov2: np.ndarray,
        match_threshold: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        概率对应融合
        
        使用概率模型判断点是否为同一物理点的观测
        
        Args:
            points1, points2: 两组点云
            cov1, cov2: 对应协方差
            match_threshold: 匹配概率阈值
            
        Returns:
            融合点云, 融合协方差, 匹配概率
        """
        fused_points = []
        fused_covs = []
        match_probs = []
        
        used2 = set()
        
        for i, (p1, c1) in enumerate(zip(points1, cov1)):
            best_match = -1
            best_prob = 0.0
            
            for j, (p2, c2) in enumerate(zip(points2, cov2)):
                if j in used2:
                    continue
                    
                # 计算匹配概率（基于高斯分布）
                combined_cov = c1 + c2
                try:
                    prob = multivariate_normal.pdf(p1, mean=p2, cov=combined_cov)
                    # 归一化到[0,1]
                    max_prob = multivariate_normal.pdf(p2, mean=p2, cov=combined_cov)
                    normalized_prob = prob / max_prob if max_prob > 0 else 0
                except:
                    normalized_prob = 0.0
                    
                if normalized_prob > best_prob:
                    best_prob = normalized_prob
                    best_match = j
            
            if best_match >= 0 and best_prob > match_threshold:
                # 融合匹配的点
                p2 = points2[best_match]
                c2 = cov2[best_match]
                
                # 信息矩阵融合
                try:
                    info1 = inv(c1)
                    info2 = inv(c2)
                    fused_cov = inv(info1 + info2)
                    fused_pt = fused_cov @ (info1 @ p1 + info2 @ p2)
                except:
                    fused_pt = (p1 + p2) / 2
                    fused_cov = (c1 + c2) / 4
                
                fused_points.append(fused_pt)
                fused_covs.append(fused_cov)
                match_probs.append(best_prob)
                used2.add(best_match)
            else:
                # 保留未匹配的点
                fused_points.append(p1)
                fused_covs.append(c1)
                match_probs.append(0.0)
        
        # 添加点云2中未匹配的点
        for j, (p2, c2) in enumerate(zip(points2, cov2)):
            if j not in used2:
                fused_points.append(p2)
                fused_covs.append(c2)
                match_probs.append(0.0)
                
        return (
            np.array(fused_points),
            np.array(fused_covs),
            np.array(match_probs)
        )


class BayesianFusion:
    """
    贝叶斯融合框架
    
    使用贝叶斯推断进行点云融合
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化贝叶斯融合器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.prior_sigma = self.config['uncertainty']['prior_sigma']
        
    def compute_posterior(
        self, 
        observations: List[np.ndarray],
        observation_covs: List[np.ndarray],
        prior_mean: Optional[np.ndarray] = None,
        prior_cov: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算贝叶斯后验
        
        Args:
            observations: 观测列表
            observation_covs: 观测协方差列表
            prior_mean: 先验均值
            prior_cov: 先验协方差
            
        Returns:
            后验均值, 后验协方差
        """
        if prior_mean is None:
            prior_mean = np.mean(observations, axis=0)
        if prior_cov is None:
            prior_cov = np.eye(3) * self.prior_sigma**2
            
        # 信息形式的贝叶斯更新
        try:
            prior_info = inv(prior_cov)
            info_weighted_mean = prior_info @ prior_mean
        except:
            prior_info = np.eye(3) / self.prior_sigma**2
            info_weighted_mean = prior_info @ prior_mean
        
        for obs, obs_cov in zip(observations, observation_covs):
            try:
                obs_info = inv(obs_cov)
                prior_info += obs_info
                info_weighted_mean += obs_info @ obs
            except:
                continue
        
        try:
            posterior_cov = inv(prior_info)
            posterior_mean = posterior_cov @ info_weighted_mean
        except:
            posterior_mean = np.mean(observations, axis=0)
            posterior_cov = np.mean(observation_covs, axis=0)
            
        return posterior_mean, posterior_cov
    
    def sequential_fusion(
        self, 
        points_sequence: List[np.ndarray],
        covariances_sequence: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        顺序贝叶斯融合
        
        按视场顺序进行贝叶斯更新
        
        Args:
            points_sequence: 点云序列
            covariances_sequence: 协方差序列
            
        Returns:
            最终融合点云, 最终融合协方差
        """
        if len(points_sequence) == 0:
            return np.array([]), np.array([])
            
        # 使用第一个视场作为初始先验
        current_points = points_sequence[0].copy()
        current_covs = covariances_sequence[0].copy()
        
        for i in range(1, len(points_sequence)):
            next_points = points_sequence[i]
            next_covs = covariances_sequence[i]
            
            # 找对应点并融合
            tree = KDTree(current_points)
            
            fused_points = []
            fused_covs = []
            matched = set()
            
            for j, (pt, cov) in enumerate(zip(next_points, next_covs)):
                dist, idx = tree.query(pt)
                
                if dist < 0.2:  # 距离阈值
                    # 贝叶斯融合
                    posterior_mean, posterior_cov = self.compute_posterior(
                        [current_points[idx], pt],
                        [current_covs[idx], cov]
                    )
                    
                    if idx not in matched:
                        fused_points.append(posterior_mean)
                        fused_covs.append(posterior_cov)
                        matched.add(idx)
                else:
                    # 新点
                    fused_points.append(pt)
                    fused_covs.append(cov)
            
            # 添加当前视场中未匹配的点
            for k, (pt, cov) in enumerate(zip(current_points, current_covs)):
                if k not in matched:
                    fused_points.append(pt)
                    fused_covs.append(cov)
            
            current_points = np.array(fused_points)
            current_covs = np.array(fused_covs)
            
        return current_points, current_covs


if __name__ == "__main__":
    # 测试GMM融合
    np.random.seed(42)
    
    # 生成测试数据：两组有部分重叠的点云
    n_points = 50
    
    # 第一组点云
    points1 = np.random.rand(n_points, 3) * 5
    cov1 = np.array([np.diag([0.02, 0.02, 0.05])**2 for _ in range(n_points)])
    
    # 第二组点云（部分重叠）
    points2 = points1[:30] + np.random.randn(30, 3) * 0.03  # 重叠部分
    points2 = np.vstack([points2, np.random.rand(20, 3) * 5 + 2])  # 新点
    cov2 = np.array([np.diag([0.025, 0.025, 0.045])**2 for _ in range(50)])
    
    # 测试误差感知融合
    error_fusion = ErrorAwareFusion()
    fused_pts, fused_covs, match_probs = error_fusion.probabilistic_correspondence_fusion(
        points1, points2, cov1, cov2
    )
    
    print(f"误差感知融合结果:")
    print(f"  输入点数: {len(points1)} + {len(points2)} = {len(points1) + len(points2)}")
    print(f"  融合后点数: {len(fused_pts)}")
    print(f"  匹配数: {np.sum(np.array(match_probs) > 0.5)}")
    
    # 测试贝叶斯融合
    bayesian = BayesianFusion()
    
    # 单点多次观测
    observations = [
        np.array([1.0, 2.0, 3.0]),
        np.array([1.02, 1.98, 3.05]),
        np.array([0.98, 2.01, 2.95])
    ]
    obs_covs = [
        np.diag([0.02, 0.02, 0.05])**2,
        np.diag([0.03, 0.03, 0.04])**2,
        np.diag([0.025, 0.025, 0.045])**2
    ]
    
    posterior_mean, posterior_cov = bayesian.compute_posterior(observations, obs_covs)
    
    print(f"\n贝叶斯融合结果:")
    print(f"  观测: {observations}")
    print(f"  后验均值: {posterior_mean}")
    print(f"  后验标准差: {np.sqrt(np.diag(posterior_cov))}")

