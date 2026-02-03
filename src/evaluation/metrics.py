"""
精度评估模块

功能：
1. 配准精度评估
2. 融合质量评估
3. 去重效果评估
4. 与Ground Truth对比评估
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from scipy.spatial import KDTree
from scipy.spatial.distance import directed_hausdorff
from dataclasses import dataclass
import yaml


@dataclass
class MetricsResult:
    """评估结果"""
    rmse: float                    # 均方根误差
    mae: float                     # 平均绝对误差
    hausdorff: float               # 豪斯多夫距离
    chamfer: float                 # 倒角距离
    precision: float               # 精确率
    recall: float                  # 召回率
    f1_score: float                # F1分数
    coverage: float                # 覆盖率
    details: Dict                  # 详细信息


class RegistrationMetrics:
    """配准精度评估"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化配准评估器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.eval_config = self.config['evaluation']
        
    def compute_rmse(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        correspondences: Optional[np.ndarray] = None
    ) -> float:
        """
        计算RMSE
        
        Args:
            source: 源点云
            target: 目标点云
            correspondences: 对应关系
            
        Returns:
            RMSE值
        """
        if correspondences is not None:
            # 使用已知对应关系
            src_pts = source[correspondences[:, 0]]
            tgt_pts = target[correspondences[:, 1]]
            errors = np.linalg.norm(src_pts - tgt_pts, axis=1)
        else:
            # 使用最近邻
            tree = KDTree(target)
            distances, _ = tree.query(source)
            errors = distances
            
        return np.sqrt(np.mean(errors**2))
    
    def compute_mae(
        self, 
        source: np.ndarray, 
        target: np.ndarray
    ) -> float:
        """
        计算MAE (平均绝对误差)
        
        Args:
            source: 源点云
            target: 目标点云
            
        Returns:
            MAE值
        """
        tree = KDTree(target)
        distances, _ = tree.query(source)
        return np.mean(distances)
    
    def compute_transformation_error(
        self, 
        estimated_transform: np.ndarray,
        ground_truth_transform: np.ndarray
    ) -> Dict:
        """
        计算变换矩阵误差
        
        Args:
            estimated_transform: 估计的变换矩阵 (4x4)
            ground_truth_transform: 真实变换矩阵 (4x4)
            
        Returns:
            变换误差字典
        """
        # 旋转误差
        R_est = estimated_transform[:3, :3]
        R_gt = ground_truth_transform[:3, :3]
        
        # 使用Frobenius范数
        R_error = R_est @ R_gt.T
        rotation_error = np.arccos(np.clip((np.trace(R_error) - 1) / 2, -1, 1))
        rotation_error_deg = np.rad2deg(rotation_error)
        
        # 平移误差
        t_est = estimated_transform[:3, 3]
        t_gt = ground_truth_transform[:3, 3]
        translation_error = np.linalg.norm(t_est - t_gt)
        
        # 尺度误差（如果有）
        scale_est = np.linalg.det(R_est) ** (1/3)
        scale_gt = np.linalg.det(R_gt) ** (1/3)
        scale_error = abs(scale_est - scale_gt)
        
        return {
            'rotation_error_rad': rotation_error,
            'rotation_error_deg': rotation_error_deg,
            'translation_error': translation_error,
            'scale_error': scale_error
        }
    
    def evaluate_registration(
        self, 
        source: np.ndarray,
        target: np.ndarray,
        transformed_source: np.ndarray,
        ground_truth_transform: Optional[np.ndarray] = None,
        estimated_transform: Optional[np.ndarray] = None
    ) -> Dict:
        """
        综合评估配准质量
        
        Args:
            source: 原始源点云
            target: 目标点云
            transformed_source: 变换后的源点云
            ground_truth_transform: 真实变换（可选）
            estimated_transform: 估计变换（可选）
            
        Returns:
            评估结果字典
        """
        results = {
            'rmse': self.compute_rmse(transformed_source, target),
            'mae': self.compute_mae(transformed_source, target)
        }
        
        # 计算内点比例
        tree = KDTree(target)
        distances, _ = tree.query(transformed_source)
        tolerance = self.eval_config['ground_truth_tolerance']
        results['inlier_ratio'] = np.mean(distances < tolerance)
        
        # 如果有ground truth，计算变换误差
        if ground_truth_transform is not None and estimated_transform is not None:
            transform_errors = self.compute_transformation_error(
                estimated_transform, ground_truth_transform
            )
            results.update(transform_errors)
            
        return results


class FusionMetrics:
    """融合质量评估"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化融合评估器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
    def compute_hausdorff_distance(
        self, 
        points1: np.ndarray, 
        points2: np.ndarray
    ) -> float:
        """
        计算豪斯多夫距离
        
        Args:
            points1, points2: 两组点云
            
        Returns:
            豪斯多夫距离
        """
        d1 = directed_hausdorff(points1, points2)[0]
        d2 = directed_hausdorff(points2, points1)[0]
        return max(d1, d2)
    
    def compute_chamfer_distance(
        self, 
        points1: np.ndarray, 
        points2: np.ndarray
    ) -> float:
        """
        计算倒角距离
        
        Args:
            points1, points2: 两组点云
            
        Returns:
            倒角距离
        """
        tree1 = KDTree(points1)
        tree2 = KDTree(points2)
        
        dist1, _ = tree2.query(points1)
        dist2, _ = tree1.query(points2)
        
        chamfer = np.mean(dist1**2) + np.mean(dist2**2)
        return chamfer
    
    def compute_coverage(
        self, 
        fused_points: np.ndarray,
        ground_truth: np.ndarray,
        tolerance: float
    ) -> float:
        """
        计算覆盖率
        
        Args:
            fused_points: 融合点云
            ground_truth: Ground truth点云
            tolerance: 容差
            
        Returns:
            覆盖率
        """
        tree = KDTree(fused_points)
        distances, _ = tree.query(ground_truth)
        covered = np.sum(distances < tolerance)
        return covered / len(ground_truth)
    
    def evaluate_fusion(
        self, 
        fused_points: np.ndarray,
        ground_truth: np.ndarray,
        original_points_list: List[np.ndarray]
    ) -> Dict:
        """
        综合评估融合质量
        
        Args:
            fused_points: 融合后的点云
            ground_truth: Ground truth点云
            original_points_list: 原始各视场点云列表
            
        Returns:
            评估结果
        """
        tolerance = self.config['evaluation']['ground_truth_tolerance']
        
        # 与ground truth对比
        tree_fused = KDTree(fused_points)
        tree_gt = KDTree(ground_truth)
        
        # 正向距离（融合到GT）
        dist_to_gt, _ = tree_gt.query(fused_points)
        
        # 反向距离（GT到融合）
        dist_from_gt, _ = tree_fused.query(ground_truth)
        
        results = {
            'rmse_to_gt': np.sqrt(np.mean(dist_to_gt**2)),
            'mae_to_gt': np.mean(dist_to_gt),
            'hausdorff': self.compute_hausdorff_distance(fused_points, ground_truth),
            'chamfer': self.compute_chamfer_distance(fused_points, ground_truth),
            'coverage': self.compute_coverage(fused_points, ground_truth, tolerance),
            'n_fused_points': len(fused_points),
            'n_gt_points': len(ground_truth),
            'compression_ratio': len(fused_points) / sum(len(p) for p in original_points_list)
        }
        
        # 各方向误差分析
        tree_gt = KDTree(ground_truth)
        _, indices = tree_gt.query(fused_points)
        matched_gt = ground_truth[indices]
        
        errors = fused_points - matched_gt
        results['error_x'] = np.std(errors[:, 0])
        results['error_y'] = np.std(errors[:, 1])
        results['error_z'] = np.std(errors[:, 2])
        
        return results


class PrecisionRecallMetrics:
    """精确率召回率评估"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化PR评估器
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
    def compute_precision_recall(
        self, 
        detected_points: np.ndarray,
        ground_truth: np.ndarray,
        tolerance: float
    ) -> Tuple[float, float, float]:
        """
        计算精确率和召回率
        
        Args:
            detected_points: 检测到的点
            ground_truth: Ground truth点
            tolerance: 匹配容差
            
        Returns:
            precision, recall, f1_score
        """
        tree_gt = KDTree(ground_truth)
        tree_det = KDTree(detected_points)
        
        # True Positives (检测点中有匹配的GT点)
        dist_to_gt, _ = tree_gt.query(detected_points)
        tp_detection = np.sum(dist_to_gt < tolerance)
        
        # GT中被检测到的点
        dist_from_gt, _ = tree_det.query(ground_truth)
        tp_gt = np.sum(dist_from_gt < tolerance)
        
        precision = tp_detection / len(detected_points) if len(detected_points) > 0 else 0
        recall = tp_gt / len(ground_truth) if len(ground_truth) > 0 else 0
        
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return precision, recall, f1
    
    def compute_pr_curve(
        self, 
        detected_points: np.ndarray,
        ground_truth: np.ndarray,
        detection_scores: Optional[np.ndarray] = None,
        n_thresholds: int = 50
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算PR曲线
        
        Args:
            detected_points: 检测点
            ground_truth: Ground truth
            detection_scores: 检测分数（可选）
            n_thresholds: 阈值数量
            
        Returns:
            precisions, recalls, thresholds
        """
        if detection_scores is None:
            detection_scores = np.ones(len(detected_points))
            
        thresholds = np.linspace(0, 1, n_thresholds)
        precisions = []
        recalls = []
        
        tolerance = self.config['evaluation']['ground_truth_tolerance']
        
        for thresh in thresholds:
            mask = detection_scores >= thresh
            if np.sum(mask) == 0:
                precisions.append(1.0)
                recalls.append(0.0)
                continue
                
            filtered_pts = detected_points[mask]
            p, r, _ = self.compute_precision_recall(filtered_pts, ground_truth, tolerance)
            precisions.append(p)
            recalls.append(r)
            
        return np.array(precisions), np.array(recalls), thresholds
    
    def compute_average_precision(
        self, 
        precisions: np.ndarray, 
        recalls: np.ndarray
    ) -> float:
        """
        计算平均精度 (AP)
        
        Args:
            precisions: 精确率数组
            recalls: 召回率数组
            
        Returns:
            平均精度
        """
        # 按召回率排序
        sorted_indices = np.argsort(recalls)
        sorted_recalls = recalls[sorted_indices]
        sorted_precisions = precisions[sorted_indices]
        
        # 计算面积
        ap = 0
        for i in range(1, len(sorted_recalls)):
            ap += (sorted_recalls[i] - sorted_recalls[i-1]) * sorted_precisions[i]
            
        return ap


class ComprehensiveEvaluator:
    """综合评估器"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化综合评估器
        """
        self.config_path = config_path
        self.registration_metrics = RegistrationMetrics(config_path)
        self.fusion_metrics = FusionMetrics(config_path)
        self.pr_metrics = PrecisionRecallMetrics(config_path)
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
    def evaluate_full_pipeline(
        self,
        fused_points: np.ndarray,
        ground_truth: np.ndarray,
        original_fovs: List[np.ndarray],
        registered_fovs: Optional[List[np.ndarray]] = None,
        fused_covariances: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        评估完整流水线
        
        Args:
            fused_points: 融合后点云
            ground_truth: Ground truth
            original_fovs: 原始视场列表
            registered_fovs: 配准后视场列表
            fused_covariances: 融合后协方差
            
        Returns:
            综合评估结果
        """
        tolerance = self.config['evaluation']['ground_truth_tolerance']
        
        # 基础距离度量
        tree_gt = KDTree(ground_truth)
        distances_to_gt, _ = tree_gt.query(fused_points)
        
        rmse = np.sqrt(np.mean(distances_to_gt**2))
        mae = np.mean(distances_to_gt)
        
        # 豪斯多夫和倒角距离
        hausdorff = self.fusion_metrics.compute_hausdorff_distance(
            fused_points, ground_truth
        )
        chamfer = self.fusion_metrics.compute_chamfer_distance(
            fused_points, ground_truth
        )
        
        # 精确率召回率
        precision, recall, f1 = self.pr_metrics.compute_precision_recall(
            fused_points, ground_truth, tolerance
        )
        
        # 覆盖率
        coverage = self.fusion_metrics.compute_coverage(
            fused_points, ground_truth, tolerance
        )
        
        # 详细信息
        details = {
            'n_fused_points': len(fused_points),
            'n_gt_points': len(ground_truth),
            'tolerance_used': tolerance
        }
        
        # 各方向误差
        _, indices = tree_gt.query(fused_points)
        matched_gt = ground_truth[indices]
        errors = fused_points - matched_gt
        
        details['error_x_std'] = np.std(errors[:, 0])
        details['error_y_std'] = np.std(errors[:, 1])
        details['error_z_std'] = np.std(errors[:, 2])
        details['error_x_mean'] = np.mean(errors[:, 0])
        details['error_y_mean'] = np.mean(errors[:, 1])
        details['error_z_mean'] = np.mean(errors[:, 2])
        
        # 压缩率
        total_original = sum(len(fov) for fov in original_fovs)
        details['compression_ratio'] = len(fused_points) / total_original
        details['total_original_points'] = total_original
        
        # 不确定度分析
        if fused_covariances is not None:
            traces = [np.trace(cov) for cov in fused_covariances]
            details['avg_uncertainty'] = np.mean(np.sqrt(traces))
            details['max_uncertainty'] = np.max(np.sqrt(traces))
            details['min_uncertainty'] = np.min(np.sqrt(traces))
        
        return MetricsResult(
            rmse=rmse,
            mae=mae,
            hausdorff=hausdorff,
            chamfer=chamfer,
            precision=precision,
            recall=recall,
            f1_score=f1,
            coverage=coverage,
            details=details
        )
    
    def generate_report(self, results: MetricsResult) -> str:
        """
        生成评估报告
        
        Args:
            results: 评估结果
            
        Returns:
            格式化的报告字符串
        """
        report = []
        report.append("=" * 60)
        report.append("微管3D点云拼接评估报告")
        report.append("=" * 60)
        report.append("")
        
        report.append("### 距离度量 ###")
        report.append(f"  RMSE:         {results.rmse:.4f} μm")
        report.append(f"  MAE:          {results.mae:.4f} μm")
        report.append(f"  Hausdorff:    {results.hausdorff:.4f} μm")
        report.append(f"  Chamfer:      {results.chamfer:.6f}")
        report.append("")
        
        report.append("### 检测指标 ###")
        report.append(f"  精确率:       {results.precision:.2%}")
        report.append(f"  召回率:       {results.recall:.2%}")
        report.append(f"  F1分数:       {results.f1_score:.2%}")
        report.append(f"  覆盖率:       {results.coverage:.2%}")
        report.append("")
        
        report.append("### 点云统计 ###")
        report.append(f"  融合点数:     {results.details['n_fused_points']}")
        report.append(f"  GT点数:       {results.details['n_gt_points']}")
        report.append(f"  原始总点数:   {results.details.get('total_original_points', 'N/A')}")
        report.append(f"  压缩比:       {results.details.get('compression_ratio', 0):.2%}")
        report.append("")
        
        report.append("### 各方向误差 (标准差) ###")
        report.append(f"  X方向:        {results.details.get('error_x_std', 0):.4f} μm")
        report.append(f"  Y方向:        {results.details.get('error_y_std', 0):.4f} μm")
        report.append(f"  Z方向:        {results.details.get('error_z_std', 0):.4f} μm")
        report.append("")
        
        if 'avg_uncertainty' in results.details:
            report.append("### 不确定度分析 ###")
            report.append(f"  平均不确定度: {results.details['avg_uncertainty']:.4f} μm")
            report.append(f"  最大不确定度: {results.details['max_uncertainty']:.4f} μm")
            report.append(f"  最小不确定度: {results.details['min_uncertainty']:.4f} μm")
            report.append("")
        
        report.append("=" * 60)
        
        return "\n".join(report)


if __name__ == "__main__":
    # 测试评估模块
    np.random.seed(42)
    
    # 生成测试数据
    n_gt = 100
    ground_truth = np.random.rand(n_gt, 3) * 10
    
    # 模拟融合结果（带误差）
    fused_points = ground_truth + np.random.randn(n_gt, 3) * 0.05
    
    # 添加一些额外点（假阳性）
    extra_points = np.random.rand(10, 3) * 10
    fused_points = np.vstack([fused_points, extra_points])
    
    # 模拟原始视场
    original_fovs = [
        np.random.rand(60, 3) * 10,
        np.random.rand(60, 3) * 10
    ]
    
    # 综合评估
    evaluator = ComprehensiveEvaluator()
    results = evaluator.evaluate_full_pipeline(
        fused_points, ground_truth, original_fovs
    )
    
    # 生成报告
    report = evaluator.generate_report(results)
    print(report)

