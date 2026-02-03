"""
微管3D点云拼接主运行脚本

完整的算法流水线：
数据输入 → 视场分割 → 配准 → 坐标融合 → 去重 → 精度评估 → 可视化
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
import yaml
import argparse
from datetime import datetime

# 导入项目模块
from src.data_generator import BenchmarkDataset, FieldOfView
from src.registration.rigid_registration import ICPRegistration, WeightedICPRegistration
from src.registration.non_rigid_registration import CPDRegistration, HybridRegistration
from src.fusion.uncertainty_model import AnisotropicUncertainty, PropagatedUncertainty, UncertaintyFusion
from src.fusion.gmm_fusion import GMMFusion, ErrorAwareFusion, BayesianFusion
from src.deduplication.adaptive_dedup import (
    AdaptiveDeduplication, 
    DensityBasedDeduplication,
    UncertaintyAwareDeduplication
)
from src.evaluation.metrics import ComprehensiveEvaluator
from src.visualization.visualizer import PointCloudVisualizer, ResultVisualizer


@dataclass
class PipelineConfig:
    """流水线配置"""
    config_path: str = "config/config.yaml"
    registration_method: str = "hybrid"  # icp/cpd/hybrid
    fusion_method: str = "error_aware"   # gmm/error_aware/bayesian
    dedup_method: str = "adaptive"       # adaptive/density/uncertainty
    visualize: bool = True
    save_results: bool = True
    output_dir: str = "results"


class MicrotubuleStitchingPipeline:
    """
    微管3D点云拼接流水线
    
    完整实现从数据生成到评估可视化的全部流程
    """
    
    def __init__(self, config: PipelineConfig):
        """
        初始化流水线
        
        Args:
            config: 流水线配置
        """
        self.config = config
        
        with open(config.config_path, 'r', encoding='utf-8') as f:
            self.yaml_config = yaml.safe_load(f)
            
        # 初始化各模块
        self._init_modules()
        
        # 结果存储
        self.results = {}
        
    def _init_modules(self):
        """初始化各处理模块"""
        config_path = self.config.config_path
        
        # 数据生成
        self.dataset = BenchmarkDataset(config_path)
        
        # 配准模块
        if self.config.registration_method == "icp":
            self.registrator = WeightedICPRegistration(config_path)
        elif self.config.registration_method == "cpd":
            self.registrator = CPDRegistration(config_path, mode="nonrigid")
        else:  # hybrid
            self.registrator = HybridRegistration(config_path)
            
        # 不确定度模块
        self.uncertainty_model = AnisotropicUncertainty(config_path)
        self.uncertainty_propagation = PropagatedUncertainty(config_path)
        self.uncertainty_fusion = UncertaintyFusion(config_path)
        
        # 融合模块
        if self.config.fusion_method == "gmm":
            self.fusion = GMMFusion(config_path)
        elif self.config.fusion_method == "error_aware":
            self.fusion = ErrorAwareFusion(config_path)
        else:  # bayesian
            self.fusion = BayesianFusion(config_path)
            
        # 去重模块
        if self.config.dedup_method == "adaptive":
            self.deduplicator = AdaptiveDeduplication(config_path)
        elif self.config.dedup_method == "density":
            self.deduplicator = DensityBasedDeduplication(config_path)
        else:  # uncertainty
            self.deduplicator = UncertaintyAwareDeduplication(config_path)
            
        # 评估模块
        self.evaluator = ComprehensiveEvaluator(config_path)
        
        # 可视化模块
        self.point_visualizer = PointCloudVisualizer(config_path)
        self.result_visualizer = ResultVisualizer(config_path)
        
    def run(self) -> Dict:
        """
        运行完整流水线
        
        Returns:
            结果字典
        """
        print("=" * 60)
        print("微管3D点云拼接流水线")
        print("=" * 60)
        
        # Step 1: 数据生成
        print("\n[Step 1] 生成Benchmark数据集...")
        data = self._generate_data()
        
        # Step 2: 视场配准
        print("\n[Step 2] 执行视场配准...")
        registered_fovs = self._register_fovs(data['perturbed_fovs'])
        
        # Step 3: 不确定度建模
        print("\n[Step 3] 不确定度建模与传播...")
        fovs_with_uncertainty = self._model_uncertainty(registered_fovs)
        
        # Step 4: 点云融合
        print("\n[Step 4] 执行点云融合...")
        fused_points, fused_covs = self._fuse_point_clouds(fovs_with_uncertainty)
        
        # Step 5: 去重
        print("\n[Step 5] 执行去重...")
        dedup_result = self._deduplicate(fused_points, fused_covs)
        
        # Step 6: 评估
        print("\n[Step 6] 评估结果...")
        evaluation = self._evaluate(
            dedup_result.deduplicated_points,
            data['ground_truth']['points'],
            [fov.points for fov in data['perturbed_fovs']],
            dedup_result.deduplicated_covariances
        )
        
        # Step 7: 可视化
        if self.config.visualize:
            print("\n[Step 7] 生成可视化...")
            self._visualize(
                data, registered_fovs, 
                dedup_result.deduplicated_points,
                dedup_result.deduplicated_covariances,
                evaluation
            )
        
        # 保存结果
        if self.config.save_results:
            self._save_results(data, dedup_result, evaluation)
            
        # 汇总
        self.results = {
            'data': data,
            'registered_fovs': registered_fovs,
            'fused_points': dedup_result.deduplicated_points,
            'fused_covariances': dedup_result.deduplicated_covariances,
            'evaluation': evaluation
        }
        
        return self.results
    
    def _generate_data(self) -> Dict:
        """生成测试数据"""
        data = self.dataset.generate(add_noise=True)
        
        print(f"  Ground Truth 点数: {len(data['ground_truth']['points'])}")
        print(f"  视场数量: {len(data['perturbed_fovs'])}")
        
        # 统计扰动参数
        for fov in data['perturbed_fovs']:
            if fov.perturbation:
                print(f"  视场 {fov.fov_id}:")
                for key, value in fov.perturbation.items():
                    if key == 'rotation_matrix':
                        continue
                    print(f"    {key}: {value}")
                    
        return data
    
    def _register_fovs(self, fovs: List[FieldOfView]) -> List[Dict]:
        """
        配准所有视场
        
        Args:
            fovs: 视场列表
            
        Returns:
            配准后的视场信息列表
        """
        if len(fovs) < 2:
            return [{'points': fov.points, 'fov': fov} for fov in fovs]
            
        # 使用第一个视场作为参考
        reference_fov = fovs[0]
        registered_fovs = [{
            'points': reference_fov.points + reference_fov.global_offset,
            'fov': reference_fov,
            'transform': np.eye(4)
        }]
        
        for i, fov in enumerate(fovs[1:], 1):
            print(f"  配准视场 {fov.fov_id}...")
            
            # 转换到全局坐标
            global_points = fov.points + fov.global_offset
            
            # 找重叠区域
            ref_points = registered_fovs[-1]['points']
            
            # 执行配准
            if hasattr(self.registrator, 'register_with_uncertainty'):
                # 加权ICP
                result = self.registrator.register_with_uncertainty(
                    global_points, ref_points,
                    fov.uncertainty,
                    estimate_scale=True
                )
            elif hasattr(self.registrator, 'register'):
                # CPD或Hybrid
                result = self.registrator.register(global_points, ref_points)
            else:
                # 基础ICP
                result = self.registrator.register(global_points, ref_points, estimate_scale=True)
            
            # 获取变换后的点
            if hasattr(result, 'transformed_points'):
                transformed_pts = result.transformed_points
            else:
                transformed_pts = self.registrator.transform_points(
                    global_points, result.transformation
                )
            
            registered_fovs.append({
                'points': transformed_pts,
                'fov': fov,
                'transform': result.transformation if hasattr(result, 'transformation') else None,
                'registration_result': result
            })
            
            # 打印配准结果
            if hasattr(result, 'rmse'):
                print(f"    RMSE: {result.rmse:.4f}")
            if hasattr(result, 'fitness'):
                print(f"    Fitness: {result.fitness:.2%}")
                
        return registered_fovs
    
    def _model_uncertainty(self, registered_fovs: List[Dict]) -> List[Dict]:
        """
        建模不确定度
        
        Args:
            registered_fovs: 配准后的视场列表
            
        Returns:
            带不确定度的视场列表
        """
        fovs_with_uncertainty = []
        
        for fov_dict in registered_fovs:
            fov = fov_dict['fov']
            points = fov_dict['points']
            
            # 基础不确定度
            estimates = self.uncertainty_model.estimate_uncertainty(
                points, fov.uncertainty
            )
            covariances = np.array([e.covariance for e in estimates])
            
            # 传播配准不确定度
            if fov_dict.get('transform') is not None and fov_dict.get('registration_result'):
                reg_result = fov_dict['registration_result']
                
                # 估计配准不确定度
                if hasattr(reg_result, 'rmse'):
                    reg_uncertainty = self.uncertainty_propagation.estimate_registration_uncertainty(
                        fov.points, points, points
                    )
                    
                    # 传播到点云协方差
                    rotation = fov_dict['transform'][:3, :3]
                    covariances = self.uncertainty_propagation.propagate_through_rigid_transform(
                        points, covariances, rotation,
                        translation_uncertainty=reg_uncertainty['translation_uncertainty']
                    )
            
            fovs_with_uncertainty.append({
                'points': points,
                'covariances': covariances,
                'fov': fov
            })
            
        return fovs_with_uncertainty
    
    def _fuse_point_clouds(
        self, 
        fovs_with_uncertainty: List[Dict]
    ) -> tuple:
        """
        融合点云
        
        Args:
            fovs_with_uncertainty: 带不确定度的视场列表
            
        Returns:
            融合点云, 融合协方差
        """
        # 合并所有点
        all_points = np.vstack([f['points'] for f in fovs_with_uncertainty])
        all_covs = np.vstack([f['covariances'] for f in fovs_with_uncertainty])
        
        print(f"  合并点数: {len(all_points)}")
        
        if self.config.fusion_method == "gmm":
            # GMM融合
            result = self.fusion.local_gmm_fusion(
                all_points, all_covs,
                neighborhood_radius=0.15
            )
            fused_points, fused_covs = result
            
        elif self.config.fusion_method == "error_aware":
            # 误差感知融合
            # 先找对应组
            from scipy.spatial import KDTree
            tree = KDTree(all_points)
            
            groups = []
            used = set()
            threshold = self.yaml_config['deduplication']['base_threshold']
            
            for i in range(len(all_points)):
                if i in used:
                    continue
                neighbors = tree.query_ball_point(all_points[i], threshold)
                groups.append(neighbors)
                used.update(neighbors)
            
            fused_points, fused_covs, _ = self.fusion.fuse_with_error_awareness(
                all_points, all_covs, groups
            )
            
        else:  # bayesian
            # 贝叶斯顺序融合
            points_seq = [f['points'] for f in fovs_with_uncertainty]
            covs_seq = [f['covariances'] for f in fovs_with_uncertainty]
            
            fused_points, fused_covs = self.fusion.sequential_fusion(
                points_seq, covs_seq
            )
        
        print(f"  融合后点数: {len(fused_points)}")
        
        return fused_points, fused_covs
    
    def _deduplicate(
        self, 
        points: np.ndarray, 
        covariances: np.ndarray
    ):
        """
        去重
        
        Args:
            points: 点云
            covariances: 协方差
            
        Returns:
            去重结果
        """
        print(f"  去重前点数: {len(points)}")
        
        if self.config.dedup_method == "adaptive":
            result = self.deduplicator.deduplicate(points, covariances)
        elif self.config.dedup_method == "density":
            result = self.deduplicator.deduplicate(points, covariances)
        else:  # uncertainty
            result = self.deduplicator.deduplicate(points, covariances)
            
        print(f"  去重后点数: {len(result.deduplicated_points)}")
        print(f"  移除点数: {result.n_removed}")
        
        return result
    
    def _evaluate(
        self, 
        fused_points: np.ndarray,
        ground_truth: np.ndarray,
        original_fovs: List[np.ndarray],
        covariances: np.ndarray = None
    ):
        """
        评估结果
        
        Args:
            fused_points: 融合点云
            ground_truth: Ground truth
            original_fovs: 原始视场列表
            covariances: 协方差
            
        Returns:
            评估结果
        """
        result = self.evaluator.evaluate_full_pipeline(
            fused_points, ground_truth, original_fovs,
            fused_covariances=covariances
        )
        
        # 生成报告
        report = self.evaluator.generate_report(result)
        print("\n" + report)
        
        return result
    
    def _visualize(
        self, 
        data: Dict,
        registered_fovs: List[Dict],
        fused_points: np.ndarray,
        fused_covs: np.ndarray,
        evaluation
    ):
        """生成可视化"""
        # 可视化原始视场和融合结果
        fov_points = [f['points'] for f in registered_fovs]
        gt_points = data['ground_truth']['points']
        
        self.result_visualizer.plot_fusion_process(
            fov_points, fused_points, gt_points,
            title="视场融合过程"
        )
        
        # 误差分布
        from scipy.spatial import KDTree
        tree = KDTree(gt_points)
        _, indices = tree.query(fused_points)
        errors = fused_points - gt_points[indices]
        
        self.result_visualizer.plot_error_distribution(
            errors, title="融合误差分布"
        )
        
    def _save_results(self, data: Dict, dedup_result, evaluation):
        """保存结果"""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存点云
        np.save(
            os.path.join(self.config.output_dir, f"fused_points_{timestamp}.npy"),
            dedup_result.deduplicated_points
        )
        np.save(
            os.path.join(self.config.output_dir, f"ground_truth_{timestamp}.npy"),
            data['ground_truth']['points']
        )
        
        # 保存评估报告
        report = self.evaluator.generate_report(evaluation)
        with open(os.path.join(self.config.output_dir, f"report_{timestamp}.txt"), 'w', encoding='utf-8') as f:
            f.write(report)
            
        print(f"\n结果已保存到: {self.config.output_dir}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="微管3D点云拼接流水线")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--registration", type=str, default="hybrid", 
                       choices=["icp", "cpd", "hybrid"], help="配准方法")
    parser.add_argument("--fusion", type=str, default="error_aware",
                       choices=["gmm", "error_aware", "bayesian"], help="融合方法")
    parser.add_argument("--dedup", type=str, default="adaptive",
                       choices=["adaptive", "density", "uncertainty"], help="去重方法")
    parser.add_argument("--no-visualize", action="store_true", help="禁用可视化")
    parser.add_argument("--output", type=str, default="results", help="输出目录")
    
    args = parser.parse_args()
    
    config = PipelineConfig(
        config_path=args.config,
        registration_method=args.registration,
        fusion_method=args.fusion,
        dedup_method=args.dedup,
        visualize=not args.no_visualize,
        output_dir=args.output
    )
    
    pipeline = MicrotubuleStitchingPipeline(config)
    results = pipeline.run()
    
    return results


if __name__ == "__main__":
    main()

