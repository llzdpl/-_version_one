"""
使用真实ZOLA-3D数据运行微管3D点云拼接流水线

数据集: C:\Users\Administrator\datasets\ZOLA-3D microtubules
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import argparse
from datetime import datetime

# 导入项目模块
from src.data_loader import (
    ZOLA3DLoader, 
    FOVSplitter, 
    RealDataBenchmark,
    create_real_benchmark
)
from src.registration.rigid_registration import ICPRegistration, WeightedICPRegistration
from src.registration.non_rigid_registration import HybridRegistration
from src.fusion.uncertainty_model import AnisotropicUncertainty, UncertaintyFusion
from src.fusion.gmm_fusion import ErrorAwareFusion, BayesianFusion
from src.deduplication.adaptive_dedup import AdaptiveDeduplication
from src.evaluation.metrics import ComprehensiveEvaluator
from src.visualization.visualizer import PointCloudVisualizer, ResultVisualizer


class RealDataPipeline:
    """
    真实数据处理流水线
    """
    
    def __init__(
        self, 
        data_path: str,
        config_path: str = "config/config.yaml",
        max_points: int = 50000
    ):
        """
        初始化流水线
        
        Args:
            data_path: ZOLA-3D数据集路径
            config_path: 配置文件路径
            max_points: 最大加载点数
        """
        self.data_path = data_path
        self.config_path = config_path
        self.max_points = max_points
        
        # 初始化模块
        self.benchmark_gen = RealDataBenchmark(data_path, config_path)
        self.registrator = HybridRegistration(config_path)
        self.uncertainty_model = AnisotropicUncertainty(config_path)
        self.fusion = ErrorAwareFusion(config_path)
        self.deduplicator = AdaptiveDeduplication(config_path)
        self.evaluator = ComprehensiveEvaluator(config_path)
        self.visualizer = PointCloudVisualizer(config_path)
        self.result_viz = ResultVisualizer(config_path)
        
    def run(self, visualize: bool = True) -> dict:
        """
        运行完整流水线
        
        Args:
            visualize: 是否可视化
            
        Returns:
            结果字典
        """
        print("=" * 60)
        print("真实ZOLA-3D数据 - 微管3D点云拼接流水线")
        print("=" * 60)
        
        # Step 1: 生成Benchmark
        print("\n[Step 1] 生成真实数据Benchmark...")
        benchmark = self.benchmark_gen.generate_benchmark(
            max_points=self.max_points,
            apply_perturbations=True
        )
        
        ground_truth = benchmark['ground_truth']['points']
        perturbed_fovs = benchmark['perturbed_fovs']
        
        print(f"  Ground Truth点数: {len(ground_truth)}")
        print(f"  视场数量: {len(perturbed_fovs)}")
        
        # Step 2: 视场配准
        print("\n[Step 2] 执行视场配准...")
        registered_fovs = self._register_fovs(perturbed_fovs)
        
        # Step 3: 不确定度建模
        print("\n[Step 3] 不确定度建模...")
        fovs_with_uncertainty = self._model_uncertainty(
            registered_fovs, benchmark['original_fovs']
        )
        
        # Step 4: 点云融合
        print("\n[Step 4] 执行点云融合...")
        fused_points, fused_covs = self._fuse_point_clouds(fovs_with_uncertainty)
        
        # Step 5: 去重
        print("\n[Step 5] 执行去重...")
        dedup_result = self.deduplicator.deduplicate(fused_points, fused_covs)
        
        final_points = dedup_result.deduplicated_points
        final_covs = dedup_result.deduplicated_covariances
        
        print(f"  融合前点数: {len(fused_points)}")
        print(f"  去重后点数: {len(final_points)}")
        
        # Step 6: 评估
        print("\n[Step 6] 评估结果...")
        original_points_list = [fov['points'] for fov in perturbed_fovs]
        
        evaluation = self.evaluator.evaluate_full_pipeline(
            final_points, ground_truth, original_points_list,
            fused_covariances=final_covs
        )
        
        report = self.evaluator.generate_report(evaluation)
        print("\n" + report)
        
        # Step 7: 可视化
        if visualize:
            print("\n[Step 7] 生成可视化...")
            self._visualize(
                ground_truth, 
                [f['points'] for f in registered_fovs],
                final_points,
                evaluation
            )
        
        return {
            'ground_truth': ground_truth,
            'fused_points': final_points,
            'fused_covariances': final_covs,
            'evaluation': evaluation,
            'benchmark': benchmark
        }
    
    def _register_fovs(self, fovs: list) -> list:
        """配准所有视场"""
        if len(fovs) < 2:
            return [{'points': fov['global_points'], 'fov': fov} for fov in fovs]
        
        # 使用第一个视场作为参考
        reference = fovs[0]
        registered = [{
            'points': reference['global_points'],
            'fov': reference,
            'transform': np.eye(4)
        }]
        
        for i, fov in enumerate(fovs[1:], 1):
            print(f"  配准视场 {fov['fov_id']}...", end=' ')
            
            source = fov['global_points']
            target = registered[-1]['points']
            
            # 使用混合配准
            result = self.registrator.register(source, target, w=0.1)
            
            transformed = result.transformed_points
            
            registered.append({
                'points': transformed,
                'fov': fov,
                'registration_result': result
            })
            
            print(f"σ²={result.sigma2:.6f}, iter={result.iterations}")
            
        return registered
    
    def _model_uncertainty(self, registered_fovs: list, original_fovs: list) -> list:
        """建模不确定度"""
        fovs_with_uncertainty = []
        
        for i, reg_fov in enumerate(registered_fovs):
            points = reg_fov['points']
            orig_fov = original_fovs[i]
            
            # 使用原始CRLB作为不确定度
            uncertainties = orig_fov['uncertainty']
            
            # 估计协方差矩阵
            estimates = self.uncertainty_model.estimate_uncertainty(
                points, uncertainties
            )
            covariances = np.array([e.covariance for e in estimates])
            
            fovs_with_uncertainty.append({
                'points': points,
                'covariances': covariances,
                'fov': orig_fov
            })
            
        return fovs_with_uncertainty
    
    def _fuse_point_clouds(self, fovs_with_uncertainty: list) -> tuple:
        """融合点云"""
        from scipy.spatial import KDTree
        
        # 合并所有点
        all_points = np.vstack([f['points'] for f in fovs_with_uncertainty])
        all_covs = np.vstack([f['covariances'] for f in fovs_with_uncertainty])
        
        print(f"  合并点数: {len(all_points)}")
        
        # 找对应组
        tree = KDTree(all_points)
        threshold = 0.05  # 50nm
        
        groups = []
        used = set()
        
        for i in range(len(all_points)):
            if i in used:
                continue
            neighbors = tree.query_ball_point(all_points[i], threshold)
            groups.append(neighbors)
            used.update(neighbors)
        
        # 误差感知融合
        fused_points, fused_covs, _ = self.fusion.fuse_with_error_awareness(
            all_points, all_covs, groups
        )
        
        print(f"  融合后点数: {len(fused_points)}")
        
        return fused_points, fused_covs
    
    def _visualize(
        self, 
        ground_truth: np.ndarray,
        registered_fovs: list,
        fused_points: np.ndarray,
        evaluation
    ):
        """生成可视化"""
        # 融合过程可视化
        self.result_viz.plot_fusion_process(
            registered_fovs, fused_points, ground_truth,
            title="ZOLA-3D 微管点云融合"
        )
        
        # 误差分布
        from scipy.spatial import KDTree
        tree = KDTree(ground_truth)
        _, indices = tree.query(fused_points)
        errors = fused_points - ground_truth[indices]
        
        self.result_viz.plot_error_distribution(
            errors, title="配准融合误差分布"
        )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="ZOLA-3D真实数据处理")
    parser.add_argument(
        "--data-path", 
        type=str, 
        default=r"C:\Users\Administrator\datasets\ZOLA-3D microtubules",
        help="数据集路径"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--max-points", 
        type=int, 
        default=50000,
        help="最大加载点数"
    )
    parser.add_argument(
        "--no-visualize", 
        action="store_true",
        help="禁用可视化"
    )
    
    args = parser.parse_args()
    
    pipeline = RealDataPipeline(
        data_path=args.data_path,
        config_path=args.config,
        max_points=args.max_points
    )
    
    results = pipeline.run(visualize=not args.no_visualize)
    
    # 保存结果
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    np.save(f"{output_dir}/fused_points_{timestamp}.npy", results['fused_points'])
    
    print(f"\n结果已保存到: {output_dir}")
    
    return results


if __name__ == "__main__":
    main()

