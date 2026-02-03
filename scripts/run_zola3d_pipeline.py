"""
ZOLA-3D 真实数据集处理流水线

使用真实的ZOLA-3D微管数据进行：
数据加载 → 视场分割 → 配准 → 融合 → 去重 → 评估 → 可视化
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
from src.data_loader import ZOLA3DDataLoader, ZOLA3DBenchmarkDataset, load_zola3d_dataset
from src.registration.rigid_registration import ICPRegistration, WeightedICPRegistration
from src.registration.non_rigid_registration import CPDRegistration, HybridRegistration
from src.fusion.uncertainty_model import AnisotropicUncertainty, PropagatedUncertainty
from src.fusion.gmm_fusion import GMMFusion, ErrorAwareFusion, BayesianFusion
from src.deduplication.adaptive_dedup import AdaptiveDeduplication, UncertaintyAwareDeduplication
from src.evaluation.metrics import ComprehensiveEvaluator
from src.visualization.visualizer import PointCloudVisualizer, ResultVisualizer


@dataclass 
class ZOLA3DPipelineConfig:
    """ZOLA-3D流水线配置"""
    data_path: str = r"C:\Users\Administrator\datasets\ZOLA-3D microtubules\sample-1\data.csv"
    config_path: str = "config/config.yaml"
    nrows: Optional[int] = None        # 加载行数限制（None=全部）
    fov_grid: tuple = (3, 3)           # 视场网格
    overlap: float = 0.2               # 重叠比例
    registration_method: str = "hybrid"
    fusion_method: str = "error_aware"
    dedup_method: str = "adaptive"
    visualize: bool = True
    save_results: bool = True
    output_dir: str = "results/zola3d"


class ZOLA3DStitchingPipeline:
    """
    ZOLA-3D 微管点云拼接流水线
    
    处理真实的SMLM微管数据
    """
    
    def __init__(self, config: ZOLA3DPipelineConfig):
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
        
        # 数据存储
        self.dataset = None
        self.results = {}
        
    def _init_modules(self):
        """初始化处理模块"""
        config_path = self.config.config_path
        
        # 配准模块
        if self.config.registration_method == "icp":
            self.registrator = WeightedICPRegistration(config_path)
        elif self.config.registration_method == "cpd":
            self.registrator = CPDRegistration(config_path, mode="nonrigid")
        else:
            self.registrator = HybridRegistration(config_path)
            
        # 不确定度模块
        self.uncertainty_model = AnisotropicUncertainty(config_path)
        self.uncertainty_propagation = PropagatedUncertainty(config_path)
        
        # 融合模块
        if self.config.fusion_method == "gmm":
            self.fusion = GMMFusion(config_path)
        elif self.config.fusion_method == "error_aware":
            self.fusion = ErrorAwareFusion(config_path)
        else:
            self.fusion = BayesianFusion(config_path)
            
        # 去重模块
        if self.config.dedup_method == "adaptive":
            self.deduplicator = AdaptiveDeduplication(config_path)
        elif self.config.dedup_method == "density":
            from src.deduplication.adaptive_dedup import DensityBasedDeduplication
            self.deduplicator = DensityBasedDeduplication(config_path)
        else:
            self.deduplicator = UncertaintyAwareDeduplication(config_path)
            
        # 评估和可视化
        self.evaluator = ComprehensiveEvaluator(config_path)
        self.point_visualizer = PointCloudVisualizer(config_path)
        self.result_visualizer = ResultVisualizer(config_path)
        
    def run(self) -> Dict:
        """
        运行完整流水线
        
        Returns:
            结果字典
        """
        print("=" * 70)
        print("ZOLA-3D 微管3D点云拼接流水线")
        print("=" * 70)
        
        # Step 1: 加载数据
        print("\n[Step 1] 加载ZOLA-3D数据集...")
        data = self._load_data()
        
        # Step 2: 配准
        print("\n[Step 2] 执行视场配准...")
        registered_fovs = self._register_fovs(data['perturbed_fovs'])
        
        # Step 3: 构建协方差矩阵
        print("\n[Step 3] 构建不确定度模型...")
        fovs_with_covariance = self._build_covariances(registered_fovs)
        
        # Step 4: 融合
        print("\n[Step 4] 执行点云融合...")
        fused_points, fused_covs = self._fuse_point_clouds(fovs_with_covariance)
        
        # Step 5: 去重
        print("\n[Step 5] 执行自适应去重...")
        dedup_result = self._deduplicate(fused_points, fused_covs)
        
        # Step 6: 评估
        print("\n[Step 6] 评估结果...")
        evaluation = self._evaluate(
            dedup_result.deduplicated_points,
            data['ground_truth']['points'],
            [fov['points'] for fov in fovs_with_covariance],
            dedup_result.deduplicated_covariances
        )
        
        # Step 7: 可视化
        if self.config.visualize:
            print("\n[Step 7] 生成可视化...")
            self._visualize(data, fovs_with_covariance, dedup_result, evaluation)
            
        # 保存结果
        if self.config.save_results:
            self._save_results(data, dedup_result, evaluation)
            
        self.results = {
            'data': data,
            'registered_fovs': registered_fovs,
            'fused_points': dedup_result.deduplicated_points,
            'fused_covariances': dedup_result.deduplicated_covariances,
            'evaluation': evaluation
        }
        
        return self.results
    
    def _load_data(self) -> Dict:
        """加载ZOLA-3D数据"""
        self.dataset = ZOLA3DBenchmarkDataset(
            self.config.data_path,
            self.config.config_path
        )
        
        # 加载数据
        self.dataset.load_and_prepare(
            nrows=self.config.nrows,
            quality_filter=True,
            max_chi2=2.0
        )
        
        # 生成benchmark
        data = self.dataset.generate_benchmark(
            fov_grid=self.config.fov_grid,
            overlap=self.config.overlap,
            add_perturbation=True
        )
        
        print(f"\n数据加载完成:")
        print(f"  Ground Truth 点数: {len(data['ground_truth']['points'])}")
        print(f"  视场数量: {len(data['perturbed_fovs'])}")
        
        return data
    
    def _register_fovs(self, fovs) -> List[Dict]:
        """配准所有视场"""
        if len(fovs) < 2:
            return [{'points': fov.points + fov.global_offset, 
                    'fov': fov,
                    'uncertainties': fov.uncertainties} for fov in fovs]
            
        # 使用第一个视场作为参考
        reference = fovs[0]
        registered = [{
            'points': reference.points + reference.global_offset,
            'fov': reference,
            'uncertainties': reference.uncertainties,
            'transform': np.eye(4)
        }]
        
        for i, fov in enumerate(fovs[1:], 1):
            print(f"  配准视场 {fov.fov_id}...")
            
            # 转换到全局坐标
            global_points = fov.points + fov.global_offset
            ref_points = registered[-1]['points']
            
            # 使用加权ICP（考虑不确定度）
            if hasattr(self.registrator, 'register_with_uncertainty'):
                result = self.registrator.register_with_uncertainty(
                    global_points, ref_points,
                    fov.uncertainties,
                    estimate_scale=True
                )
                transformed = self.registrator.transform_points(
                    global_points, result.transformation
                )
            elif hasattr(self.registrator, 'register'):
                result = self.registrator.register(global_points, ref_points)
                if hasattr(result, 'transformed_points'):
                    transformed = result.transformed_points
                else:
                    transformed = global_points
            else:
                transformed = global_points
                result = None
                
            registered.append({
                'points': transformed,
                'fov': fov,
                'uncertainties': fov.uncertainties,
                'transform': result.transformation if hasattr(result, 'transformation') else np.eye(4),
                'result': result
            })
            
            if result and hasattr(result, 'rmse'):
                print(f"    RMSE: {result.rmse:.4f}")
                
        return registered
    
    def _build_covariances(self, registered_fovs: List[Dict]) -> List[Dict]:
        """为每个点构建协方差矩阵"""
        fovs_with_cov = []
        
        for fov_dict in registered_fovs:
            uncertainties = fov_dict['uncertainties']
            n_points = len(fov_dict['points'])
            
            # 构建各向异性协方差矩阵
            covariances = np.zeros((n_points, 3, 3))
            for i in range(n_points):
                covariances[i] = np.diag(uncertainties[i]**2)
                
            fov_dict['covariances'] = covariances
            fovs_with_cov.append(fov_dict)
            
        return fovs_with_cov
    
    def _fuse_point_clouds(self, fovs: List[Dict]) -> tuple:
        """融合点云"""
        # 合并所有点
        all_points = np.vstack([f['points'] for f in fovs])
        all_covs = np.vstack([f['covariances'] for f in fovs])
        
        print(f"  合并点数: {len(all_points)}")
        
        if self.config.fusion_method == "gmm":
            fused_points, fused_covs = self.fusion.local_gmm_fusion(
                all_points, all_covs, neighborhood_radius=0.1
            )
        elif self.config.fusion_method == "error_aware":
            # 找对应组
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
        else:
            points_seq = [f['points'] for f in fovs]
            covs_seq = [f['covariances'] for f in fovs]
            fused_points, fused_covs = self.fusion.sequential_fusion(
                points_seq, covs_seq
            )
            
        print(f"  融合后点数: {len(fused_points)}")
        return fused_points, fused_covs
    
    def _deduplicate(self, points, covariances):
        """去重"""
        print(f"  去重前点数: {len(points)}")
        result = self.deduplicator.deduplicate(points, covariances)
        print(f"  去重后点数: {len(result.deduplicated_points)}")
        print(f"  移除点数: {result.n_removed}")
        return result
    
    def _evaluate(self, fused_points, ground_truth, original_fovs, covariances=None):
        """评估"""
        result = self.evaluator.evaluate_full_pipeline(
            fused_points, ground_truth, original_fovs,
            fused_covariances=covariances
        )
        
        report = self.evaluator.generate_report(result)
        print("\n" + report)
        
        return result
    
    def _visualize(self, data, fovs, dedup_result, evaluation):
        """可视化"""
        # 提取数据
        fov_points = [f['points'] for f in fovs]
        fused = dedup_result.deduplicated_points
        gt = data['ground_truth']['points']
        
        # 融合过程可视化
        self.result_visualizer.plot_fusion_process(
            fov_points, fused, gt,
            title="ZOLA-3D 微管视场融合"
        )
        
        # 误差分布
        from scipy.spatial import KDTree
        tree = KDTree(gt)
        _, indices = tree.query(fused)
        errors = fused - gt[indices]
        
        self.result_visualizer.plot_error_distribution(
            errors, title="ZOLA-3D 融合误差分布"
        )
        
    def _save_results(self, data, dedup_result, evaluation):
        """保存结果"""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存点云
        np.save(
            os.path.join(self.config.output_dir, f"fused_points_{timestamp}.npy"),
            dedup_result.deduplicated_points
        )
        
        # 保存报告
        report = self.evaluator.generate_report(evaluation)
        with open(os.path.join(self.config.output_dir, f"report_{timestamp}.txt"), 
                  'w', encoding='utf-8') as f:
            f.write(report)
            
        print(f"\n结果已保存到: {self.config.output_dir}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="ZOLA-3D微管点云拼接流水线")
    parser.add_argument("--data", type=str, 
                       default=r"C:\Users\Administrator\datasets\ZOLA-3D microtubules\sample-1\data.csv",
                       help="ZOLA-3D数据文件路径")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="配置文件路径")
    parser.add_argument("--nrows", type=int, default=None,
                       help="加载行数限制（测试用）")
    parser.add_argument("--grid", type=str, default="3,3",
                       help="视场网格（如 3,3）")
    parser.add_argument("--registration", type=str, default="hybrid",
                       choices=["icp", "cpd", "hybrid"])
    parser.add_argument("--fusion", type=str, default="error_aware",
                       choices=["gmm", "error_aware", "bayesian"])
    parser.add_argument("--dedup", type=str, default="adaptive",
                       choices=["adaptive", "density", "uncertainty"])
    parser.add_argument("--no-visualize", action="store_true")
    parser.add_argument("--output", type=str, default="results/zola3d")
    
    args = parser.parse_args()
    
    # 解析网格参数
    grid = tuple(map(int, args.grid.split(',')))
    
    config = ZOLA3DPipelineConfig(
        data_path=args.data,
        config_path=args.config,
        nrows=args.nrows,
        fov_grid=grid,
        registration_method=args.registration,
        fusion_method=args.fusion,
        dedup_method=args.dedup,
        visualize=not args.no_visualize,
        output_dir=args.output
    )
    
    pipeline = ZOLA3DStitchingPipeline(config)
    results = pipeline.run()
    
    return results


if __name__ == "__main__":
    main()

