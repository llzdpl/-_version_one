"""
流水线测试模块

测试各个组件的功能
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from typing import List

# 导入项目模块
from src.data_generator import (
    MicrotubuleGenerator, 
    PerturbationGenerator, 
    BenchmarkDataset
)
from src.registration.rigid_registration import ICPRegistration, WeightedICPRegistration
from src.registration.non_rigid_registration import CPDRegistration
from src.fusion.uncertainty_model import AnisotropicUncertainty
from src.fusion.gmm_fusion import ErrorAwareFusion, BayesianFusion
from src.deduplication.adaptive_dedup import AdaptiveDeduplication, UncertaintyAwareDeduplication
from src.evaluation.metrics import ComprehensiveEvaluator


class TestDataGenerator:
    """测试数据生成模块"""
    
    def setup_method(self):
        """设置测试环境"""
        np.random.seed(42)
        
    def test_microtubule_generator(self):
        """测试微管生成"""
        generator = MicrotubuleGenerator()
        points, tube_ids, uncertainties = generator.generate_full_fov_microtubules()
        
        assert len(points) > 0
        assert len(points) == len(tube_ids)
        assert len(points) == len(uncertainties)
        assert points.shape[1] == 3
        assert uncertainties.shape[1] == 3
        
    def test_perturbation_generator(self):
        """测试扰动生成"""
        generator = PerturbationGenerator()
        
        points = np.random.rand(100, 3) * 5
        
        # Z轴扰动
        perturbed_z, z_shift = generator.apply_z_shift(points)
        assert np.allclose(perturbed_z[:, :2], points[:, :2])
        assert not np.allclose(perturbed_z[:, 2], points[:, 2])
        
        # 尺度扰动
        perturbed_scale, scale = generator.apply_scale(points)
        assert scale != 1.0
        
        # 旋转扰动
        perturbed_rot, rot_matrix = generator.apply_rotation(points)
        assert rot_matrix.shape == (3, 3)
        
    def test_benchmark_dataset(self):
        """测试Benchmark数据集"""
        dataset = BenchmarkDataset()
        data = dataset.generate(add_noise=True)
        
        assert 'ground_truth' in data
        assert 'original_fovs' in data
        assert 'perturbed_fovs' in data
        assert len(data['perturbed_fovs']) > 0


class TestRegistration:
    """测试配准模块"""
    
    def setup_method(self):
        """设置测试环境"""
        np.random.seed(42)
        
        # 创建测试数据
        self.source = np.random.rand(100, 3) * 5
        
        # 应用已知变换
        from scipy.spatial.transform import Rotation
        angle = np.deg2rad(5)
        self.true_R = Rotation.from_euler('z', angle).as_matrix()
        self.true_t = np.array([0.5, 0.3, 0.2])
        
        self.target = (self.source @ self.true_R.T) + self.true_t
        self.target += np.random.randn(*self.target.shape) * 0.01
        
    def test_icp_registration(self):
        """测试ICP配准"""
        icp = ICPRegistration()
        result = icp.register(self.source, self.target, estimate_scale=False)
        
        assert result.rmse < 0.1
        assert result.fitness > 0.8
        assert result.converged
        
    def test_weighted_icp(self):
        """测试加权ICP"""
        icp = WeightedICPRegistration()
        uncertainties = np.ones((len(self.source), 3)) * 0.02
        
        result = icp.register_with_uncertainty(
            self.source, self.target, uncertainties
        )
        
        assert result.rmse < 0.1
        
    def test_cpd_registration(self):
        """测试CPD配准"""
        cpd = CPDRegistration(mode="rigid")
        result = cpd.register(self.source, self.target)
        
        assert result.converged
        assert len(result.transformed_points) == len(self.source)


class TestFusion:
    """测试融合模块"""
    
    def setup_method(self):
        """设置测试环境"""
        np.random.seed(42)
        
    def test_uncertainty_model(self):
        """测试不确定度模型"""
        model = AnisotropicUncertainty(sigma_xy=0.02, sigma_z=0.05)
        
        points = np.random.rand(10, 3)
        sigma = np.column_stack([
            np.full(10, 0.02),
            np.full(10, 0.02),
            np.full(10, 0.05)
        ])
        
        estimates = model.estimate_uncertainty(points, sigma)
        
        assert len(estimates) == 10
        assert estimates[0].covariance.shape == (3, 3)
        assert estimates[0].is_anisotropic
        
    def test_weighted_average(self):
        """测试加权平均"""
        model = AnisotropicUncertainty()
        
        pt1 = np.array([1.0, 2.0, 3.0])
        pt2 = np.array([1.1, 1.9, 3.1])
        cov1 = np.diag([0.02, 0.02, 0.05])**2
        cov2 = np.diag([0.03, 0.03, 0.04])**2
        
        fused_pt, fused_cov = model.compute_weighted_average(
            [pt1, pt2], [cov1, cov2]
        )
        
        # 融合点应该在两点之间
        assert np.all(fused_pt >= np.minimum(pt1, pt2) - 0.1)
        assert np.all(fused_pt <= np.maximum(pt1, pt2) + 0.1)
        
    def test_error_aware_fusion(self):
        """测试误差感知融合"""
        fusion = ErrorAwareFusion()
        
        points1 = np.random.rand(20, 3)
        points2 = points1[:10] + np.random.randn(10, 3) * 0.02
        points2 = np.vstack([points2, np.random.rand(10, 3)])
        
        cov1 = np.array([np.diag([0.02, 0.02, 0.05])**2 for _ in range(20)])
        cov2 = np.array([np.diag([0.02, 0.02, 0.05])**2 for _ in range(20)])
        
        fused_pts, fused_covs, probs = fusion.probabilistic_correspondence_fusion(
            points1, points2, cov1, cov2
        )
        
        assert len(fused_pts) <= len(points1) + len(points2)
        
    def test_bayesian_fusion(self):
        """测试贝叶斯融合"""
        bayesian = BayesianFusion()
        
        observations = [
            np.array([1.0, 2.0, 3.0]),
            np.array([1.02, 1.98, 3.05])
        ]
        obs_covs = [
            np.diag([0.02, 0.02, 0.05])**2,
            np.diag([0.03, 0.03, 0.04])**2
        ]
        
        posterior_mean, posterior_cov = bayesian.compute_posterior(
            observations, obs_covs
        )
        
        # 后验不确定度应该小于各观测
        assert np.all(np.diag(posterior_cov) <= np.diag(obs_covs[0]))


class TestDeduplication:
    """测试去重模块"""
    
    def setup_method(self):
        """设置测试环境"""
        np.random.seed(42)
        
        # 创建带重复的测试数据
        self.base_points = np.random.rand(50, 3) * 5
        duplicates = self.base_points[:20] + np.random.randn(20, 3) * 0.02
        self.points = np.vstack([self.base_points, duplicates])
        self.covariances = np.array([
            np.diag([0.02, 0.02, 0.05])**2 for _ in range(len(self.points))
        ])
        
    def test_adaptive_dedup(self):
        """测试自适应去重"""
        dedup = AdaptiveDeduplication()
        result = dedup.deduplicate(self.points, self.covariances)
        
        assert len(result.deduplicated_points) < len(self.points)
        assert result.n_removed > 0
        
    def test_uncertainty_aware_dedup(self):
        """测试不确定度感知去重"""
        dedup = UncertaintyAwareDeduplication()
        result = dedup.deduplicate(self.points, self.covariances)
        
        assert len(result.deduplicated_points) < len(self.points)


class TestEvaluation:
    """测试评估模块"""
    
    def setup_method(self):
        """设置测试环境"""
        np.random.seed(42)
        
        self.ground_truth = np.random.rand(100, 3) * 10
        self.fused_points = self.ground_truth + np.random.randn(100, 3) * 0.05
        self.original_fovs = [
            np.random.rand(60, 3) * 10,
            np.random.rand(60, 3) * 10
        ]
        
    def test_comprehensive_evaluation(self):
        """测试综合评估"""
        evaluator = ComprehensiveEvaluator()
        
        result = evaluator.evaluate_full_pipeline(
            self.fused_points,
            self.ground_truth,
            self.original_fovs
        )
        
        assert result.rmse > 0
        assert 0 <= result.precision <= 1
        assert 0 <= result.recall <= 1
        assert 0 <= result.coverage <= 1
        
    def test_report_generation(self):
        """测试报告生成"""
        evaluator = ComprehensiveEvaluator()
        
        result = evaluator.evaluate_full_pipeline(
            self.fused_points,
            self.ground_truth,
            self.original_fovs
        )
        
        report = evaluator.generate_report(result)
        
        assert "RMSE" in report
        assert "精确率" in report
        assert "召回率" in report


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("运行微管3D点云拼接测试套件")
    print("=" * 60)
    
    # 数据生成测试
    print("\n[测试] 数据生成模块...")
    test_data = TestDataGenerator()
    test_data.setup_method()
    test_data.test_microtubule_generator()
    test_data.test_perturbation_generator()
    test_data.test_benchmark_dataset()
    print("  ✓ 数据生成测试通过")
    
    # 配准测试
    print("\n[测试] 配准模块...")
    test_reg = TestRegistration()
    test_reg.setup_method()
    test_reg.test_icp_registration()
    test_reg.test_weighted_icp()
    test_reg.test_cpd_registration()
    print("  ✓ 配准测试通过")
    
    # 融合测试
    print("\n[测试] 融合模块...")
    test_fusion = TestFusion()
    test_fusion.setup_method()
    test_fusion.test_uncertainty_model()
    test_fusion.test_weighted_average()
    test_fusion.test_error_aware_fusion()
    test_fusion.test_bayesian_fusion()
    print("  ✓ 融合测试通过")
    
    # 去重测试
    print("\n[测试] 去重模块...")
    test_dedup = TestDeduplication()
    test_dedup.setup_method()
    test_dedup.test_adaptive_dedup()
    test_dedup.test_uncertainty_aware_dedup()
    print("  ✓ 去重测试通过")
    
    # 评估测试
    print("\n[测试] 评估模块...")
    test_eval = TestEvaluation()
    test_eval.setup_method()
    test_eval.test_comprehensive_evaluation()
    test_eval.test_report_generation()
    print("  ✓ 评估测试通过")
    
    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()

