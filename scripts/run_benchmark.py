"""
完整Benchmark测试脚本

测试两种场景：
1. 理想配准（使用已知扰动参数）
2. 盲配准（不使用已知扰动参数，纯ICP）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from datetime import datetime
from scipy.spatial.transform import Rotation
from scipy.spatial import KDTree

# 导入模块
from src.data_loader import create_real_benchmark
from src.registration.rigid_registration import ICPRegistration, WeightedICPRegistration
from src.registration.non_rigid_registration import CPDRegistration, HybridRegistration
from src.fusion.uncertainty_model import AnisotropicUncertainty
from src.fusion.gmm_fusion import ErrorAwareFusion
from src.deduplication.adaptive_dedup import AdaptiveDeduplication
from src.evaluation.metrics import ComprehensiveEvaluator


def run_registration_with_known_params(perturbed_fovs, original_fovs):
    """使用已知扰动参数进行配准（理想情况）"""
    print("\n  方法: 已知扰动参数反向校正")
    
    registered_fovs = []
    
    for i, fov in enumerate(perturbed_fovs):
        orig_fov = original_fovs[i]
        perturbation = fov.get('perturbation', {})
        
        z_shift = perturbation.get('z_shift', 0)
        scale = perturbation.get('scale', 1.0)
        rot_angles = perturbation.get('rotation_angles', [0, 0, 0])
        
        perturbed_pts = fov['global_points'].copy()
        
        # 原始变换顺序是: Z偏移 -> 尺度 -> 旋转
        # 反向校正顺序是: 反旋转 -> 反尺度 -> 反Z偏移
        
        # 计算原始中心（未扰动数据的中心）
        orig_center = np.mean(orig_fov['global_points'], axis=0)
        curr_center = np.mean(perturbed_pts, axis=0)
        
        # Step 1: 反向旋转 (围绕当前中心)
        if rot_angles is not None and np.any(rot_angles):
            rot_inv = Rotation.from_euler('xyz', -np.deg2rad(rot_angles))
            perturbed_pts = (perturbed_pts - curr_center) @ rot_inv.as_matrix().T + curr_center
        
        # Step 2: 反向尺度 (围绕当前中心)
        if abs(scale - 1.0) > 1e-6:
            perturbed_pts = (perturbed_pts - curr_center) / scale + curr_center
        
        # Step 3: 反向Z偏移
        perturbed_pts[:, 2] -= z_shift
        
        fov['registered_points'] = perturbed_pts
        registered_fovs.append(fov)
        
        # 验证校正效果
        if len(orig_fov['global_points']) == len(perturbed_pts):
            error = np.mean(np.sqrt(np.sum((perturbed_pts - orig_fov['global_points'])**2, axis=1)))
            print(f"    视场 {fov['fov_id']}: 校正后平均误差={error*1000:.2f} nm")
    
    return registered_fovs


def run_registration_blind_icp(perturbed_fovs, original_fovs):
    """盲配准 - 纯ICP（不使用已知扰动参数）"""
    print("\n  方法: 盲ICP配准")
    
    icp = WeightedICPRegistration()
    registered_fovs = []
    
    # 第一个视场作为参考
    ref_fov = perturbed_fovs[0]
    ref_points = ref_fov['global_points']
    ref_fov['registered_points'] = ref_points
    registered_fovs.append(ref_fov)
    
    all_target_points = [ref_points]
    
    for i, fov in enumerate(perturbed_fovs[1:], 1):
        source = fov['global_points']
        source_unc = original_fovs[i]['uncertainty']
        target = np.vstack(all_target_points)
        
        # 找重叠区域
        tree = KDTree(target)
        distances, _ = tree.query(source)
        
        # 使用较大的搜索范围
        overlap_mask = distances < 2.0  # 2μm
        
        if np.sum(overlap_mask) < 20:
            print(f"    视场 {fov['fov_id']}: 无重叠区域")
            fov['registered_points'] = source
        else:
            try:
                result = icp.register_with_uncertainty(
                    source, target, source_unc, estimate_scale=True
                )
                transformed = icp.transform_points(source, result.transformation)
                fov['registered_points'] = transformed
                print(f"    视场 {fov['fov_id']}: RMSE={result.rmse:.4f}, Fitness={result.fitness:.2%}")
            except Exception as e:
                print(f"    视场 {fov['fov_id']}: 配准失败 - {e}")
                fov['registered_points'] = source
        
        registered_fovs.append(fov)
        all_target_points.append(fov['registered_points'])
    
    return registered_fovs


def run_registration_cpd(perturbed_fovs, original_fovs):
    """盲配准 - CPD（概率配准）"""
    print("\n  Method: CPD Probabilistic Registration")
    
    cpd = CPDRegistration(mode="rigid")
    registered_fovs = []
    
    ref_fov = perturbed_fovs[0]
    ref_fov['registered_points'] = ref_fov['global_points']
    registered_fovs.append(ref_fov)
    
    all_target_points = [ref_fov['global_points']]
    
    for i, fov in enumerate(perturbed_fovs[1:], 1):
        source = fov['global_points']
        target = np.vstack(all_target_points)
        
        # 数据归一化以提高数值稳定性
        source_mean = np.mean(source, axis=0)
        target_mean = np.mean(target, axis=0)
        source_std = np.std(source)
        
        source_norm = (source - source_mean) / source_std
        target_norm = (target - target_mean) / source_std
        
        # 下采样以加速
        if len(source_norm) > 1000:
            idx = np.random.choice(len(source_norm), 1000, replace=False)
            source_sample = source_norm[idx]
        else:
            source_sample = source_norm
            
        if len(target_norm) > 2000:
            idx = np.random.choice(len(target_norm), 2000, replace=False)
            target_sample = target_norm[idx]
        else:
            target_sample = target_norm
        
        try:
            result = cpd.register(source_sample, target_sample, w=0.1)
            
            # 应用变换到所有点（归一化空间）
            if result.affine_transform is not None:
                T = result.affine_transform
                source_norm_full = (source - source_mean) / source_std
                homogeneous = np.hstack([source_norm_full, np.ones((len(source), 1))])
                transformed_norm = (T @ homogeneous.T).T[:, :3]
                # 反归一化
                transformed = transformed_norm * source_std + target_mean
            else:
                # 使用位移场
                disp = np.mean(result.displacement_field, axis=0) * source_std
                transformed = source + disp
            
            fov['registered_points'] = transformed
            print(f"    FOV {fov['fov_id']}: sigma2={result.sigma2:.6f}, iter={result.iterations}")
        except Exception as e:
            print(f"    FOV {fov['fov_id']}: Failed - {str(e)[:50]}")
            fov['registered_points'] = source
        
        registered_fovs.append(fov)
        all_target_points.append(fov['registered_points'])
    
    return registered_fovs


def run_fusion_and_dedup(registered_fovs, original_fovs):
    """执行融合和去重"""
    uncertainty_model = AnisotropicUncertainty()
    fusion = ErrorAwareFusion()
    deduplicator = AdaptiveDeduplication()
    
    # 不确定度建模
    all_points = []
    all_covariances = []
    
    for i, fov in enumerate(registered_fovs):
        pts = fov['registered_points']
        unc = original_fovs[i]['uncertainty']
        
        estimates = uncertainty_model.estimate_uncertainty(pts, unc)
        covs = np.array([e.covariance for e in estimates])
        
        all_points.append(pts)
        all_covariances.append(covs)
    
    merged_points = np.vstack(all_points)
    merged_covs = np.vstack(all_covariances)
    
    # 找对应组
    tree = KDTree(merged_points)
    groups = []
    used = set()
    
    for i in range(len(merged_points)):
        if i in used:
            continue
        neighbors = tree.query_ball_point(merged_points[i], 0.05)
        groups.append(neighbors)
        used.update(neighbors)
    
    # 融合
    fused_points, fused_covs, _ = fusion.fuse_with_error_awareness(
        merged_points, merged_covs, groups
    )
    
    # 去重
    result = deduplicator.deduplicate(fused_points, fused_covs)
    
    return result.deduplicated_points, result.deduplicated_covariances


def evaluate_method(name, fused_points, ground_truth, original_fovs, fused_covs):
    """评估方法"""
    evaluator = ComprehensiveEvaluator()
    original_lists = [fov['points'] for fov in original_fovs]
    
    result = evaluator.evaluate_full_pipeline(
        fused_points, ground_truth, original_lists, fused_covariances=fused_covs
    )
    
    return {
        'name': name,
        'rmse': result.rmse,
        'mae': result.mae,
        'hausdorff': result.hausdorff,
        'precision': result.precision,
        'recall': result.recall,
        'f1_score': result.f1_score,
        'n_points': len(fused_points)
    }


def main():
    """主函数"""
    print("=" * 70)
    print("微管3D点云拼接 - 配准方法Benchmark")
    print("=" * 70)
    
    # 生成数据
    print("\n[1] 生成Benchmark数据...")
    benchmark = create_real_benchmark(max_points=15000)
    
    ground_truth = benchmark['ground_truth']['points']
    original_fovs = benchmark['original_fovs']
    perturbed_fovs = benchmark['perturbed_fovs']
    
    print(f"  Ground Truth: {len(ground_truth)} 点")
    print(f"  视场数量: {len(perturbed_fovs)}")
    
    # 测试不同配准方法
    results = []
    
    # 方法1: 已知扰动参数
    print("\n[2] 测试配准方法 1: 已知扰动参数")
    reg_fovs_1 = run_registration_with_known_params(
        [f.copy() for f in perturbed_fovs], original_fovs
    )
    fused_1, covs_1 = run_fusion_and_dedup(reg_fovs_1, original_fovs)
    results.append(evaluate_method("已知扰动参数", fused_1, ground_truth, perturbed_fovs, covs_1))
    
    # 方法2: 盲ICP
    print("\n[3] 测试配准方法 2: 盲ICP配准")
    reg_fovs_2 = run_registration_blind_icp(
        [f.copy() for f in perturbed_fovs], original_fovs
    )
    fused_2, covs_2 = run_fusion_and_dedup(reg_fovs_2, original_fovs)
    results.append(evaluate_method("盲ICP配准", fused_2, ground_truth, perturbed_fovs, covs_2))
    
    # 方法3: CPD配准
    print("\n[4] 测试配准方法 3: CPD概率配准")
    reg_fovs_3 = run_registration_cpd(
        [f.copy() for f in perturbed_fovs], original_fovs
    )
    fused_3, covs_3 = run_fusion_and_dedup(reg_fovs_3, original_fovs)
    results.append(evaluate_method("CPD概率配准", fused_3, ground_truth, perturbed_fovs, covs_3))
    
    # 打印结果对比
    print("\n" + "=" * 70)
    print("配准方法对比结果")
    print("=" * 70)
    print(f"{'方法':<20} {'RMSE(nm)':<12} {'MAE(nm)':<12} {'精确率':<10} {'召回率':<10} {'F1':<10}")
    print("-" * 70)
    
    for r in results:
        print(f"{r['name']:<20} {r['rmse']*1000:<12.2f} {r['mae']*1000:<12.2f} "
              f"{r['precision']:<10.2%} {r['recall']:<10.2%} {r['f1_score']:<10.2%}")
    
    print("=" * 70)
    
    # 保存结果
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with open(f"results/benchmark_{timestamp}.txt", 'w', encoding='utf-8') as f:
        f.write("配准方法Benchmark结果\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'方法':<20} {'RMSE(nm)':<12} {'MAE(nm)':<12} {'精确率':<10} {'召回率':<10} {'F1':<10}\n")
        for r in results:
            f.write(f"{r['name']:<20} {r['rmse']*1000:<12.2f} {r['mae']*1000:<12.2f} "
                   f"{r['precision']:<10.2%} {r['recall']:<10.2%} {r['f1_score']:<10.2%}\n")
    
    print(f"\n结果已保存到 results/benchmark_{timestamp}.txt")
    
    return results


if __name__ == "__main__":
    main()

