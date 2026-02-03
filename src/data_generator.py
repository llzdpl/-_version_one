"""
数据生成模块

功能：
1. 生成模拟微管3D点云数据
2. 创建多视场分割数据
3. 添加配准扰动（Z轴、尺度、旋转）
4. 添加定位噪声
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.spatial.transform import Rotation
import yaml


@dataclass
class Microtubule:
    """微管数据结构"""
    points: np.ndarray          # N x 3 点云坐标
    tube_id: int                # 微管ID
    uncertainty: np.ndarray     # N x 3 定位不确定度


@dataclass  
class FieldOfView:
    """视场数据结构"""
    fov_id: int                           # 视场ID
    points: np.ndarray                    # 点云坐标
    uncertainty: np.ndarray               # 定位不确定度
    global_offset: np.ndarray             # 全局坐标偏移
    perturbation: Dict                    # 扰动参数
    tube_ids: np.ndarray                  # 每个点所属的微管ID


class MicrotubuleGenerator:
    """微管点云生成器"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化生成器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.mt_config = self.config['data_generation']['microtubule']
        self.fov_config = self.config['data_generation']['field_of_view']
        self.loc_config = self.config['data_generation']['localization']
        self.perturb_config = self.config['perturbation']
        
    def generate_single_microtubule(
        self, 
        start_point: np.ndarray,
        length: float,
        direction: np.ndarray,
        curvature: float = 0.0,
        point_density: float = 20.0  # points per μm
    ) -> np.ndarray:
        """
        生成单根微管的点云
        
        Args:
            start_point: 起始点坐标
            length: 微管长度
            direction: 初始方向向量
            curvature: 曲率
            point_density: 点密度
            
        Returns:
            点云数组 (N x 3)
        """
        n_points = int(length * point_density)
        points = [start_point.copy()]
        
        direction = direction / np.linalg.norm(direction)
        current_point = start_point.copy()
        step_size = length / n_points
        
        # 随机选择曲率方向
        random_perp = np.random.randn(3)
        random_perp -= random_perp.dot(direction) * direction
        random_perp /= np.linalg.norm(random_perp) + 1e-10
        
        for i in range(n_points - 1):
            # 应用曲率
            if curvature > 0:
                rotation_angle = curvature * step_size
                rotation_axis = random_perp
                rot = Rotation.from_rotvec(rotation_angle * rotation_axis)
                direction = rot.apply(direction)
                direction /= np.linalg.norm(direction)
            
            current_point = current_point + direction * step_size
            points.append(current_point.copy())
            
        return np.array(points)
    
    def generate_full_fov_microtubules(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        生成完整视场的微管点云（作为ground truth）
        
        Returns:
            points: 点云坐标
            tube_ids: 每个点的微管ID
            uncertainties: 真实不确定度
        """
        fov_size = np.array(self.fov_config['size'])
        grid = self.fov_config['grid']
        overlap = self.fov_config['overlap']
        
        # 计算总视场大小
        total_size = fov_size.copy()
        total_size[0] *= grid[0] * (1 - overlap) + overlap
        total_size[1] *= grid[1] * (1 - overlap) + overlap
        
        all_points = []
        all_tube_ids = []
        
        num_tubes = self.mt_config['num_tubes']
        length_range = self.mt_config['length_range']
        curvature_range = self.mt_config['curvature_range']
        
        for tube_id in range(num_tubes):
            # 随机生成起始点（在整个视场范围内）
            start_point = np.random.rand(3) * total_size
            
            # 随机方向
            direction = np.random.randn(3)
            direction /= np.linalg.norm(direction)
            
            # 随机长度和曲率
            length = np.random.uniform(*length_range)
            curvature = np.random.uniform(*curvature_range)
            
            # 生成微管点云
            tube_points = self.generate_single_microtubule(
                start_point, length, direction, curvature
            )
            
            all_points.append(tube_points)
            all_tube_ids.extend([tube_id] * len(tube_points))
            
        points = np.vstack(all_points)
        tube_ids = np.array(all_tube_ids)
        
        # 生成各向异性不确定度
        n_points = len(points)
        uncertainties = np.zeros((n_points, 3))
        uncertainties[:, :2] = self.loc_config['sigma_xy']
        uncertainties[:, 2] = self.loc_config['sigma_z']
        
        # 添加随机变化
        uncertainties *= np.random.uniform(0.8, 1.2, size=uncertainties.shape)
        
        return points, tube_ids, uncertainties
    
    def add_localization_noise(
        self, 
        points: np.ndarray, 
        uncertainties: np.ndarray
    ) -> np.ndarray:
        """
        添加定位噪声
        
        Args:
            points: 原始点云
            uncertainties: 不确定度
            
        Returns:
            带噪声的点云
        """
        noise = np.random.randn(*points.shape) * uncertainties
        return points + noise
    
    def split_into_fovs(
        self, 
        points: np.ndarray, 
        tube_ids: np.ndarray,
        uncertainties: np.ndarray
    ) -> List[FieldOfView]:
        """
        将完整点云分割成多个视场
        
        Args:
            points: 完整点云
            tube_ids: 微管ID
            uncertainties: 不确定度
            
        Returns:
            视场列表
        """
        fov_size = np.array(self.fov_config['size'])
        grid = self.fov_config['grid']
        overlap = self.fov_config['overlap']
        
        fovs = []
        fov_id = 0
        
        for row in range(grid[0]):
            for col in range(grid[1]):
                # 计算视场边界
                offset_x = col * fov_size[0] * (1 - overlap)
                offset_y = row * fov_size[1] * (1 - overlap)
                
                min_bound = np.array([offset_x, offset_y, 0])
                max_bound = min_bound + fov_size
                
                # 筛选在视场内的点
                mask = np.all(
                    (points >= min_bound) & (points < max_bound), 
                    axis=1
                )
                
                if np.sum(mask) > 0:
                    fov_points = points[mask].copy()
                    fov_tube_ids = tube_ids[mask].copy()
                    fov_uncertainties = uncertainties[mask].copy()
                    
                    # 转换到视场局部坐标
                    local_points = fov_points - min_bound
                    
                    fov = FieldOfView(
                        fov_id=fov_id,
                        points=local_points,
                        uncertainty=fov_uncertainties,
                        global_offset=min_bound,
                        perturbation={},
                        tube_ids=fov_tube_ids
                    )
                    fovs.append(fov)
                    
                fov_id += 1
                
        return fovs


class PerturbationGenerator:
    """扰动生成器 - 用于创建benchmark"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化扰动生成器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.perturb_config = self.config['perturbation']
        
    def apply_z_shift(
        self, 
        points: np.ndarray, 
        z_range: Optional[List[float]] = None
    ) -> Tuple[np.ndarray, float]:
        """
        应用Z轴扰动
        
        Args:
            points: 输入点云
            z_range: Z偏移范围
            
        Returns:
            扰动后点云, Z偏移值
        """
        if z_range is None:
            z_range = self.perturb_config['z_shift']['range']
            
        z_shift = np.random.uniform(*z_range)
        
        perturbed = points.copy()
        perturbed[:, 2] += z_shift
        
        return perturbed, z_shift
    
    def apply_scale(
        self, 
        points: np.ndarray, 
        scale_range: Optional[List[float]] = None,
        center: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, float]:
        """
        应用尺度扰动
        
        Args:
            points: 输入点云
            scale_range: 尺度因子范围
            center: 缩放中心，默认为点云中心
            
        Returns:
            扰动后点云, 尺度因子
        """
        if scale_range is None:
            scale_range = self.perturb_config['scale']['range']
            
        scale_factor = np.random.uniform(*scale_range)
        
        if center is None:
            center = np.mean(points, axis=0)
            
        perturbed = (points - center) * scale_factor + center
        
        return perturbed, scale_factor
    
    def apply_rotation(
        self, 
        points: np.ndarray, 
        max_angle: Optional[float] = None,
        center: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        应用旋转扰动
        
        Args:
            points: 输入点云
            max_angle: 最大旋转角度（度）
            center: 旋转中心，默认为点云中心
            
        Returns:
            扰动后点云, 旋转矩阵
        """
        if max_angle is None:
            max_angle = self.perturb_config['rotation']['max_angle']
            
        if center is None:
            center = np.mean(points, axis=0)
            
        # 生成随机旋转
        angles = np.random.uniform(-max_angle, max_angle, 3)
        angles_rad = np.deg2rad(angles)
        
        rotation = Rotation.from_euler('xyz', angles_rad)
        rotation_matrix = rotation.as_matrix()
        
        # 应用旋转
        centered = points - center
        rotated = centered @ rotation_matrix.T
        perturbed = rotated + center
        
        return perturbed, rotation_matrix
    
    def apply_all_perturbations(
        self, 
        points: np.ndarray,
        center: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        应用所有启用的扰动
        
        Args:
            points: 输入点云
            center: 变换中心
            
        Returns:
            扰动后点云, 扰动参数字典
        """
        perturbed = points.copy()
        params = {}
        
        if center is None:
            center = np.mean(points, axis=0)
        
        # Z轴扰动
        if self.perturb_config['z_shift']['enabled']:
            perturbed, z_shift = self.apply_z_shift(perturbed)
            params['z_shift'] = z_shift
            
        # 尺度扰动
        if self.perturb_config['scale']['enabled']:
            perturbed, scale = self.apply_scale(perturbed, center=center)
            params['scale'] = scale
            
        # 旋转扰动
        if self.perturb_config['rotation']['enabled']:
            perturbed, rot_matrix = self.apply_rotation(perturbed, center=center)
            params['rotation_matrix'] = rot_matrix
            params['center'] = center
            
        return perturbed, params


class BenchmarkDataset:
    """Benchmark数据集生成器"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化Benchmark数据集
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.mt_generator = MicrotubuleGenerator(config_path)
        self.perturb_generator = PerturbationGenerator(config_path)
        
        self.ground_truth_points = None
        self.ground_truth_tube_ids = None
        self.ground_truth_uncertainties = None
        self.fovs = None
        self.perturbed_fovs = None
        
    def generate(self, add_noise: bool = True) -> Dict:
        """
        生成完整的benchmark数据集
        
        Args:
            add_noise: 是否添加定位噪声
            
        Returns:
            数据集字典
        """
        print("生成微管点云...")
        # 生成ground truth
        self.ground_truth_points, self.ground_truth_tube_ids, self.ground_truth_uncertainties = \
            self.mt_generator.generate_full_fov_microtubules()
        
        print(f"  生成了 {len(self.ground_truth_points)} 个点")
        
        # 分割成视场
        print("分割视场...")
        self.fovs = self.mt_generator.split_into_fovs(
            self.ground_truth_points,
            self.ground_truth_tube_ids,
            self.ground_truth_uncertainties
        )
        print(f"  分割成 {len(self.fovs)} 个视场")
        
        # 应用扰动
        print("应用扰动...")
        self.perturbed_fovs = []
        for fov in self.fovs:
            # 复制视场
            perturbed_points, params = self.perturb_generator.apply_all_perturbations(
                fov.points
            )
            
            # 添加定位噪声
            if add_noise:
                perturbed_points = self.mt_generator.add_localization_noise(
                    perturbed_points, fov.uncertainty
                )
            
            perturbed_fov = FieldOfView(
                fov_id=fov.fov_id,
                points=perturbed_points,
                uncertainty=fov.uncertainty.copy(),
                global_offset=fov.global_offset.copy(),
                perturbation=params,
                tube_ids=fov.tube_ids.copy()
            )
            self.perturbed_fovs.append(perturbed_fov)
            
            print(f"  视场 {fov.fov_id}: {len(fov.points)} 点, "
                  f"扰动参数: z={params.get('z_shift', 0):.3f}, "
                  f"scale={params.get('scale', 1):.4f}")
        
        return {
            'ground_truth': {
                'points': self.ground_truth_points,
                'tube_ids': self.ground_truth_tube_ids,
                'uncertainties': self.ground_truth_uncertainties
            },
            'original_fovs': self.fovs,
            'perturbed_fovs': self.perturbed_fovs
        }
    
    def get_overlap_regions(self) -> List[Dict]:
        """
        获取重叠区域信息
        
        Returns:
            重叠区域列表
        """
        overlaps = []
        
        for i, fov1 in enumerate(self.fovs):
            for j, fov2 in enumerate(self.fovs[i+1:], i+1):
                # 计算全局坐标下的边界
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                fov_size = np.array(config['data_generation']['field_of_view']['size'])
                
                min1 = fov1.global_offset
                max1 = fov1.global_offset + fov_size
                min2 = fov2.global_offset
                max2 = fov2.global_offset + fov_size
                
                # 计算重叠区域
                overlap_min = np.maximum(min1, min2)
                overlap_max = np.minimum(max1, max2)
                
                if np.all(overlap_max > overlap_min):
                    overlaps.append({
                        'fov_pair': (i, j),
                        'overlap_min': overlap_min,
                        'overlap_max': overlap_max,
                        'volume': np.prod(overlap_max - overlap_min)
                    })
                    
        return overlaps


def create_benchmark_dataset(config_path: str = "config/config.yaml") -> BenchmarkDataset:
    """
    创建benchmark数据集的便捷函数
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        BenchmarkDataset实例
    """
    dataset = BenchmarkDataset(config_path)
    dataset.generate()
    return dataset


if __name__ == "__main__":
    # 测试数据生成
    dataset = create_benchmark_dataset()
    
    print("\n数据集统计:")
    print(f"Ground truth 点数: {len(dataset.ground_truth_points)}")
    print(f"视场数量: {len(dataset.fovs)}")
    
    overlaps = dataset.get_overlap_regions()
    print(f"重叠区域数量: {len(overlaps)}")

