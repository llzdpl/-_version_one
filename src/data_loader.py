"""
真实数据集加载模块

支持加载ZOLA-3D等SMLM数据集
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class SMLMDataset:
    """SMLM数据集"""
    points: np.ndarray              # N x 3 点云坐标 (单位: μm)
    uncertainty: np.ndarray         # N x 3 定位不确定度 (单位: μm)
    intensity: np.ndarray           # 荧光强度
    chi2: np.ndarray               # 拟合质量
    frame: np.ndarray              # 帧号
    metadata: Dict                  # 元数据


class ZOLA3DLoader:
    """
    ZOLA-3D数据集加载器
    
    支持加载CSV格式的SMLM定位数据
    """
    
    def __init__(self, data_path: str):
        """
        初始化加载器
        
        Args:
            data_path: 数据集根目录路径
        """
        self.data_path = Path(data_path)
        self.csv_path = self.data_path / "sample-1" / "data.csv"
        
        if not self.csv_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {self.csv_path}")
            
    def load(
        self, 
        max_points: Optional[int] = None,
        chi2_threshold: float = 2.0,
        min_intensity: float = 1000,
        convert_to_um: bool = True
    ) -> SMLMDataset:
        """
        加载数据集
        
        Args:
            max_points: 最大加载点数（None表示全部加载）
            chi2_threshold: chi2阈值（过滤质量差的点）
            min_intensity: 最小强度阈值
            convert_to_um: 是否将坐标从nm转换为μm
            
        Returns:
            SMLMDataset对象
        """
        print(f"加载数据: {self.csv_path}")
        
        # 分块读取大文件
        chunks = []
        total_rows = 0
        
        for chunk in pd.read_csv(self.csv_path, chunksize=100000):
            # 应用过滤条件
            mask = (chunk['chi2'] < chi2_threshold) & (chunk['intensity'] > min_intensity)
            filtered = chunk[mask]
            chunks.append(filtered)
            total_rows += len(filtered)
            
            print(f"  已加载 {total_rows} 点...", end='\r')
            
            if max_points and total_rows >= max_points:
                break
                
        df = pd.concat(chunks, ignore_index=True)
        
        if max_points:
            df = df.head(max_points)
            
        print(f"\n  最终加载 {len(df)} 点")
        
        # 提取坐标
        points = df[['x [nm]', 'y [nm]', 'z [nm]']].values
        
        # 提取不确定度 (CRLB)
        uncertainty = df[['crlbX', 'crlbY', 'crlbZ']].values
        
        # 转换单位: nm -> μm
        if convert_to_um:
            points = points / 1000.0
            uncertainty = uncertainty / 1000.0
            
        # 提取其他信息
        intensity = df['intensity'].values
        chi2 = df['chi2'].values
        frame = df['frame'].values
        
        # 元数据
        metadata = {
            'source': str(self.csv_path),
            'n_points': len(df),
            'unit': 'μm' if convert_to_um else 'nm',
            'x_range': [points[:, 0].min(), points[:, 0].max()],
            'y_range': [points[:, 1].min(), points[:, 1].max()],
            'z_range': [points[:, 2].min(), points[:, 2].max()],
            'avg_uncertainty_xy': np.mean(uncertainty[:, :2]),
            'avg_uncertainty_z': np.mean(uncertainty[:, 2])
        }
        
        return SMLMDataset(
            points=points,
            uncertainty=uncertainty,
            intensity=intensity,
            chi2=chi2,
            frame=frame,
            metadata=metadata
        )
    
    def load_by_region(
        self, 
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Optional[Tuple[float, float]] = None,
        convert_to_um: bool = True
    ) -> SMLMDataset:
        """
        按区域加载数据
        
        Args:
            x_range, y_range, z_range: 坐标范围 (μm)
            convert_to_um: 是否转换为微米
            
        Returns:
            SMLMDataset对象
        """
        # 转换范围到nm进行过滤
        x_min, x_max = x_range[0] * 1000, x_range[1] * 1000
        y_min, y_max = y_range[0] * 1000, y_range[1] * 1000
        
        chunks = []
        
        for chunk in pd.read_csv(self.csv_path, chunksize=100000):
            mask = (
                (chunk['x [nm]'] >= x_min) & (chunk['x [nm]'] <= x_max) &
                (chunk['y [nm]'] >= y_min) & (chunk['y [nm]'] <= y_max)
            )
            
            if z_range is not None:
                z_min, z_max = z_range[0] * 1000, z_range[1] * 1000
                mask &= (chunk['z [nm]'] >= z_min) & (chunk['z [nm]'] <= z_max)
                
            chunks.append(chunk[mask])
            
        df = pd.concat(chunks, ignore_index=True)
        
        points = df[['x [nm]', 'y [nm]', 'z [nm]']].values
        uncertainty = df[['crlbX', 'crlbY', 'crlbZ']].values
        
        if convert_to_um:
            points = points / 1000.0
            uncertainty = uncertainty / 1000.0
            
        return SMLMDataset(
            points=points,
            uncertainty=uncertainty,
            intensity=df['intensity'].values,
            chi2=df['chi2'].values,
            frame=df['frame'].values,
            metadata={'region': {'x': x_range, 'y': y_range, 'z': z_range}}
        )


class FOVSplitter:
    """
    视场分割器
    
    将大视场数据分割成多个小视场，模拟多视场采集
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化分割器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.fov_config = self.config['data_generation']['field_of_view']
        
    def split_into_fovs(
        self, 
        dataset: SMLMDataset,
        fov_size: Optional[Tuple[float, float, float]] = None,
        grid: Optional[Tuple[int, int]] = None,
        overlap: Optional[float] = None
    ) -> List[Dict]:
        """
        将数据集分割成多个视场
        
        Args:
            dataset: SMLM数据集
            fov_size: 单个视场大小 (μm)
            grid: 网格大小 (rows, cols)
            overlap: 重叠比例
            
        Returns:
            视场列表
        """
        if fov_size is None:
            fov_size = self.fov_config['size']
        if grid is None:
            grid = self.fov_config['grid']
        if overlap is None:
            overlap = self.fov_config['overlap']
            
        fov_size = np.array(fov_size)
        points = dataset.points
        uncertainty = dataset.uncertainty
        
        # 计算数据范围
        data_min = points.min(axis=0)
        data_max = points.max(axis=0)
        data_range = data_max - data_min
        
        print(f"数据范围: X=[{data_min[0]:.1f}, {data_max[0]:.1f}], "
              f"Y=[{data_min[1]:.1f}, {data_max[1]:.1f}], "
              f"Z=[{data_min[2]:.1f}, {data_max[2]:.1f}] μm")
        
        # 自动调整视场大小以覆盖数据
        if fov_size[0] * grid[1] * (1 - overlap) < data_range[0]:
            fov_size[0] = data_range[0] / (grid[1] * (1 - overlap) + overlap)
        if fov_size[1] * grid[0] * (1 - overlap) < data_range[1]:
            fov_size[1] = data_range[1] / (grid[0] * (1 - overlap) + overlap)
            
        print(f"调整后视场大小: {fov_size} μm")
        
        fovs = []
        fov_id = 0
        
        for row in range(grid[0]):
            for col in range(grid[1]):
                # 计算视场边界
                offset_x = data_min[0] + col * fov_size[0] * (1 - overlap)
                offset_y = data_min[1] + row * fov_size[1] * (1 - overlap)
                
                min_bound = np.array([offset_x, offset_y, data_min[2]])
                max_bound = np.array([offset_x + fov_size[0], 
                                     offset_y + fov_size[1], 
                                     data_max[2]])
                
                # 筛选在视场内的点
                mask = np.all(
                    (points >= min_bound) & (points < max_bound), 
                    axis=1
                )
                
                if np.sum(mask) > 0:
                    fov_points = points[mask].copy()
                    fov_uncertainty = uncertainty[mask].copy()
                    
                    # 转换到视场局部坐标
                    local_points = fov_points - min_bound
                    
                    fov = {
                        'fov_id': fov_id,
                        'points': local_points,
                        'global_points': fov_points,
                        'uncertainty': fov_uncertainty,
                        'global_offset': min_bound,
                        'fov_size': fov_size.copy(),
                        'n_points': np.sum(mask)
                    }
                    fovs.append(fov)
                    
                    print(f"  视场 {fov_id}: {fov['n_points']} 点, "
                          f"范围: [{offset_x:.1f}, {offset_y:.1f}]")
                    
                fov_id += 1
                
        return fovs


class RealDataBenchmark:
    """
    真实数据Benchmark生成器
    
    基于真实SMLM数据创建配准测试基准
    """
    
    def __init__(
        self, 
        data_path: str,
        config_path: str = "config/config.yaml"
    ):
        """
        初始化Benchmark生成器
        
        Args:
            data_path: ZOLA-3D数据集路径
            config_path: 配置文件路径
        """
        self.loader = ZOLA3DLoader(data_path)
        self.splitter = FOVSplitter(config_path)
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.perturb_config = self.config['perturbation']
        
    def generate_benchmark(
        self, 
        max_points: int = 100000,
        apply_perturbations: bool = True
    ) -> Dict:
        """
        生成Benchmark数据集
        
        Args:
            max_points: 最大点数
            apply_perturbations: 是否应用扰动
            
        Returns:
            Benchmark数据字典
        """
        print("=" * 50)
        print("生成真实数据Benchmark")
        print("=" * 50)
        
        # 加载数据
        print("\n[1] 加载ZOLA-3D数据...")
        dataset = self.loader.load(max_points=max_points)
        
        print(f"  数据范围: X={dataset.metadata['x_range']}")
        print(f"            Y={dataset.metadata['y_range']}")
        print(f"            Z={dataset.metadata['z_range']}")
        print(f"  平均不确定度: XY={dataset.metadata['avg_uncertainty_xy']:.4f} μm, "
              f"Z={dataset.metadata['avg_uncertainty_z']:.4f} μm")
        
        # 分割视场
        print("\n[2] 分割视场...")
        fovs = self.splitter.split_into_fovs(dataset)
        
        # 应用扰动
        if apply_perturbations:
            print("\n[3] 应用扰动...")
            perturbed_fovs = self._apply_perturbations(fovs)
        else:
            perturbed_fovs = fovs
            
        # 保存ground truth
        ground_truth = {
            'points': dataset.points,
            'uncertainty': dataset.uncertainty,
            'metadata': dataset.metadata
        }
        
        return {
            'ground_truth': ground_truth,
            'original_fovs': fovs,
            'perturbed_fovs': perturbed_fovs,
            'dataset': dataset
        }
    
    def _apply_perturbations(self, fovs: List[Dict]) -> List[Dict]:
        """
        应用配准扰动
        
        Args:
            fovs: 原始视场列表
            
        Returns:
            扰动后的视场列表
        """
        from scipy.spatial.transform import Rotation
        
        perturbed_fovs = []
        
        for fov in fovs:
            points = fov['points'].copy()
            params = {}
            center = np.mean(points, axis=0)
            
            # Z轴扰动
            if self.perturb_config['z_shift']['enabled']:
                z_range = self.perturb_config['z_shift']['range']
                z_shift = np.random.uniform(*z_range)
                points[:, 2] += z_shift
                params['z_shift'] = z_shift
                
            # 尺度扰动
            if self.perturb_config['scale']['enabled']:
                scale_range = self.perturb_config['scale']['range']
                scale = np.random.uniform(*scale_range)
                points = (points - center) * scale + center
                params['scale'] = scale
                
            # 旋转扰动
            if self.perturb_config['rotation']['enabled']:
                max_angle = self.perturb_config['rotation']['max_angle']
                angles = np.random.uniform(-max_angle, max_angle, 3)
                rot = Rotation.from_euler('xyz', np.deg2rad(angles))
                points = (points - center) @ rot.as_matrix().T + center
                params['rotation_angles'] = angles
                
            perturbed_fov = fov.copy()
            perturbed_fov['points'] = points
            # 同步更新global_points
            perturbed_fov['global_points'] = points + fov['global_offset']
            perturbed_fov['perturbation'] = params
            perturbed_fovs.append(perturbed_fov)
            
            print(f"  视场 {fov['fov_id']}: z_shift={params.get('z_shift', 0):.3f}, "
                  f"scale={params.get('scale', 1):.4f}")
            
        return perturbed_fovs


def load_zola3d_dataset(
    data_path: str = r"C:\Users\Administrator\datasets\ZOLA-3D microtubules",
    max_points: int = 50000
) -> SMLMDataset:
    """
    便捷函数：加载ZOLA-3D数据集
    
    Args:
        data_path: 数据集路径
        max_points: 最大点数
        
    Returns:
        SMLMDataset对象
    """
    loader = ZOLA3DLoader(data_path)
    return loader.load(max_points=max_points)


def create_real_benchmark(
    data_path: str = r"C:\Users\Administrator\datasets\ZOLA-3D microtubules",
    config_path: str = "config/config.yaml",
    max_points: int = 50000
) -> Dict:
    """
    便捷函数：创建真实数据Benchmark
    
    Args:
        data_path: 数据集路径
        config_path: 配置文件路径
        max_points: 最大点数
        
    Returns:
        Benchmark数据字典
    """
    benchmark = RealDataBenchmark(data_path, config_path)
    return benchmark.generate_benchmark(max_points=max_points)


if __name__ == "__main__":
    # 测试数据加载
    data_path = r"C:\Users\Administrator\datasets\ZOLA-3D microtubules"
    
    # 测试加载
    print("测试ZOLA-3D数据加载...")
    dataset = load_zola3d_dataset(data_path, max_points=10000)
    
    print(f"\n数据集信息:")
    print(f"  点数: {len(dataset.points)}")
    print(f"  坐标范围: X={dataset.metadata['x_range']}")
    print(f"  平均XY不确定度: {dataset.metadata['avg_uncertainty_xy']:.4f} μm")
    print(f"  平均Z不确定度: {dataset.metadata['avg_uncertainty_z']:.4f} μm")
    
    # 测试Benchmark生成
    print("\n" + "=" * 50)
    benchmark = create_real_benchmark(data_path, max_points=20000)
    
    print(f"\nBenchmark生成完成:")
    print(f"  Ground Truth点数: {len(benchmark['ground_truth']['points'])}")
    print(f"  视场数量: {len(benchmark['perturbed_fovs'])}")
