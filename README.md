# 微管3D点云拼接项目

## 项目概述

本项目实现了一个完整的微管3D点云拼接系统，用于将多个小视场(FOV)的点云数据拼接成完整的大视场3D点云。项目涵盖了从数据输入到最终可视化的完整算法链条。

### 主要功能

- **数据生成与扰动**: 生成模拟微管点云数据，包含Z轴扰动、尺度扰动、旋转扰动
- **刚性配准**: 基于ICP的刚性点云配准，支持加权ICP和RANSAC鲁棒配准
- **非刚性配准**: 基于CPD(Coherent Point Drift)的非刚性配准
- **不确定度建模**: 各向异性不确定度建模和配准误差传播
- **GMM误差感知融合**: 基于高斯混合模型的概率融合
- **自适应去重**: 考虑密度和不确定度的自适应阈值去重
- **精度评估**: 全面的评估指标(RMSE, Hausdorff, Chamfer, Precision/Recall等)
- **可视化**: 支持Matplotlib、Plotly和Open3D的3D可视化

## 项目结构

```
pinjie/
├── config/
│   └── config.yaml           # 配置文件
├── src/
│   ├── __init__.py
│   ├── data_generator.py     # 数据生成与扰动模块
│   ├── registration/
│   │   ├── __init__.py
│   │   ├── rigid_registration.py    # ICP刚性配准
│   │   └── non_rigid_registration.py # CPD非刚性配准
│   ├── fusion/
│   │   ├── __init__.py
│   │   ├── uncertainty_model.py     # 不确定度建模
│   │   └── gmm_fusion.py            # GMM融合
│   ├── deduplication/
│   │   ├── __init__.py
│   │   └── adaptive_dedup.py        # 自适应去重
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py               # 精度评估
│   └── visualization/
│       ├── __init__.py
│       └── visualizer.py            # 可视化
├── scripts/
│   └── run_pipeline.py       # 主运行脚本
├── tests/
│   └── test_pipeline.py      # 测试脚本
├── requirements.txt
└── README.md
```

## 安装

### 环境要求

- Python >= 3.8
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- scikit-learn >= 1.0.0

### 安装步骤

```bash
# 克隆项目
cd pinjie

# 创建虚拟环境（可选）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
.\venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

## 快速开始

### 使用真实ZOLA-3D数据集

```bash
# 运行ZOLA-3D数据处理流水线
python scripts/run_zola3d_pipeline.py

# 指定数据路径和参数
python scripts/run_zola3d_pipeline.py \
    --data "C:\Users\Administrator\datasets\ZOLA-3D microtubules\sample-1\data.csv" \
    --nrows 100000 \
    --grid 3,3 \
    --registration hybrid \
    --fusion error_aware

# 测试模式（只加载10万点）
python scripts/run_zola3d_pipeline.py --nrows 100000
```

### 运行模拟数据流水线

```bash
python scripts/run_pipeline.py
```

### 自定义参数运行

```bash
python scripts/run_pipeline.py \
    --config config/config.yaml \
    --registration hybrid \
    --fusion error_aware \
    --dedup adaptive \
    --output results
```

### 参数说明

| 参数 | 可选值 | 说明 |
|------|--------|------|
| `--config` | 配置文件路径 | YAML格式配置文件 |
| `--registration` | `icp`, `cpd`, `hybrid` | 配准方法 |
| `--fusion` | `gmm`, `error_aware`, `bayesian` | 融合方法 |
| `--dedup` | `adaptive`, `density`, `uncertainty` | 去重方法 |
| `--no-visualize` | - | 禁用可视化 |
| `--output` | 输出目录 | 结果保存目录 |

### 运行测试

```bash
python tests/test_pipeline.py
```

## 核心算法

### 1. Benchmark数据生成

生成包含配准扰动的半真实数据：

- **Z轴扰动**: 模拟Z方向漂移
- **尺度扰动**: 模拟显微镜放大率变化
- **旋转扰动**: 模拟样品旋转

```python
from src.data_generator import BenchmarkDataset

dataset = BenchmarkDataset("config/config.yaml")
data = dataset.generate(add_noise=True)
```

### 2. 配准算法

#### ICP配准（刚性）

```python
from src.registration.rigid_registration import ICPRegistration

icp = ICPRegistration()
result = icp.register(source, target, estimate_scale=True)
```

#### CPD配准（非刚性）

```python
from src.registration.non_rigid_registration import CPDRegistration

cpd = CPDRegistration(mode="nonrigid")
result = cpd.register(source, target)
```

### 3. 不确定度建模

考虑各向异性定位精度（XY方向 vs Z方向）：

```python
from src.fusion.uncertainty_model import AnisotropicUncertainty

model = AnisotropicUncertainty(sigma_xy=0.02, sigma_z=0.05)
estimates = model.estimate_uncertainty(points, sigma)
```

### 4. GMM误差感知融合

基于概率模型的融合策略：

```python
from src.fusion.gmm_fusion import ErrorAwareFusion

fusion = ErrorAwareFusion()
fused_pts, fused_covs, probs = fusion.probabilistic_correspondence_fusion(
    points1, points2, cov1, cov2
)
```

### 5. 自适应去重

根据局部密度和不确定度自适应调整阈值：

```python
from src.deduplication.adaptive_dedup import AdaptiveDeduplication

dedup = AdaptiveDeduplication()
result = dedup.deduplicate(points, covariances)
```

## 配置文件说明

`config/config.yaml` 包含所有可配置参数：

```yaml
# 数据生成配置
data_generation:
  microtubule:
    num_tubes: 50
    length_range: [5.0, 20.0]
  field_of_view:
    size: [10.0, 10.0, 5.0]
    grid: [3, 3]
    overlap: 0.2
  localization:
    sigma_xy: 0.02
    sigma_z: 0.05

# 扰动配置
perturbation:
  z_shift:
    enabled: true
    range: [-0.5, 0.5]
  scale:
    enabled: true
    range: [0.98, 1.02]
  rotation:
    enabled: true
    max_angle: 2.0

# 配准配置
registration:
  rigid:
    max_iterations: 50
    tolerance: 1e-6
  non_rigid:
    max_iterations: 100
    beta: 2.0
    lambda_: 3.0

# 融合配置
gmm_fusion:
  n_components_range: [2, 10]
  error_aware_weight: true

# 去重配置
deduplication:
  strategy: "adaptive"
  base_threshold: 0.05
  z_weight: 1.5
```

## 评估指标

项目提供以下评估指标：

| 指标 | 说明 |
|------|------|
| RMSE | 均方根误差 |
| MAE | 平均绝对误差 |
| Hausdorff | 豪斯多夫距离 |
| Chamfer | 倒角距离 |
| Precision | 精确率 |
| Recall | 召回率 |
| F1 Score | F1分数 |
| Coverage | 覆盖率 |

## 输出示例

```
============================================================
微管3D点云拼接评估报告
============================================================

### 距离度量 ###
  RMSE:         0.0423 μm
  MAE:          0.0312 μm
  Hausdorff:    0.1256 μm
  Chamfer:      0.003421

### 检测指标 ###
  精确率:       94.25%
  召回率:       91.38%
  F1分数:       92.79%
  覆盖率:       93.45%

### 点云统计 ###
  融合点数:     2847
  GT点数:       3000
  原始总点数:   4521
  压缩比:       63.00%

### 各方向误差 (标准差) ###
  X方向:        0.0198 μm
  Y方向:        0.0201 μm
  Z方向:        0.0489 μm

============================================================
```

## API文档

### 数据生成

- `MicrotubuleGenerator`: 微管点云生成器
- `PerturbationGenerator`: 扰动生成器
- `BenchmarkDataset`: 完整Benchmark数据集

### 配准

- `ICPRegistration`: 基础ICP配准
- `WeightedICPRegistration`: 加权ICP配准
- `RANSACRegistration`: RANSAC鲁棒配准
- `CPDRegistration`: CPD非刚性配准
- `HybridRegistration`: 混合配准策略

### 融合

- `AnisotropicUncertainty`: 各向异性不确定度模型
- `PropagatedUncertainty`: 误差传播模型
- `GMMFusion`: GMM融合
- `ErrorAwareFusion`: 误差感知融合
- `BayesianFusion`: 贝叶斯融合

### 去重

- `AdaptiveDeduplication`: 自适应阈值去重
- `DensityBasedDeduplication`: 密度去重(DBSCAN)
- `UncertaintyAwareDeduplication`: 不确定度感知去重
- `MultiScaleDeduplication`: 多尺度去重

### 评估

- `RegistrationMetrics`: 配准评估
- `FusionMetrics`: 融合评估
- `PrecisionRecallMetrics`: PR评估
- `ComprehensiveEvaluator`: 综合评估

### 可视化

- `PointCloudVisualizer`: 点云可视化
- `ResultVisualizer`: 结果可视化
- `InteractiveVisualizer`: 交互式可视化(Open3D)

## 算法原理

### 坐标融合与误差传播

1. **各向异性不确定度**: 考虑XY和Z方向不同的定位精度
   ```
   Σ = diag(σ_xy², σ_xy², σ_z²)
   ```

2. **信息矩阵融合**: 基于逆协方差的加权融合
   ```
   Σ_fused⁻¹ = Σ₁⁻¹ + Σ₂⁻¹
   μ_fused = Σ_fused(Σ₁⁻¹μ₁ + Σ₂⁻¹μ₂)
   ```

3. **配准误差传播**: 将变换不确定度传播到点云
   ```
   Σ' = RΣR^T + Σ_trans
   ```

### 自适应阈值策略

阈值根据局部密度和不确定度自动调整：
```
threshold_i = base_threshold - density_factor × density_norm_i + uncertainty_scale_i
```

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交Issue或Pull Request。

