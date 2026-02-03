"""
去重模块

包含自适应阈值和3D去重策略
"""

from .adaptive_dedup import (
    AdaptiveDeduplication,
    DensityBasedDeduplication,
    UncertaintyAwareDeduplication,
    MultiScaleDeduplication
)

__all__ = [
    'AdaptiveDeduplication',
    'DensityBasedDeduplication',
    'UncertaintyAwareDeduplication',
    'MultiScaleDeduplication'
]

