"""
融合模块

包含不确定度建模和GMM误差感知融合
"""

from .uncertainty_model import (
    UncertaintyModel,
    AnisotropicUncertainty,
    PropagatedUncertainty
)
from .gmm_fusion import (
    GMMFusion,
    ErrorAwareFusion,
    BayesianFusion
)

__all__ = [
    'UncertaintyModel',
    'AnisotropicUncertainty', 
    'PropagatedUncertainty',
    'GMMFusion',
    'ErrorAwareFusion',
    'BayesianFusion'
]

