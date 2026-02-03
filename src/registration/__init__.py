"""
配准算法模块

包含刚性配准(ICP)和非刚性配准(CPD)算法
"""

from .rigid_registration import RigidRegistration, ICPRegistration
from .non_rigid_registration import NonRigidRegistration, CPDRegistration

__all__ = [
    'RigidRegistration',
    'ICPRegistration', 
    'NonRigidRegistration',
    'CPDRegistration'
]

