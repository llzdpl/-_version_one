"""
非刚性配准算法模块

实现基于CPD(Coherent Point Drift)的非刚性配准
以及基于薄板样条(TPS)的变形场估计
"""

import numpy as np
from typing import Tuple, Optional, Dict, Callable
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from dataclasses import dataclass
import yaml


@dataclass
class NonRigidResult:
    """非刚性配准结果"""
    transformed_points: np.ndarray    # 变形后的点云
    displacement_field: np.ndarray    # 位移场
    affine_transform: Optional[np.ndarray]  # 仿射变换部分
    sigma2: float                     # 最终方差
    iterations: int                   # 迭代次数
    converged: bool                   # 是否收敛
    log_likelihood: float             # 对数似然


class NonRigidRegistration:
    """非刚性配准基类"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化非刚性配准器
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.reg_config = self.config['registration']['non_rigid']
        
    def register(
        self, 
        source: np.ndarray, 
        target: np.ndarray
    ) -> NonRigidResult:
        """
        执行非刚性配准
        
        Args:
            source: 源点云
            target: 目标点云
            
        Returns:
            非刚性配准结果
        """
        raise NotImplementedError


class CPDRegistration(NonRigidRegistration):
    """
    Coherent Point Drift (CPD) 非刚性配准
    
    基于高斯混合模型(GMM)的概率配准方法
    支持刚性、仿射和非刚性变换
    """
    
    def __init__(
        self, 
        config_path: str = "config/config.yaml",
        mode: str = "nonrigid"  # rigid/affine/nonrigid
    ):
        """
        初始化CPD配准器
        
        Args:
            config_path: 配置文件路径
            mode: 配准模式
        """
        super().__init__(config_path)
        self.mode = mode
        
    def _initialize_sigma2(
        self, 
        source: np.ndarray, 
        target: np.ndarray
    ) -> float:
        """
        初始化GMM方差
        
        Args:
            source: 源点云
            target: 目标点云
            
        Returns:
            初始方差
        """
        M, D = source.shape
        N = target.shape[0]
        
        diff = source[:, np.newaxis, :] - target[np.newaxis, :, :]
        sigma2 = np.sum(diff**2) / (D * M * N)
        
        return sigma2
    
    def _compute_P(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        sigma2: float,
        w: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        计算后验概率矩阵
        
        Args:
            source: 源点云 (GMM中心)
            target: 目标点云 (数据点)
            sigma2: 当前方差
            w: 均匀分布权重(处理外点)
            
        Returns:
            P: 后验概率矩阵
            Pt1: 列和
            P1: 行和
            Np: 有效点数
        """
        M, D = source.shape
        N = target.shape[0]
        
        # 确保sigma2有效
        sigma2 = max(sigma2, 1e-6)
        
        # 计算距离矩阵
        dist2 = cdist(source, target, 'sqeuclidean')
        
        # 计算GMM概率 (带数值稳定性处理)
        # 使用log-sum-exp技巧
        log_P = -dist2 / (2 * sigma2)
        log_P_max = np.max(log_P, axis=0, keepdims=True)
        P = np.exp(log_P - log_P_max)
        
        # 归一化
        c = (2 * np.pi * sigma2) ** (D / 2)
        if w > 0 and w < 1:
            c *= w / (1 - w + 1e-10) * M / N
        else:
            c = 1e-10
        
        den = np.sum(P, axis=0, keepdims=True)
        den = np.clip(den, 1e-10, None)
        den += c * np.exp(-log_P_max)
        
        P = P / den
        
        # 确保数值有效
        P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
        
        Pt1 = np.sum(P, axis=0)
        P1 = np.sum(P, axis=1)
        Np = np.sum(P1)
        
        # 确保Np有效
        Np = max(Np, 1e-10)
        
        return P, Pt1, P1, Np
    
    def _compute_gaussian_kernel(
        self, 
        X: np.ndarray, 
        beta: float
    ) -> np.ndarray:
        """
        计算高斯核矩阵
        
        Args:
            X: 点云
            beta: 核宽度参数
            
        Returns:
            核矩阵
        """
        dist2 = cdist(X, X, 'sqeuclidean')
        G = np.exp(-dist2 / (2 * beta**2))
        return G
    
    def register_rigid(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        w: float = 0.0
    ) -> NonRigidResult:
        """
        CPD刚性配准
        
        Args:
            source: 源点云
            target: 目标点云
            w: 外点权重
            
        Returns:
            配准结果
        """
        max_iter = int(self.reg_config['max_iterations'])
        tol = float(self.reg_config['tolerance'])
        
        M, D = source.shape
        N = target.shape[0]
        
        # 初始化
        sigma2 = self._initialize_sigma2(source, target)
        R = np.eye(D)
        t = np.zeros(D)
        s = 1.0
        
        T = source.copy()
        prev_ll = -float('inf')
        
        for iteration in range(max_iter):
            # E步: 计算后验概率
            P, Pt1, P1, Np = self._compute_P(T, target, sigma2, w)
            
            # M步: 更新变换参数
            # 计算质心
            mu_x = np.sum(P @ target, axis=0) / Np
            mu_y = np.sum(np.diag(P1) @ source, axis=0) / Np
            
            # 中心化
            X_hat = target - mu_x
            Y_hat = source - mu_y
            
            # 计算协方差
            A = X_hat.T @ np.diag(Pt1) @ X_hat
            B = (P @ X_hat).T @ Y_hat
            
            # SVD求解旋转
            U, S, Vt = np.linalg.svd(B)
            R = U @ Vt
            
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = U @ Vt
            
            # 计算尺度
            trAR = np.trace(A @ R)
            trYPY = np.sum(Y_hat.T @ np.diag(P1) @ Y_hat)
            s = trAR / trYPY if trYPY > 0 else 1.0
            
            # 计算平移
            t = mu_x - s * R @ mu_y
            
            # 更新变换后的点云
            T = s * source @ R.T + t
            
            # 更新方差
            trXPX = np.sum(X_hat.T @ np.diag(Pt1) @ X_hat)
            sigma2 = (trXPX - s * trAR) / (Np * D)
            sigma2 = max(sigma2, 1e-10)
            
            # 计算对数似然
            ll = -Np * D / 2 * np.log(sigma2)
            
            # 检查收敛
            if abs(ll - prev_ll) < tol:
                break
            prev_ll = ll
        
        # 构建仿射变换矩阵
        affine = np.eye(4)
        affine[:3, :3] = s * R
        affine[:3, 3] = t
        
        displacement = T - source
        
        return NonRigidResult(
            transformed_points=T,
            displacement_field=displacement,
            affine_transform=affine,
            sigma2=sigma2,
            iterations=iteration + 1,
            converged=iteration < max_iter - 1,
            log_likelihood=ll
        )
    
    def register_nonrigid(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        w: float = 0.0
    ) -> NonRigidResult:
        """
        CPD非刚性配准
        
        Args:
            source: 源点云
            target: 目标点云
            w: 外点权重
            
        Returns:
            配准结果
        """
        max_iter = int(self.reg_config['max_iterations'])
        tol = float(self.reg_config['tolerance'])
        beta = float(self.reg_config['beta'])
        lambda_ = float(self.reg_config['lambda_'])
        
        M, D = source.shape
        N = target.shape[0]
        
        # 初始化
        sigma2 = self._initialize_sigma2(source, target)
        W = np.zeros((M, D))
        
        # 计算高斯核
        G = self._compute_gaussian_kernel(source, beta)
        
        T = source.copy()
        prev_ll = -float('inf')
        
        for iteration in range(max_iter):
            # E步: 计算后验概率
            P, Pt1, P1, Np = self._compute_P(T, target, sigma2, w)
            
            # M步: 求解位移场
            # (G + lambda * sigma2 * diag(P1)^-1) * W = diag(P1)^-1 * P * X - Y
            
            dP1 = np.diag(P1)
            dP1_inv = np.diag(1.0 / (P1 + 1e-10))
            
            A = G + lambda_ * sigma2 * dP1_inv
            B = dP1_inv @ P @ target - source
            
            W = np.linalg.solve(A, B)
            
            # 更新变换后的点云
            T = source + G @ W
            
            # 更新方差
            Pt1_Y = np.diag(Pt1) @ target
            trXPX = np.trace(target.T @ Pt1_Y)
            
            PXT = P @ target
            trPXTT = np.trace(PXT.T @ T)
            
            trTT = np.trace(T.T @ np.diag(P1) @ T)
            
            sigma2 = (trXPX - 2 * trPXTT + trTT) / (Np * D)
            sigma2 = max(sigma2, 1e-10)
            
            # 计算对数似然
            ll = -Np * D / 2 * np.log(sigma2)
            ll -= lambda_ / 2 * np.trace(W.T @ G @ W)
            
            # 检查收敛
            if abs(ll - prev_ll) < tol:
                break
            prev_ll = ll
        
        displacement = T - source
        
        return NonRigidResult(
            transformed_points=T,
            displacement_field=displacement,
            affine_transform=None,
            sigma2=sigma2,
            iterations=iteration + 1,
            converged=iteration < max_iter - 1,
            log_likelihood=ll
        )
    
    def register(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        w: float = 0.0
    ) -> NonRigidResult:
        """
        执行配准
        
        Args:
            source: 源点云
            target: 目标点云
            w: 外点权重
            
        Returns:
            配准结果
        """
        if self.mode == "rigid":
            return self.register_rigid(source, target, w)
        else:
            return self.register_nonrigid(source, target, w)


class TPSDeformation:
    """
    薄板样条(Thin Plate Spline)变形
    
    用于估计平滑的非刚性变形场
    """
    
    def __init__(self, lambda_: float = 0.0):
        """
        初始化TPS变形
        
        Args:
            lambda_: 正则化参数（光滑度）
        """
        self.lambda_ = lambda_
        self.control_points = None
        self.weights = None
        self.affine = None
        
    def _compute_U(self, r: np.ndarray) -> np.ndarray:
        """
        计算TPS基函数
        
        Args:
            r: 距离
            
        Returns:
            基函数值
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            U = r**2 * np.log(r + 1e-10)
            U = np.nan_to_num(U)
        return U
    
    def _compute_K(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        计算核矩阵
        
        Args:
            X: 第一组点
            Y: 第二组点
            
        Returns:
            核矩阵
        """
        dist = cdist(X, Y, 'euclidean')
        return self._compute_U(dist)
    
    def fit(
        self, 
        source_landmarks: np.ndarray, 
        target_landmarks: np.ndarray
    ):
        """
        根据对应点拟合TPS变形
        
        Args:
            source_landmarks: 源控制点
            target_landmarks: 目标控制点
        """
        n = len(source_landmarks)
        D = source_landmarks.shape[1]
        
        # 计算核矩阵
        K = self._compute_K(source_landmarks, source_landmarks)
        
        # 构建线性系统
        # [K + λI  P] [W]   [V]
        # [P^T     0] [A] = [0]
        
        P = np.hstack([np.ones((n, 1)), source_landmarks])
        
        L = np.zeros((n + D + 1, n + D + 1))
        L[:n, :n] = K + self.lambda_ * np.eye(n)
        L[:n, n:] = P
        L[n:, :n] = P.T
        
        Y = np.zeros((n + D + 1, D))
        Y[:n, :] = target_landmarks
        
        # 求解
        params = np.linalg.solve(L, Y)
        
        self.control_points = source_landmarks
        self.weights = params[:n]
        self.affine = params[n:]
        
    def transform(self, points: np.ndarray) -> np.ndarray:
        """
        应用TPS变形
        
        Args:
            points: 输入点云
            
        Returns:
            变形后的点云
        """
        if self.control_points is None:
            raise ValueError("TPS尚未拟合")
            
        # 计算核矩阵
        K = self._compute_K(points, self.control_points)
        
        # 仿射部分
        P = np.hstack([np.ones((len(points), 1)), points])
        affine_part = P @ self.affine
        
        # 非刚性部分
        nonrigid_part = K @ self.weights
        
        return affine_part + nonrigid_part


class HybridRegistration(NonRigidRegistration):
    """
    混合配准策略
    
    先进行刚性配准获得初始对齐，再进行非刚性配准精细调整
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化混合配准器
        """
        super().__init__(config_path)
        self.cpd_rigid = CPDRegistration(config_path, mode="rigid")
        self.cpd_nonrigid = CPDRegistration(config_path, mode="nonrigid")
        
    def register(
        self, 
        source: np.ndarray, 
        target: np.ndarray,
        w: float = 0.0,
        use_nonrigid: bool = True
    ) -> NonRigidResult:
        """
        执行混合配准
        
        Args:
            source: 源点云
            target: 目标点云
            w: 外点权重
            use_nonrigid: 是否使用非刚性配准
            
        Returns:
            配准结果
        """
        # 第一阶段：刚性配准
        rigid_result = self.cpd_rigid.register(source, target, w)
        aligned_source = rigid_result.transformed_points
        
        if not use_nonrigid:
            return rigid_result
            
        # 第二阶段：非刚性配准
        nonrigid_result = self.cpd_nonrigid.register(aligned_source, target, w)
        
        # 合并位移场
        total_displacement = (aligned_source - source) + nonrigid_result.displacement_field
        
        return NonRigidResult(
            transformed_points=nonrigid_result.transformed_points,
            displacement_field=total_displacement,
            affine_transform=rigid_result.affine_transform,
            sigma2=nonrigid_result.sigma2,
            iterations=rigid_result.iterations + nonrigid_result.iterations,
            converged=nonrigid_result.converged,
            log_likelihood=nonrigid_result.log_likelihood
        )


if __name__ == "__main__":
    # 测试非刚性配准
    np.random.seed(42)
    
    # 生成测试数据
    source = np.random.rand(50, 3) * 5
    
    # 添加非刚性变形
    target = source.copy()
    target[:, 0] += 0.2 * np.sin(target[:, 1])
    target[:, 1] += 0.1 * np.cos(target[:, 0])
    target += np.random.randn(*target.shape) * 0.02
    
    # CPD非刚性配准
    cpd = CPDRegistration(mode="nonrigid")
    result = cpd.register(source, target)
    
    print(f"CPD非刚性配准结果:")
    print(f"  最终方差: {result.sigma2:.6f}")
    print(f"  迭代次数: {result.iterations}")
    print(f"  收敛: {result.converged}")
    print(f"  对数似然: {result.log_likelihood:.2f}")
    
    # 计算配准误差
    error = np.mean(np.sqrt(np.sum((result.transformed_points - target)**2, axis=1)))
    print(f"  平均误差: {error:.4f}")

