"""连续时间 LQR，使用与极点配置相同的四状态平衡车模型。"""

import numpy as np
from scipy.linalg import solve_continuous_are

from algorithm.PolePlacement import linear_model


class LQRController:
    """初始化时由 Q、R 求出反馈增益，运行时用状态误差计算单轮平衡力矩。"""

    torque_limit = 0.05  # N·m，每个车轮的力矩上限

    def __init__(self, Q=None, R=None):
        self.A, self.B = linear_model()
        # 四个状态依次为位移、前进速度、俯仰角、俯仰角速度。
        self.Q = np.diag([49.0, 1.0, 2.0, 0.0025]) if Q is None else np.asarray(Q, dtype=float)
        # 纵向模型只有一个输入，即两轮共同的单轮平衡力矩。
        self.R = np.array([[100.0]]) if R is None else np.asarray(R, dtype=float)
        if self.Q.shape != (4, 4) or not np.isfinite(self.Q).all() or not np.allclose(self.Q, self.Q.T):
            raise ValueError("Q 必须是 4×4 的有限实对称矩阵")
        if np.linalg.eigvalsh(self.Q).min() < 0 or self.Q[0, 0] <= 0:
            raise ValueError("Q 必须半正定，且本模型的位移权重必须大于零")
        if self.R.shape != (1, 1) or not np.isfinite(self.R).all() or self.R[0, 0] <= 0:
            raise ValueError("R 必须是 1×1 的有限正数矩阵")

        # 解连续时间代数黎卡提方程，再解 R K = Bᵀ P，避免显式求逆。
        self.P = solve_continuous_are(self.A, self.B, self.Q, self.R)
        gain = np.linalg.solve(self.R, self.B.T @ self.P)
        self.closed_loop_poles = np.linalg.eigvals(self.A - self.B @ gain)
        if not np.all(self.closed_loop_poles.real < 0):
            raise ValueError("当前权重未能使四状态线性模型渐近稳定")
        self.K = gain[0]  # 取唯一一行，便于和一维误差向量做点积
        self.reset()

    def reset(self) -> None:
        """重置仿真时，让实际位移与目标位移从同一原点开始累计。"""
        self.position = 0.0
        self.target_position = 0.0

    def compute(self, target_speed: float, speed: float, pitch: float,
                pitch_rate: float, dt: float) -> float:
        """输入速度（m/s）、角度（rad）、角速度（rad/s）和仿真时间差（s）。"""
        if dt < 0:
            raise ValueError("时间差不能为负")
        self.position += speed * dt
        self.target_position += target_speed * dt

        # 目标状态为 [目标位移, 目标速度, 0, 0]。按空格后目标位移保持不变。
        error = np.array([self.position - self.target_position,
                          speed - target_speed, pitch, pitch_rate])
        torque = -float(self.K @ error)
        return max(-self.torque_limit, min(self.torque_limit, torque))
