"""用连续时间极点配置设计两轮平衡车的纵向状态反馈。"""

import numpy as np
from scipy.signal import place_poles

from algorithm.model import linear_model


class PolePlacementController:
    """纵向控制器。每次初始化只计算一次反馈增益。"""

    torque_limit = 0.05  # N·m，单轮上限

    def __init__(self, poles=(-3, -5, -28, -55)):
        self.A, self.B = linear_model()
        A, B = self.A, self.B
        controllability = np.hstack([B, A @ B, A @ A @ B, A @ A @ A @ B])
        if np.linalg.matrix_rank(controllability) != 4:
            raise ValueError("四状态模型不可控，无法任意配置全部极点")
        if len(poles) != 4 or not np.all(np.real(poles) < 0):
            raise ValueError("请给出四个实部为负的连续时间极点")
        self.K = place_poles(A, B, poles).gain_matrix[0]
        self.closed_loop_poles = np.linalg.eigvals(A - B @ self.K[None, :])
        self.reset()

    def reset(self) -> None:
        self.position = 0.0         # 沿车头方向累计的有符号位移，m
        self.target_position = 0.0  # 沿目标速度积分的参考位移，m

    def compute(self, target_speed: float, speed: float, pitch: float,
                pitch_rate: float, dt: float) -> float:
        """输入速度（m/s）、角度（rad）、角速度（rad/s）和仿真时间差（s）。"""
        if dt < 0:
            raise ValueError("时间差不能为负")
        self.position += speed * dt
        self.target_position += target_speed * dt

        # 目标俯仰角和俯仰角速度均为零。停车时目标位置不再前移。
        error = np.array([self.position - self.target_position,
                          speed - target_speed, pitch, pitch_rate])
        torque = -float(self.K @ error)
        return max(-self.torque_limit, min(self.torque_limit, torque))
