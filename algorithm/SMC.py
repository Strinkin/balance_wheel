"""滑模控制（SMC），使用与极点配置相同的四状态平衡车模型。"""

import numpy as np

from algorithm.model import linear_model


def sliding_surface(A: np.ndarray, B: np.ndarray, poles) -> np.ndarray:
    """用三个负实极点设计滑模面，返回满足 C @ B = 1 的四个系数。"""
    poles = np.asarray(poles)
    if (poles.shape != (3,) or np.iscomplexobj(poles)
            or not np.isfinite(poles).all() or not np.all(poles < 0)):
        raise ValueError("请给出三个有限的负实极点")

    # 可控性矩阵的秩为 4，才能用这一个输入配置全部四个状态方向。
    M = np.hstack([B, A @ B, A @ A @ B, A @ A @ A @ B])
    if np.linalg.matrix_rank(M) != 4:
        raise ValueError("四状态模型不可控，无法按指定极点设计滑模面")

    # Ackermann 方法。先求 M 逆矩阵的最后一行，再乘三个极点对应的矩阵因子。
    C = np.linalg.solve(M.T, [0.0, 0.0, 0.0, 1.0])
    for pole in poles:
        C = C @ (A - pole * np.eye(4))
    return C


class SMCController:
    """由四个状态误差计算每个车轮的纵向平衡力矩。"""

    torque_limit = 0.05  # N·m，每轮上限

    def __init__(self, poles=(-3, -5, -28), eta: float = 0.022, phi: float = 0.0004):
        self.A, self.B = linear_model()
        self.C = sliding_surface(self.A, self.B, poles)
        if not np.isfinite(eta) or eta <= 0 or not np.isfinite(phi) or phi <= 0:
            raise ValueError("切换力矩幅值 eta 和边界层半宽 phi 必须是有限正数")
        self.eta = eta  # N·m
        self.phi = phi  # N·m·s
        self.reset()

    def reset(self) -> None:
        """重置仿真时，清空累计位移和滑模变量。"""
        self.position = 0.0         # 实际位移，m
        self.target_position = 0.0  # 目标位移，m
        self.s = 0.0               # 滑模变量，N·m·s

    def compute(self, target_speed: float, speed: float, pitch: float,
                pitch_rate: float, dt: float) -> float:
        """输入速度（m/s）、俯仰角（rad）、俯仰角速度（rad/s）和时间差（s）。"""
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("时间差必须是有限非负数")
        self.position += speed * dt
        self.target_position += target_speed * dt
        state = np.array([self.position, speed, pitch, pitch_rate])
        reference = np.array([self.target_position, target_speed, 0.0, 0.0])
        self.s = float(self.C @ (state - reference))

        # 两次按键之间目标速度恒定，只有目标位移在变化。
        # 因为 C @ B = 1，等效力矩直接抵消无输入时 s 的变化率。
        reference_rate = np.array([target_speed, 0.0, 0.0, 0.0])
        u_eq = -float(self.C @ (self.A @ state - reference_rate))
        # 边界层外用固定幅值推向滑模面，层内随 s 减小出力，缓解抖振。
        u_sw = -self.eta * max(-1.0, min(1.0, self.s / self.phi))
        torque = u_eq + u_sw
        return max(-self.torque_limit, min(self.torque_limit, torque))
