"""连续时间 LQI，在平衡车四状态模型中增加位移误差的积分。"""

import numpy as np
from scipy.linalg import solve_continuous_are

from algorithm.PolePlacement import linear_model


def augmented_model() -> tuple[np.ndarray, np.ndarray]:
    """返回用于设计反馈增益的五状态模型，参考输入在运行时单独处理。"""
    A, B = linear_model()
    A_aug = np.zeros((5, 5))
    B_aug = np.zeros((5, 1))
    A_aug[:4, :4] = A
    B_aug[:4] = B
    # 第五个状态 z 的导数等于第一个状态（位移误差）。
    # z 不直接改变车辆动力学，电机力矩也不直接改变 z 的导数。
    A_aug[4, 0] = 1.0
    return A_aug, B_aug


class LQIController:
    """输入车身状态和目标速度，返回每个轮子的纵向平衡力矩。"""

    torque_limit = 0.05  # N·m，每轮力矩上限

    def __init__(self, Q=None, R=None, integral_limit: float = 0.02):
        self.A, self.B = augmented_model()
        # 检查 B、AB、...、A⁴B 能否覆盖五个独立方向。
        columns = [self.B]
        for _ in range(4):
            columns.append(self.A @ columns[-1])
        if np.linalg.matrix_rank(np.hstack(columns)) != 5:
            raise ValueError("增广模型不完全可控，请检查积分对象")

        # 状态顺序为位移、速度、俯仰角、俯仰角速度、位移误差积分。
        if Q is None:
            Q = np.diag([49.0, 1.0, 2.0, 0.0025, 100.0])
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.array([[100.0]]) if R is None else np.asarray(R, dtype=float)
        if self.Q.shape != (5, 5) or not np.isfinite(self.Q).all() or not np.allclose(self.Q, self.Q.T):
            raise ValueError("Q 必须是 5×5 的有限实对称矩阵")
        if np.linalg.eigvalsh(self.Q).min() < 0 or self.Q[4, 4] <= 0:
            raise ValueError("Q 必须半正定，且位移误差积分权重必须大于零")
        if self.R.shape != (1, 1) or not np.isfinite(self.R).all() or self.R[0, 0] <= 0:
            raise ValueError("R 必须是 1×1 的有限正数矩阵")
        if not np.isfinite(integral_limit) or integral_limit <= 0:
            raise ValueError("积分上限必须是有限正数")
        self.integral_limit = integral_limit  # m·s

        # 和 LQR 相同的求解步骤，这次得到五个反馈增益。
        self.P = solve_continuous_are(self.A, self.B, self.Q, self.R)
        gain = np.linalg.solve(self.R, self.B.T @ self.P)
        self.closed_loop_poles = np.linalg.eigvals(self.A - self.B @ gain)
        if not np.all(self.closed_loop_poles.real < 0):
            raise ValueError("当前权重未能使增广线性模型渐近稳定")
        self.K = gain[0]
        self.reset()

    def reset(self) -> None:
        """新一轮仿真开始时，清空位移和积分。"""
        self.position = 0.0
        self.target_position = 0.0
        self.integral = 0.0

    def compute(self, target_speed: float, speed: float, pitch: float,
                pitch_rate: float, dt: float) -> float:
        """输入速度（m/s）、角度（rad）、角速度（rad/s）和仿真时间差（s）。"""
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("时间差必须是有限非负数")
        self.position += speed * dt
        self.target_position += target_speed * dt
        position_error = self.position - self.target_position

        # 位移误差已累计了速度差。这里再对位移误差积分，保留持续偏差的影响。
        integral = self.integral + position_error * dt
        self.integral = max(-self.integral_limit, min(self.integral_limit, integral))
        error = np.array([position_error, speed - target_speed, pitch, pitch_rate, self.integral])
        torque = -float(self.K @ error)
        return max(-self.torque_limit, min(self.torque_limit, torque))
