"""前馈控制（Feedforward），由目标运动和动力学模型提前算出参考姿态与力矩，再叠加 LQR 反馈。"""

import math

import numpy as np

from algorithm.LQR import LQRController
from algorithm.model import linear_model


class FeedforwardController:
    """先用模型反算前馈力矩，再由 LQR 反馈修正实际状态与参考轨迹的偏差。"""

    torque_limit = 0.05  # N·m，每个车轮的力矩上限

    def __init__(self, Q=None, R=None, response_time: float = 0.2,
                 acceleration_limit: float = 0.25):
        self.A, self.B = linear_model()
        self.feedback = LQRController(Q=Q, R=R)
        self.K = self.feedback.K
        if not math.isfinite(response_time) or response_time <= 0:
            raise ValueError("参考响应时间 response_time 必须是有限正数")
        if not math.isfinite(acceleration_limit) or acceleration_limit <= 0:
            raise ValueError("加速度上限 acceleration_limit 必须是有限正数")
        self.response_time = float(response_time)
        self.acceleration_limit = float(acceleration_limit)

        # 状态顺序为 [位移, 速度, 俯仰角, 俯仰角速度]。
        # 令参考轨迹以恒定加速度前进且参考俯仰角速度为零，由模型两行方程解出
        # 参考俯仰角和前馈力矩：
        #   a = A[1,1] v + A[1,2] theta + B[1,0] u
        #   0 = A[3,1] v + A[3,2] theta + B[3,0] u
        matrix = np.array([[self.A[1, 2], self.B[1, 0]],
                           [self.A[3, 2], self.B[3, 0]]])
        self._inverse_model = np.linalg.inv(matrix)
        pitch_row, torque_row = self._inverse_model
        self.theta_per_acceleration = float(pitch_row[0])
        self.theta_per_speed = float(-pitch_row[0] * self.A[1, 1]
                                     - pitch_row[1] * self.A[3, 1])
        self.torque_per_acceleration = float(torque_row[0])
        self.torque_per_speed = float(-torque_row[0] * self.A[1, 1]
                                      - torque_row[1] * self.A[3, 1])
        self.reset()

    def reset(self) -> None:
        """重置仿真时，清空实际位移、参考轨迹和参考姿态。"""
        self.position = 0.0
        self.target_position = 0.0
        self.reference_speed = 0.0
        self.reference_acceleration = 0.0
        self.reference_pitch = 0.0

    def compute(self, target_speed: float, speed: float, pitch: float,
                pitch_rate: float, dt: float) -> float:
        """输入目标速度（m/s）、实际速度与姿态和时间差（s），返回单轮平衡力矩。"""
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("时间差必须是有限非负数")
        self.position += speed * dt

        # 参考轨迹生成：速度误差先经过一阶趋近，再限制加速度大小。
        acceleration = (target_speed - self.reference_speed) / self.response_time
        self.reference_acceleration = max(
            -self.acceleration_limit, min(self.acceleration_limit, acceleration)
        )
        self.reference_speed += self.reference_acceleration * dt
        self.target_position += self.reference_speed * dt

        # 由动力学模型反算参考俯仰角和维持参考运动所需的前馈力矩。
        needed = np.array([
            self.reference_acceleration - self.A[1, 1] * self.reference_speed,
            -self.A[3, 1] * self.reference_speed,
        ])
        pitch_reference, feedforward = self._inverse_model @ needed
        self.reference_pitch = float(pitch_reference)

        # 参考俯仰角变化平缓，参考俯仰角速度按零处理；用 LQR 反馈修正其余偏差。
        error = np.array([
            self.position - self.target_position,
            speed - self.reference_speed,
            pitch - self.reference_pitch,
            pitch_rate,
        ])
        torque = float(feedforward) - float(self.K @ error)
        return max(-self.torque_limit, min(self.torque_limit, torque))
