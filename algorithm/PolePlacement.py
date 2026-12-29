"""用连续时间极点配置设计两轮平衡车的纵向状态反馈。"""

import numpy as np
from scipy.signal import place_poles


def linear_model() -> tuple[np.ndarray, np.ndarray]:
    """直立、小角度、纯滚动模型。输入为每轮相同的力矩，状态以车身质心为参考。"""
    # 参数来自 description/bala2-fire-simplified.xml，采用国际单位制。
    mass, wheel_mass = 0.127, 0.017
    height, radius = 0.017, 0.0225
    body_inertia, wheel_inertia = 0.000054532, 0.000004303
    armature, damping = 4.5e-5, 0.001
    gravity = 9.81

    # 计算车轮惯性需要轮轴速度，计算电机折算惯量和关节阻尼的影响需要关节角速度。
    # 状态向量没有这两个量，因此用质心速度和俯仰角速度的线性组合表示它们。
    # axle 和 joint 分别保存这两组系数。
    # 轮轴速度 = 质心速度 - height * 俯仰角速度。
    axle = np.array([1.0, -height])
    # 关节角速度 = 轮轴速度 / radius - 俯仰角速度。
    joint = axle / radius - np.array([0.0, 1.0])

    # 合并车身、两个车轮和两个电机的惯性。阻尼作用在相对关节上。
    inertia = np.diag([mass, body_inertia])
    inertia += 2 * (wheel_mass + wheel_inertia / radius**2) * np.outer(axle, axle)
    inertia += 2 * armature * np.outer(joint, joint)
    resistance = 2 * damping * np.outer(joint, joint)

    # 状态顺序为 [前进位移, 前进速度, 俯仰角, 俯仰角速度]。
    A = np.zeros((4, 4))
    B = np.zeros((4, 1))
    A[0, 1] = A[2, 3] = 1.0
    # 第 2、4 行分别给出前进加速度和俯仰角加速度。
    A[1::2, 1::2] = np.linalg.solve(inertia, -resistance)
    A[1::2, 2] = np.linalg.solve(inertia, [0.0, mass * gravity * height])
    B[1::2, 0] = np.linalg.solve(inertia, 2 * joint)
    return A, B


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
