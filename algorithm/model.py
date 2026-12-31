"""两轮平衡车共用的纵向四状态线性模型。"""

import numpy as np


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
