"""两轮平衡车的直立 PD 控制器。正俯仰角表示车身前倾。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PDController:
    """输入车身姿态，输出每个车轮的关节力矩。目标为直立且静止。"""

    kp: float = 0.5          # N·m/rad
    kd: float = 0.02         # N·m·s/rad
    torque_limit: float = 0.05  # N·m，来自模型的 gear 和 ctrlrange

    def compute(self, pitch: float, pitch_rate: float) -> float:
        """pitch 单位为 rad，pitch_rate 单位为 rad/s。"""
        # 两轮绕 +Y 旋转。车身前倾时轮子向前追赶，车身受到反向力矩。
        proportional = self.kp * pitch
        # 前倾速度越大，越需要及时纠正。回正时此项会减小驱动力矩。
        derivative = self.kd * pitch_rate
        torque = proportional + derivative
        return max(-self.torque_limit, min(self.torque_limit, torque))
