"""两轮平衡车的直立 PID 控制器。正俯仰角表示车身前倾。"""

from dataclasses import dataclass, field


@dataclass
class PIDController:
    """输入车身姿态和仿真时间差，输出每个车轮的关节力矩。"""

    kp: float = 0.5              # N·m/rad
    ki: float = 1.0              # N·m/(rad·s)
    kd: float = 0.02             # N·m·s/rad
    integral_limit: float = 0.03  # rad·s，限制累积的角度误差积分
    torque_limit: float = 0.05    # N·m，单轮力矩上限
    integral: float = field(default=0.0, init=False)  # rad·s 积分项

    def reset(self) -> None:
        """仿真重新开始时，清除上一次实验的积分。"""
        self.integral = 0.0

    def compute(self, pitch: float, pitch_rate: float, dt: float) -> float:
        """pitch 单位为 rad，pitch_rate 为 rad/s，dt 为秒。"""
        if dt < 0:
            raise ValueError("仿真时间差不能为负")

        # 直立目标为零。每次累加一小块有符号的面积，再限制积分大小。
        self.integral += pitch * dt
        self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))

        proportional = self.kp * pitch
        integral_term = self.ki * self.integral
        derivative = self.kd * pitch_rate
        torque = proportional + integral_term + derivative
        return max(-self.torque_limit, min(self.torque_limit, torque))
