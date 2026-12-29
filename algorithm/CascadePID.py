"""两轮平衡车串级控制，速度 PI 给出目标俯仰角，姿态 PD 负责平衡，转向 PI 分配差动力矩。"""

from dataclasses import dataclass, field

from algorithm.PD import PDController


@dataclass
class CascadePIDController:
    """速度环慢速更新，两次更新之间姿态环沿用上次的目标角度。"""

    speed_kp: float = 1.0         # rad/(m/s)
    speed_ki: float = 1.0         # rad/m
    integral_limit: float = 0.08  # m，速度误差的时间积分上限
    pitch_limit: float = 0.10     # rad，目标倾角上限，约 5.73°
    attitude: PDController = field(default_factory=PDController)  # 内环姿态 PD 控制器
    yaw_kp: float = 0.01          # N·m·s/rad
    yaw_ki: float = 0.05          # N·m/rad
    yaw_integral_limit: float = 0.20  # rad
    yaw_integral: float = field(default=0.0, init=False)
    speed_integral: float = field(default=0.0, init=False)
    target_pitch: float = field(default=0.0, init=False)

    def reset(self) -> None:
        """清空速度和转向积分及目标角，内环 PD 没有需要保留的历史状态。"""
        self.speed_integral = 0.0
        self.yaw_integral = 0.0
        self.target_pitch = 0.0

    def update_speed(self, target_speed: float, speed: float, dt: float) -> float:
        """外环输入目标速度、实际速度（m/s）及外环时间差（s），输出目标角度（rad）。"""
        if dt < 0:
            raise ValueError("外环时间差不能为负")

        # 比目标慢时，要求车身前倾。限制积分，避免偏差持续累积。
        error = target_speed - speed
        integral = self.speed_integral + error * dt
        self.speed_integral = max(-self.integral_limit, min(self.integral_limit, integral))

        pitch = self.speed_kp * error + self.speed_ki * self.speed_integral
        self.target_pitch = max(-self.pitch_limit, min(self.pitch_limit, pitch))
        return self.target_pitch

    def compute(self, pitch: float, pitch_rate: float) -> float:
        """内环输入俯仰角（rad）和角速度（rad/s），输出限幅后的单轮力矩（N·m）。"""
        # 对实际角速度做反馈，避免目标角度突然改变时产生微分冲击。
        return self.attitude.compute(pitch - self.target_pitch, pitch_rate)

    def wheel_torques(self, torque: float, target_yaw_rate: float,
                      yaw_rate: float, dt: float) -> tuple[float, float]:
        """根据目标和实际转向角速度（rad/s），给平衡力矩叠加差动，返回左右轮力矩。"""
        if dt < 0:
            raise ValueError("转向环时间差不能为负")

        error = target_yaw_rate - yaw_rate
        integral = self.yaw_integral + error * dt
        self.yaw_integral = max(-self.yaw_integral_limit, min(self.yaw_integral_limit, integral))
        turn = self.yaw_kp * error + self.yaw_ki * self.yaw_integral

        # 优先保持平衡，转向只使用两轮剩余的力矩。正角速度表示左转。
        margin = self.attitude.torque_limit - abs(torque)
        turn = max(-margin, min(margin, turn))
        return torque - turn, torque + turn
