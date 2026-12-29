"""在 Bala2 模型上演示车身直立 PID 控制，运行一秒后施加短暂扰动。"""

import argparse
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithm.PID import PIDController
from mujoco_env import MITCommand, MujocoEnv


def read_pitch(obs: dict) -> tuple[float, float]:
    """从 IMU 读取俯仰角及其变化率，单位为 rad 和 rad/s。"""
    w, x, y, z = obs["imu_quat"]  # 四元数表示的车身姿态，单位为无量纲
    sin_pitch = 2.0 * (w * y - z * x)  # sin(俯仰角) = 2(wy - zx)，近似平面运动时绕 Y 轴的旋转分量
    pitch = math.asin(max(-1.0, min(1.0, sin_pitch)))  # 俯仰角范围 [-π/2, +π/2]，正值表示车身前倾
    # IMU 与车身对齐，近似平面运动时绕 Y 轴的角速度就是俯仰角速度。
    return pitch, float(obs["imu_gyro"][1])  # 返回俯仰角和俯仰角速度(y轴角速度)，单位为 rad 和 rad/s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="关闭可视化窗口")
    parser.add_argument("--duration", type=float, default=99999.0, help="仿真时长（秒）")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("仿真时长必须为有限正数")

    controller = PIDController()
    xml = ROOT / "description" / "bala2-fire-simplified.xml"
    period = 1.0 / 500  # 外部控制频率 500 Hz，环境内部物理频率 2000 Hz
    with MujocoEnv(xml, render=not args.headless) as env:
        previous_time = env.reset()["time"]
        controller.reset()
        next_tick = time.perf_counter()  # 下一次循环的时间戳
        next_print = 0.0  # 下一次打印的时间戳
        while env.is_running():
            obs = env.get_obs()
            t = obs["time"]
            if t >= args.duration:
                break

            pitch, pitch_rate = read_pitch(obs)
            # 后台物理线程独立运行，同一帧被重复读取时 dt 为零。
            dt = t - previous_time
            previous_time = t
            torque = controller.compute(pitch, pitch_rate, dt)

            # 初始模型几乎完全直立。叠加 500 ms 的电机力矩脉冲，观察恢复过程。
            disturbance = 0.025 if 1.0 <= t < 1.50 else 0.0
            # MIT 关节增益保持为零。环境对合成力矩做最终限幅。
            command = MITCommand(tau_ff=torque + disturbance)
            env.step([command, command])

            if t >= next_print:
                print(f"t={t:5.3f}s  pitch={math.degrees(pitch):+7.3f}°  "
                      f"rate={math.degrees(pitch_rate):+8.3f}°/s  "
                      f"I={controller.ki * controller.integral:+.5f} N·m  "
                      f"PID={torque:+.5f} N·m  扰动={disturbance:+.3f} N·m")
                next_print += 0.1

            # step 只更新保持的命令，物理由后台线程推进。
            next_tick += period
            time.sleep(max(0.0, next_tick - time.perf_counter()))


if __name__ == "__main__":
    main()
