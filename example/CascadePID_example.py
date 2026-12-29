"""速度 PI + 姿态 PD + 转向 PI，用 W/S、A/D 调速，空格清零。"""

import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithm.CascadePID import CascadePIDController
from keyboard_control import KeyboardControl
from mujoco_env import MITCommand, MujocoEnv


def read_pitch(obs: dict) -> tuple[float, float]:
    """IMU 与车身对齐，平面运动时用 Y 轴角速度近似俯仰角速度。"""
    w, x, y, z = obs["imu_quat"]
    sin_pitch = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sin_pitch)))
    return pitch, float(obs["imu_gyro"][1])


def forward_speed(obs: dict) -> float:
    """把世界坐标系下的水平速度投影到车头方向，单位为 m/s。"""
    qw, qx, qy, qz = obs["base_quat"]
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    vx, vy = obs["base_lin_vel"][:2]
    return vx * math.cos(yaw) + vy * math.sin(yaw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="无窗口静止平衡测试，不监听键盘")
    parser.add_argument("--duration", type=float, default=99999.0, help="仿真时长（秒）")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("仿真时长必须为有限正数")

    keyboard = KeyboardControl(v_step=0.05, w_step=0.1)
    controller = CascadePIDController()
    xml = ROOT / "description" / "bala2-fire-simplified.xml"
    inner_period = 1.0 / 500  # 姿态内环
    outer_period = 1.0 / 100  # 速度外环
    with ExitStack() as stack:
        env = stack.enter_context(MujocoEnv(xml, render=not args.headless))
        if not args.headless:
            keyboard.start()
            stack.callback(keyboard.stop)
            print("请选中仿真窗口。W/S 调整线速度，A/D 调整角速度，空格清零。")
        last_outer = env.reset()["time"]
        controller.reset()
        last_inner = last_outer
        next_outer = last_outer
        next_tick = time.perf_counter()
        next_print = 0.0
        while env.is_running():
            obs = env.get_obs()
            t = obs["time"]
            if t >= args.duration:
                break

            target_speed, target_yaw_rate = keyboard.get_command()
            speed = forward_speed(obs)
            yaw_rate = float(obs["imu_gyro"][2])
            if t >= next_outer:
                # 用两次外环采样的实际时间差积分。若错过周期，跳过旧的采样点。
                controller.update_speed(target_speed, speed, t - last_outer)
                last_outer = t
                next_outer += outer_period
                if next_outer <= t:
                    next_outer = t + outer_period

            # 每轮都更新姿态环，即使速度环还未到下一次采样时间。
            pitch, pitch_rate = read_pitch(obs)
            torque = controller.compute(pitch, pitch_rate)

            left, right = controller.wheel_torques(torque, target_yaw_rate, yaw_rate, t - last_inner)
            last_inner = t
            env.step([MITCommand(tau_ff=left), MITCommand(tau_ff=right)])

            if t >= next_print:
                print(f"t={t:5.3f}s  目标速度={target_speed:+.3f} m/s  "
                      f"实际速度={speed:+.4f} m/s  "
                      f"目标角速度={target_yaw_rate:+.2f} 实际角速度={yaw_rate:+.3f} rad/s  "
                      f"目标角={math.degrees(controller.target_pitch):+6.2f}°  "
                      f"实际角={math.degrees(pitch):+6.2f}°  "
                      f"左右力矩={left:+.5f}/{right:+.5f} N·m")
                next_print += 0.1

            next_tick += inner_period
            time.sleep(max(0.0, next_tick - time.perf_counter()))


if __name__ == "__main__":
    main()
