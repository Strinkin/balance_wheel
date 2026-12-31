"""纵向 SMC + 转向 PI，用 W/S、A/D 调速，空格清零。"""

import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithm.CascadePID import CascadePIDController
from algorithm.SMC import SMCController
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
    # 调参时在这里传入 poles、eta 和 phi。省略时使用 SMC.py 中的默认值。
    controller = SMCController()
    # 只复用串级示例的转向 PI 和左右轮力矩分配，不运行其速度环和姿态环。
    steering = CascadePIDController()
    print("滑模面系数 C =", controller.C.round(8))
    print(f"切换力矩幅值 eta={controller.eta} N·m，边界层半宽 phi={controller.phi} N·m·s")
    xml = ROOT / "description" / "bala2-fire-simplified.xml"
    period = 1.0 / 500
    with ExitStack() as stack:
        existing_threads = set(threading.enumerate())
        env = MujocoEnv(xml, render=not args.headless)
        # 被动查看器异步退出。先关闭环境，再等本次创建的线程释放图形资源。
        for worker in set(threading.enumerate()) - existing_threads:
            stack.callback(worker.join, timeout=2.0)
        stack.enter_context(env)
        if not args.headless:
            keyboard.start()
            stack.callback(keyboard.stop)
            print("请选中仿真窗口。W/S 调整线速度，A/D 调整角速度，空格清零。")
        last_time = env.reset()["time"]
        controller.reset()
        steering.reset()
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
            pitch, pitch_rate = read_pitch(obs)
            dt = t - last_time
            last_time = t
            torque = controller.compute(target_speed, speed, pitch, pitch_rate, dt)
            left, right = steering.wheel_torques(torque, target_yaw_rate, yaw_rate, dt)
            env.step([MITCommand(tau_ff=left), MITCommand(tau_ff=right)])

            if t >= next_print:
                print(f"t={t:5.3f}s  目标速度={target_speed:+.3f} m/s  "
                      f"实际速度={speed:+.4f} m/s  "
                      f"目标角速度={target_yaw_rate:+.2f} 实际角速度={yaw_rate:+.3f} rad/s  "
                      f"位移误差={controller.position - controller.target_position:+.4f} m  "
                      f"滑模变量 s={controller.s:+.7f} N·m·s  "
                      f"实际角={math.degrees(pitch):+6.2f}°  "
                      f"左右力矩={left:+.5f}/{right:+.5f} N·m")
                next_print += 0.1

            next_tick += period
            time.sleep(max(0.0, next_tick - time.perf_counter()))


if __name__ == "__main__":
    main()
