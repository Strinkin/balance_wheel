"""Bala2 MuJoCo hardware-like environment (Python 3.10+).

Install: pip install mujoco numpy
Run: python mujoco_env.py --xml bala2-fire-simplified.xml
The original MJCF requires meshes/{chassis,wheel_left,wheel_right}.stl.
Use --primitive-fallback only for testing when those meshes are unavailable.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time
from typing import Sequence
import warnings
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


@dataclass(frozen=True, slots=True)
class MITCommand:
    """Joint-side MIT command: rad, rad/s, N*m/rad, N*m*s/rad, N*m."""
    q: float = 0.0
    dq: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    tau_ff: float = 0.0


class MujocoEnv:
    """Real-time, asynchronous two-wheel simulator.

    The simulation starts on construction. step() atomically replaces BOTH
    MIT commands and returns the latest completed observation; it does not
    advance physics or wait for the new command to be applied.
    A background worker uses zero-order hold on the last command, recomputes
    MIT torque, and calls mj_step exactly once every simulated 0.5 ms.
    reset() clears commands and resets the simulation and real-time clock.
    Array fields are copies; joint order is [left, right] throughout.
    """

    MIT_FREQ = 2000
    DT = 1.0 / MIT_FREQ
    JOINT_NAMES = ("left_wheel_joint", "right_wheel_joint")
    MOTOR_NAMES = ("left_motor", "right_motor")

    def __init__(
        self,
        xml_path: str | Path = "bala2-fire-simplified.xml",
        render: bool = True,
        render_freq: float = 60.0,
        *,
        primitive_fallback: bool = False,
    ) -> None:
        if not math.isfinite(render_freq) or render_freq <= 0:
            raise ValueError("render_freq must be positive and finite")

        self._xml_path = Path(xml_path).expanduser().resolve()
        self._fallback = self._prepare_fallback(primitive_fallback)
        self._model = self._load_model()
        self._data = mujoco.MjData(self._model)
        self._render_period = 1.0 / render_freq
        self._physics_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._closed = False
        self._viewer = None
        self._render_model = None
        self._render_data = None
        self._render_thread = None
        self._sim_thread = None

        m = self._model
        joints = [self._id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.JOINT_NAMES]
        motors = [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.MOTOR_NAMES]
        self._qadr = np.array([m.jnt_qposadr[j] for j in joints], dtype=int)
        self._vadr = np.array([m.jnt_dofadr[j] for j in joints], dtype=int)
        self._motors = np.array(motors, dtype=int)
        self._gear = m.actuator_gear[self._motors, 0].copy()
        for j, a, gear in zip(joints, motors, self._gear):
            if (
                m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE
                or m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT
                or m.actuator_trnid[a, 0] != j
                or not math.isfinite(gear) or gear == 0
                or m.actuator_dyntype[a] != mujoco.mjtDyn.mjDYN_NONE
                or m.actuator_gaintype[a] != mujoco.mjtGain.mjGAIN_FIXED
                or m.actuator_gainprm[a, 0] != 1
                or m.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_NONE
            ):
                raise ValueError("Expected the XML's direct hinge motor: " + m.actuator(a).name)
        self._ctrl_limited = m.actuator_ctrllimited[self._motors].astype(bool)
        self._ctrl_range = m.actuator_ctrlrange[self._motors].copy()
        self._ctrl_min = np.where(self._ctrl_limited, self._ctrl_range[:, 0], -np.inf)
        self._ctrl_max = np.where(self._ctrl_limited, self._ctrl_range[:, 1], np.inf)
        self._gyro = self._sensor_slice("imu_gyro", 3)
        self._acc = self._sensor_slice("imu_accel", 3)
        self._orientation = self._sensor_slice("imu_orientation", 4)
        self._chassis = self._id(mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self._zero = (MITCommand(), MITCommand())

        try:
            if render:
                # Keep rendering separate; only mouse forces and torques feed back.
                import mujoco.viewer as viewer
                self._render_model = self._load_model()
                self._render_data = mujoco.MjData(self._render_model)
                mujoco.mj_forward(self._render_model, self._render_data)
                self._viewer = viewer.launch_passive(  # 调用被动模式查看器启动函数
                    self._render_model,  # 传入 MuJoCo 模型
                    self._render_data,  # 传入仿真数据
                    show_left_ui=False,  # 隐藏左侧 UI 面板
                    show_right_ui=False,  # 隐藏右侧 UI 面板
                )  # 启动查看器（返回 viewer 对象，需配合 sync 使用）
                with self._viewer.lock():  # 获取查看器锁，避免与渲染线程冲突
                    self._viewer.cam.distance = 0.6  # 相机到观察目标的距离；默认由模型包围盒自动计算（无固定绝对值）
                    self._viewer.cam.azimuth = 135  # 相机水平方位角（度）；默认 90
                    self._viewer.cam.elevation = -20  # 相机仰角（度）；默认 -45
            self.reset()
            self._sim_thread = threading.Thread(
                target=self._physics_loop, name="mujoco-mit-2khz", daemon=True
            )
            self._sim_thread.start()
            if self._viewer is not None:
                self._render_thread = threading.Thread(
                    target=self._render_loop, name="mujoco-render", daemon=True
                )
                self._render_thread.start()
        except BaseException:
            self.close()
            raise

    def _prepare_fallback(self, enabled: bool) -> str | None:
        """Keep source MJCF unchanged; approximate missing assets only on opt-in."""
        root = ET.parse(self._xml_path).getroot()
        compiler = root.find("compiler")
        meshdir = compiler.get("meshdir", "") if compiler is not None else ""
        mesh_root = self._xml_path.parent / meshdir
        missing = [
            str(mesh_root / mesh.attrib["file"])
            for mesh in root.findall("./asset/mesh")
            if "file" in mesh.attrib and not (mesh_root / mesh.attrib["file"]).is_file()
        ]
        if not missing:
            return None
        if not enabled:
            raise FileNotFoundError(
                "MJCF mesh files are missing:\n" + "\n".join(missing)
                + "\nSupply the original meshes or explicitly enable primitive_fallback."
            )
        warnings.warn(
            "Using approximate box/cylinder geometry because STL meshes are missing. "
            "Collision and dynamics are NOT validated against the original robot.",
            RuntimeWarning, stacklevel=2,
        )
        asset = root.find("asset")
        if asset is not None:
            for mesh in list(asset.findall("mesh")):
                asset.remove(mesh)
        # XML wheel radius = 22.5 mm; width and chassis shape are estimates.
        # Preserve authored explicit inertials, joint axes, sensors and motors.
        for geom in root.iter("geom"):
            name = geom.get("name")
            if name == "chassis_geom":
                geom.attrib.pop("mesh", None)
                geom.attrib.update(type="box", size="0.026 0.027 0.025", pos="0 0 0.017")
            elif name in ("wheel_left_geom", "wheel_right_geom"):
                geom.attrib.pop("mesh", None)
                geom.attrib.update(type="cylinder", size="0.0225 0.009",
                                   quat="0.7071067811865476 0.7071067811865476 0 0")
        return ET.tostring(root, encoding="unicode")

    def _load_model(self) -> mujoco.MjModel:
        if self._fallback is None:
            model = mujoco.MjModel.from_xml_path(str(self._xml_path))
        else:
            model = mujoco.MjModel.from_xml_string(self._fallback)
        model.opt.timestep = self.DT
        return model

    def _id(self, kind, name: str) -> int:
        idx = mujoco.mj_name2id(self._model, kind, name)
        if idx < 0:
            raise ValueError(f"Missing MJCF object: {name}")
        return idx

    def _sensor_slice(self, name: str, dimension: int) -> slice:
        i = self._id(mujoco.mjtObj.mjOBJ_SENSOR, name)
        if self._model.sensor_dim[i] != dimension:
            raise ValueError(f"Unexpected sensor dimension: {name}")
        start = int(self._model.sensor_adr[i])
        return slice(start, start + dimension)

    def _check_open(self) -> None:
        if self._error is not None:
            raise RuntimeError("MuJoCo background worker failed") from self._error
        if self._closed or self._stop.is_set():
            raise RuntimeError("MuJoCo environment is closed or stopped")

    @staticmethod
    def _copy_obs(obs: dict) -> dict:
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in obs.items()}

    def _validate_commands(self, commands: Sequence[MITCommand]) -> tuple[MITCommand, ...]:
        commands = tuple(commands)
        if len(commands) != 2:
            raise ValueError("step() requires exactly two MITCommand objects: [left, right]")
        result = []
        for c in commands:
            if not isinstance(c, MITCommand):
                raise TypeError("Each command must be an MITCommand")
            q, dq, kp, kd, tau = map(float, (c.q, c.dq, c.kp, c.kd, c.tau_ff))
            if not all(map(math.isfinite, (q, dq, kp, kd, tau))):
                raise ValueError("MIT fields must be finite")
            if kp < 0 or kd < 0:
                raise ValueError("kp and kd must be nonnegative")
            result.append(MITCommand(q, dq, kp, kd, tau))
        return tuple(result)

    def _apply_mit(self, commands: tuple[MITCommand, ...]) -> np.ndarray:
        d = self._data
        tau = np.array([
            c.kp * (c.q - d.qpos[q]) + c.kd * (c.dq - d.qvel[v]) + c.tau_ff
            for c, q, v in zip(commands, self._qadr, self._vadr)
        ], dtype=float)
        if not np.all(np.isfinite(tau)):
            raise FloatingPointError("Non-finite MIT torque")
        # Motor joint torque = gear * ctrl, NOT ctrl itself. The supplied
        # XML has gear=0.05 and ctrlrange=[-1,1] -> +/- 0.05 N*m.
        d.ctrl[self._motors] = np.clip(tau / self._gear, self._ctrl_min, self._ctrl_max)
        return tau

    def _publish_observation(self, requested_torque: np.ndarray, *, reset: bool = False) -> None:
        """Called only under the physics lock; publish a coherent snapshot."""
        d = self._data
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))
                and np.all(np.isfinite(d.sensordata))):
            raise FloatingPointError("Non-finite simulation state")
        body_vel = np.empty(6)
        # mj_objectVelocity returns [angular, linear], world-oriented when flg_local=0.
        mujoco.mj_objectVelocity(
            self._model, d, mujoco.mjtObj.mjOBJ_BODY, self._chassis, body_vel, 0
        )
        obs = {
            "joint_pos": d.qpos[self._qadr].copy(),             # rad
            "joint_vel": d.qvel[self._vadr].copy(),             # rad/s
            "joint_torque": d.qfrc_actuator[self._vadr].copy(), # N*m, applied actuator torque
            "joint_torque_cmd": requested_torque.copy(),       # N*m, before saturation
            "imu_gyro": d.sensordata[self._gyro].copy(),        # rad/s, IMU local frame
            "imu_acc": d.sensordata[self._acc].copy(),          # m/s^2, specific force
            "imu_quat": d.sensordata[self._orientation].copy(), # wxyz, IMU orientation
            "base_quat": d.xquat[self._chassis].copy(),          # wxyz, world orientation
            "base_lin_vel": body_vel[3:].copy(),                 # m/s, world-oriented
            "time": float(d.time),                              # seconds
        }
        visual_state = None
        if self._viewer is not None:
            visual_state = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), float(d.time))
        now = time.perf_counter()
        with self._cache_lock:
            if reset:
                self._commands = self._zero
                # Replace the buffer so any frame still rendering writes to the old one.
                self._mouse_wrench = np.zeros_like(d.xfrc_applied)
            self._latest_obs = obs
            self._visual_state = visual_state
            self._timing = {
                "steps": self._steps,
                "sim_time": float(d.time),
                "wall_time": now - self._wall_start,
                "lag_sec": now - self._wall_start - float(d.time),
                "actual_hz": self._steps / max(now - self._wall_start, 1e-9),
                "max_lag_sec": self._max_lag,
            }

    def reset(self) -> dict:
        """Reset to the XML's initial state, zero commands and resume automatically."""
        with self._physics_lock:
            self._check_open()
            mujoco.mj_resetData(self._model, self._data)
            self._data.ctrl[:] = 0.0
            mujoco.mj_forward(self._model, self._data)
            self._steps = 0
            self._max_lag = 0.0
            self._wall_start = time.perf_counter()
            self._publish_observation(np.zeros(2), reset=True)
            with self._cache_lock:
                return self._copy_obs(self._latest_obs)

    def step(self, commands: Sequence[MITCommand]) -> dict:
        """Replace the held MIT packets and return the latest available observation."""
        packets = self._validate_commands(commands)
        with self._cache_lock:
            self._check_open()
            self._commands = packets
            return self._copy_obs(self._latest_obs)

    def get_obs(self) -> dict:
        """Return the latest available observation without changing commands."""
        with self._cache_lock:
            self._check_open()
            return self._copy_obs(self._latest_obs)

    def get_timing(self) -> dict:
        """Return real-time tracking statistics since reset."""
        with self._cache_lock:
            self._check_open()
            return self._timing.copy()

    def _physics_loop(self) -> None:
        try:
            while not self._stop.is_set():
                with self._physics_lock:
                    deadline = self._wall_start + (self._steps + 1) * self.DT
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        with self._cache_lock:
                            commands = self._commands
                            if self._viewer is not None:
                                self._data.xfrc_applied[:] = self._mouse_wrench
                        tau = self._apply_mit(commands)
                        old_time = float(self._data.time)
                        mujoco.mj_step(self._model, self._data)
                        if not math.isclose(self._data.time, old_time + self.DT,
                                            rel_tol=0, abs_tol=1e-9):
                            raise RuntimeError("Physics time reset unexpectedly")
                        # mj_step integrates qpos/qvel last; refresh derived fields
                        # and IMU sensors for the resulting state without advancing time.
                        mujoco.mj_forward(self._model, self._data)
                        self._steps += 1
                        lag = time.perf_counter() - deadline
                        self._max_lag = max(self._max_lag, lag)
                        self._publish_observation(tau)
                        continue
                # Absolute-time scheduling: if behind, execute overdue steps
                # in order without skipping physics or changing the timestep.
                self._stop.wait(max(0.0, remaining))
        except Exception as exc:
            self._error = exc
            self._stop.set()

    def render(self) -> None:
        """Sync one visual snapshot; background renderer calls this at render_freq."""
        with self._render_lock:
            viewer = self._viewer
            if viewer is None or not viewer.is_running():
                return
            with self._cache_lock:
                state = self._visual_state
                mouse_wrench = self._mouse_wrench
            if state is None:
                return
            qpos, qvel, ctrl, sim_time = state
            m, d = self._render_model, self._render_data
            with viewer.lock():
                d.qpos[:] = qpos
                d.qvel[:] = qvel
                d.ctrl[:] = ctrl
                d.time = sim_time
                d.xfrc_applied.fill(0)
                mujoco.mj_forward(m, d)
            viewer.sync()
            # sync() computes the current mouse perturbation, or zeros on release.
            with viewer.lock():
                with self._cache_lock:
                    mouse_wrench[:] = d.xfrc_applied

    def _render_loop(self) -> None:
        try:
            while not self._stop.is_set():
                if not self._viewer.is_running():
                    self._stop.set()
                    return
                start = time.perf_counter()
                self.render()
                self._stop.wait(max(0.0, self._render_period - (time.perf_counter() - start)))
        except Exception as exc:
            self._error = exc
            self._stop.set()

    def is_running(self) -> bool:
        return not self._closed and not self._stop.is_set()

    def close(self) -> None:
        """Stop background threads and close the passive viewer."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        for worker in (self._sim_thread, self._render_thread):
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                worker.join()
        with self._render_lock:
            if self._viewer is not None:
                self._viewer.close()
                self._viewer = None

    def __enter__(self) -> MujocoEnv:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def main() -> None:
    """Example: external MIT packets at 50 Hz, simulated driver at 2 kHz."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=Path(__file__).resolve().parent / "description" / "bala2-fire-simplified.xml")
    parser.add_argument("--headless", action="store_true", help="Disable the viewer")
    parser.add_argument("--primitive-fallback", action="store_true", help="Use approximate geometry if STL files are missing")
    parser.add_argument("--duration", type=float, default=60.0, help="Demo duration in wall seconds")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")

    # Example only: raw wheel velocity control, NOT a balancing controller.
    # Both hinge axes are +Y in this XML, so equal signs drive both wheels.
    with MujocoEnv(args.xml, render=not args.headless,
                   primitive_fallback=args.primitive_fallback) as env:
        obs = env.reset()
        start = time.perf_counter()
        next_send = start
        next_print = start
        try:
            while env.is_running() and time.perf_counter() - start < args.duration:
                commands = [
                    MITCommand(dq=-3.0, kd=0.01),  # left
                    MITCommand(dq=-3.0, kd=0.01),  # right
                ]
                obs = env.step(commands)
                now = time.perf_counter()
                if now >= next_print:
                    stats = env.get_timing()
                    print(f"sim={obs['time']:.3f}s "
                          f"vel={obs['joint_vel'].round(3)} "
                          f"torque={obs['joint_torque'].round(4)} "
                          f"driver={stats['actual_hz']:.0f}Hz "
                          f"lag={stats['lag_sec'] * 1000:.2f}ms")
                    next_print = now + 1.0
                next_send += 0.02  # 20 ms = 50 Hz command rate
                time.sleep(max(0.0, next_send - time.perf_counter()))
            if env._error is not None:
                raise RuntimeError("Background worker failed") from env._error
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
