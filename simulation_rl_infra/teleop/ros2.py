"""Read ROS 2 joint feedback using a separate ROS-compatible Python process."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np

from simulation_rl_infra.paths import repo_root


class Ros2JointInput:
    """Assemble fresh per-arm JointState feedback into the configured action layout.

    The helper only subscribes. Its interpreter/ROS environment is independent of
    Isaac's Python, allowing ROS Humble's Python 3.10 with Isaac's Python 3.12.
    """

    def __init__(self, spec, config: dict) -> None:
        self.spec = spec
        self.config = dict(config)
        self.station = config.get("station")
        self.arms = [dict(source) for source in config.get("arms", [])]
        if self.station:
            # A simultaneous check or another model must never supply this session's input.
            prefix = f"/simrl/{self.station['robot_asset_id']}/s{os.getpid()}_{time.monotonic_ns()}"
            for arm in self.arms:
                for key in ("joint_topic", "gripper_topic"):
                    arm[key] = f"{prefix}/{arm[key].lstrip('/')}"
        if len(self.arms) != len(spec.arms):
            raise ValueError("teleop.real_robot.arms must match the configured action arms in order")
        self.units = config.get("joint_units", "radians")
        self.gripper_range = tuple(float(v) for v in config.get("gripper_range", [0, 100]))
        self.max_age = float(config.get("max_state_age_s", 0.5))
        self.startup_timeout = float(config.get("startup_timeout_s", 10.0))
        if self.units not in {"radians", "degrees"}:
            raise ValueError("teleop.real_robot.joint_units must be radians or degrees")
        if (len(self.gripper_range) != 2 or not all(map(math.isfinite, self.gripper_range))
                or self.gripper_range[1] <= self.gripper_range[0]):
            raise ValueError("teleop.real_robot.gripper_range must be finite [closed, open]")
        if not all(math.isfinite(v) and v > 0 for v in (self.max_age, self.startup_timeout)):
            raise ValueError("ROS feedback timeouts must be finite and positive")
        if spec.mode != "absolute":
            raise ValueError("real robot feedback requires an absolute joint action configuration")
        self.streams = []
        for arm, source in zip(spec.arms, self.arms):
            for part, count in (("joint", len(arm.joints)), ("gripper", 1)):
                topic = source.get(f"{part}_topic", "")
                names = list(source.get(f"{part}_names") or [])
                if not topic or (names and (len(names) != count or len(set(names)) != count)):
                    raise ValueError(f"invalid ROS {part}_topic/{part}_names for {arm.robot}")
                self.streams.append({"topic": topic, "names": names, "count": count})
        self._samples = [None] * len(self.streams)
        self._process = None
        self._relay = None
        self._buffer = bytearray()
        self._started = time.monotonic()
        self.status = ""

    def start(self) -> None:
        if self._process is not None:
            return
        helper = repo_root() / "scripts" / "ros2_teleop_input.py"
        python = [os.path.expanduser(str(self.config.get("python", "/usr/bin/python3"))), "-u"]
        setup = os.path.expandvars(os.path.expanduser(str(self.config.get("ros_setup") or "")))
        if not setup and not os.environ.get("ROS_DISTRO"):
            candidates = sorted(Path("/opt/ros").glob("*/setup.bash"))
            if len(candidates) == 1:
                setup = str(candidates[0])
        if setup:
            if not Path(setup).is_file():
                raise FileNotFoundError(f"teleop.real_robot.ros_setup does not exist: {setup}")
            python = ["bash", "-c", 'source "$1" || exit $?; shift; exec "$@"',
                      "simrl-ros2-input", setup, *python]
        env = os.environ.copy()
        if self.station:
            for key in ("ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER", "ROS_LOCALHOST_ONLY",
                        "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE"):
                env.pop(key, None)
            env.update(ROS_DOMAIN_ID=os.environ.get("SIMRL_TELEOP_DOMAIN_ID", str(self.station["local_domain"])),
                       ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", RMW_IMPLEMENTATION="rmw_fastrtps_cpp")
        try:
            self._process = subprocess.Popen([*python, str(helper), "--streams-json", json.dumps(self.streams)],
                                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0, env=env)
            if self.station:
                config = dict(self.config, arms=self.arms)
                self._relay = subprocess.Popen([*python, str(helper.with_name("station_feedback_ros.py")),
                                                json.dumps(config)], stdin=subprocess.PIPE, env=env,
                                               start_new_session=True)
        except BaseException:
            self.close()
            raise
        os.set_blocking(self._process.stdout.fileno(), False)
        self._started = time.monotonic()
        self._set_status("waiting")

    def _set_status(self, status: str) -> None:
        if self.status == status:
            return
        self.status = status
        labels = {"waiting": "等待 ROS 2 关节和夹爪反馈，保持初始目标",
                  "active": "反馈已就绪，仿真跟随真机",
                  "stale": "ROS 2 反馈过期，暂停跟随并保持当前姿态"}
        print(f"[teleop/real_robot] {labels[status]}", flush=True)

    def _ingest(self, packet: dict) -> None:
        if "error" in packet:
            raise RuntimeError(f"ROS 2 input: {packet['error']}")
        index = int(packet["stream"])
        if not 0 <= index < len(self.streams):
            raise ValueError("unexpected ROS feedback stream index")
        values = np.asarray(packet["position"], dtype=np.float64)
        received_at = float(packet["received_at"])
        if (values.shape != (self.streams[index]["count"],) or not np.isfinite(values).all()
                or not math.isfinite(received_at)):
            raise ValueError(f"invalid JointState feedback on {self.streams[index]['topic']}")
        self._samples[index] = (values, received_at)

    def read_action(self) -> np.ndarray | None:
        if self._relay is not None and self._relay.poll() is not None:
            raise RuntimeError(f"主臂反馈桥已退出 ({self._relay.returncode}): {self.station['ssh_host']}")
        if self._process is not None:
            for _ in range(8):
                try:
                    chunk = os.read(self._process.stdout.fileno(), 65536)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                self._buffer.extend(chunk)
            if len(self._buffer) > 1024 * 1024:
                raise RuntimeError("ROS input buffer exceeded 1 MiB")
            while b"\n" in self._buffer:
                line, _, self._buffer = self._buffer.partition(b"\n")
                try:
                    packet = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    print(f"[ros2] {line.decode(errors='replace')}", flush=True)
                    continue
                self._ingest(packet)
            if self._process.poll() is not None:
                raise RuntimeError(f"ROS 2 input process exited ({self._process.returncode}); "
                                   "check teleop.real_robot.python and ros_setup")
        now = time.monotonic()
        if any(sample is None for sample in self._samples):
            self._set_status("waiting")
            if now - self._started > self.startup_timeout:
                missing = [s["topic"] for s, sample in zip(self.streams, self._samples) if sample is None]
                raise TimeoutError(f"未收到 ROS 2 JointState 反馈: {missing}；检查话题与 ROS_DOMAIN_ID/DDS 配置")
            return None
        if any(not 0 <= now - sample[1] <= self.max_age for sample in self._samples):
            self._set_status("stale")
            return None
        parts = []
        source_lo, source_hi = self.gripper_range
        target_lo, target_hi = self.spec.gripper_range
        for i, _arm in enumerate(self.spec.arms):
            q = self._samples[2 * i][0]
            if self.units != self.spec.units:
                q = np.rad2deg(q) if self.spec.units == "degrees" else np.deg2rad(q)
            fraction = np.clip((self._samples[2 * i + 1][0] - source_lo) / (source_hi - source_lo), 0, 1)
            parts.extend((q, target_lo + (target_hi - target_lo) * fraction))
        self._set_status("active")
        return np.concatenate(parts).astype(np.float32)

    def close(self) -> None:
        if self._relay is not None:
            self._relay.stdin.close()
            if self._relay.poll() is None:
                # Also stop its SSH child, even if it is blocked on a dead link.
                os.killpg(self._relay.pid, signal.SIGTERM)
                try:
                    self._relay.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(self._relay.pid, signal.SIGKILL)
                    self._relay.wait()
            self._relay = None
        if self._process is None:
            return
        try:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=3)
        finally:
            self._process.stdout.close()
            self._process = None
