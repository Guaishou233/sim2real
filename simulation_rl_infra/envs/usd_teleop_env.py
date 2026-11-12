"""键盘遥操：用 resolve_scenes 打开场景 USD，再把操作者动作写成关节位置目标。

播放、物理场景和关节驱动都在 ``resolve_scenes``。这里不创建仿真，也不改刚度或阻尼。
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from simulation_rl_infra.envs.resolve_scenes import DriveJoint, ResolvedScene
from simulation_rl_infra.robots.piper import bimanual_config

_PIPER = bimanual_config()
ARM_ACTION_SCALE = _PIPER.joint_action_scale()
LEFT_ARM_JOINTS = list(_PIPER.left_arm_joints)
RIGHT_ARM_JOINTS = list(_PIPER.right_arm_joints)
GRIPPER_OPEN = dict(_PIPER.gripper_open)
GRIPPER_CLOSE = dict(_PIPER.gripper_close)
ACTION_DIM = len(LEFT_ARM_JOINTS) + len(RIGHT_ARM_JOINTS) + 2


def position_targets(action: np.ndarray, defaults: dict[str, float], drives: list[DriveJoint]) -> dict[str, float]:
    """把 14 维关节动作换成位置目标。不返回、不修改刚度或阻尼。"""
    raw = np.asarray(action, dtype=np.float32).reshape(-1)
    if raw.shape[0] != ACTION_DIM:
        raise ValueError(f"遥操动作应为 {ACTION_DIM} 维，收到 {raw.shape[0]}")
    by_name = {drive.name: drive for drive in drives}
    targets = {name: float(value) for name, value in defaults.items()}
    arm_names = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
    for index, name in enumerate(arm_names):
        drive = by_name[name]
        target = float(defaults[name]) + ARM_ACTION_SCALE * float(raw[index])
        targets[name] = float(np.clip(target, drive.lower, drive.upper))
    side_commands = (
        ("left_", GRIPPER_OPEN if float(raw[-2]) >= 0.0 else GRIPPER_CLOSE),
        ("right_", GRIPPER_OPEN if float(raw[-1]) >= 0.0 else GRIPPER_CLOSE),
    )
    for prefix, command in side_commands:
        for name, value in command.items():
            if not name.startswith(prefix) or name not in by_name:
                continue
            drive = by_name[name]
            targets[name] = float(np.clip(float(value), drive.lower, drive.upper))
    return targets


@dataclass
class UsdTeleopCfg:
    """遥操只记录要打开的 USD。场景内容以文件为准。"""

    usd_path: str
    robot_prim_path: str = "/World/piper_dual"
    task_name: str = "conveyor_demo"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "打开传送带场景 USD 后遥操 Piper"
    line: str = "teleop"
    seed: int | None = None
    class_type: str = "simulation_rl_infra.envs.usd_teleop_env:UsdTeleopEnv"


class _RobotData:
    def __init__(self, count: int) -> None:
        self.joint_pos = torch.zeros(1, count)
        self.default_joint_pos = torch.zeros(1, count)
        self.soft_joint_pos_limits = torch.zeros(1, count, 2)


class _Robot:
    def __init__(self, names: list[str]) -> None:
        self.joint_names = list(names)
        self.data = _RobotData(len(names))

    def find_joints(self, names: list[str], preserve_order: bool = True):
        del preserve_order
        missing = [name for name in names if name not in self.joint_names]
        if missing:
            raise KeyError(f"USD 机器人没有关节 {missing}，已有 {self.joint_names}")
        ids = [self.joint_names.index(name) for name in names]
        return ids, list(names)


class _Scene:
    def __init__(self, robot: _Robot) -> None:
        self.sensors: dict = {}
        self.env_origins = torch.zeros(1, 3)
        self._robot = robot

    def __getitem__(self, key: str):
        if key == "robot":
            return self._robot
        raise KeyError(key)


class _Sim:
    def render(self):
        return None


class UsdTeleopEnv:
    """播放由 ResolvedScene 完成。本类只把采集动作写成关节位置目标。"""

    robot_kind = "piper"
    arm_joint_names = (LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS)

    def __init__(self, cfg: UsdTeleopCfg, seed: int | None = None) -> None:
        self.cfg = cfg
        self.playback = ResolvedScene(cfg.usd_path, robot_prim_path=cfg.robot_prim_path)
        self.usd_path = self.playback.usd_path
        self.robot_prim_path = cfg.robot_prim_path
        self.drives = self.playback.drives
        self.action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(ACTION_DIM,), dtype=np.float32)
        self.num_envs = 1
        self.sim = _Sim()
        self._closed = False
        self._view = None
        self._sim_view = None
        self._indices = None
        self._dof_names: list[str] = []
        self._defaults: dict[str, float] = {}
        self._stiffness = None
        self.parsed_masses: dict[str, float] = {}
        robot = _Robot([drive.name for drive in self.drives])
        self.scene = _Scene(robot)
        del seed

    @property
    def device(self) -> str:
        return "cpu"

    def reset(self, seed: int | None = None):
        del seed
        self.playback.open()
        self.parsed_masses = self.playback.parsed_masses
        self._bind_articulation()
        self._remember_stiffness()
        self._refresh_state()
        robot = self.scene["robot"]
        self._defaults = {
            name: float(robot.data.joint_pos[0, index]) for index, name in enumerate(self._dof_names)
        }
        robot.data.default_joint_pos = robot.data.joint_pos.clone()
        self._write_targets(self._defaults)
        return {"policy": robot.data.joint_pos[0].clone()}, {}

    def step(self, action):
        array = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
        targets = position_targets(array, self._defaults, self.drives)
        self._write_targets(targets)
        self.playback.step(1)
        self._assert_drive_gains_unchanged()
        self._refresh_state()
        reward = torch.zeros(1)
        terminated = torch.zeros(1, dtype=torch.bool)
        truncated = torch.zeros(1, dtype=torch.bool)
        return {"policy": self.scene["robot"].data.joint_pos[0].clone()}, reward, terminated, truncated, {}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.playback.close()
        self._view = None
        self._sim_view = None

    def _bind_articulation(self) -> None:
        import omni.physics.tensors as tensors

        patterns = (
            f"{self.robot_prim_path}/root_joint",
            self.robot_prim_path,
            f"{self.robot_prim_path}/world",
        )
        last_error: Exception | None = None
        for _ in range(8):
            try:
                sim_view = tensors.create_simulation_view("torch")
                for pattern in patterns:
                    view = sim_view.create_articulation_view(pattern)
                    if int(getattr(view, "count", 0) or 0) < 1:
                        continue
                    names = [str(name) for name in view.get_metatype(0).dof_names]
                    self._require_known_joints(names)
                    self._sim_view = sim_view
                    self._view = view
                    self._dof_names = names
                    self._indices = torch.tensor([0], dtype=torch.int32)
                    self._install_robot(names)
                    return
                last_error = RuntimeError(f"没有在 {patterns} 找到 articulation")
            except Exception as exc:
                last_error = exc
            self.playback.step(3)
        raise RuntimeError(f"播放后仍无法绑定 USD 里的机器人 {self.robot_prim_path}: {last_error}") from last_error

    def _require_known_joints(self, names: list[str]) -> None:
        needed = [drive.name for drive in self.drives]
        missing = [name for name in needed if name not in names]
        if missing:
            raise RuntimeError(f"PhysX 关节名和 USD 不一致，缺少 {missing}，实际 {names}")

    def _install_robot(self, names: list[str]) -> None:
        robot = _Robot(names)
        by_name = {drive.name: drive for drive in self.drives}
        for index, name in enumerate(names):
            drive: DriveJoint | None = by_name.get(name)
            if drive is None:
                continue
            robot.data.soft_joint_pos_limits[0, index, 0] = drive.lower
            robot.data.soft_joint_pos_limits[0, index, 1] = drive.upper
        self.scene = _Scene(robot)

    def _remember_stiffness(self) -> None:
        stiffness = self._view.get_dof_stiffnesses()
        self._stiffness = stiffness.detach().clone() if hasattr(stiffness, "detach") else np.array(stiffness, copy=True)

    def _write_targets(self, targets: dict[str, float]) -> None:
        current = self._view.get_dof_position_targets()
        if hasattr(current, "detach"):
            buffer = current.detach().clone()
        else:
            buffer = np.array(current, copy=True)
        for name, value in targets.items():
            buffer[0, self._dof_names.index(name)] = value
        indices = self._indices
        if hasattr(buffer, "device"):
            indices = indices.to(device=buffer.device)
        self._view.set_dof_position_targets(buffer, indices)

    def _assert_drive_gains_unchanged(self) -> None:
        stiffness = self._view.get_dof_stiffnesses()
        if hasattr(stiffness, "detach"):
            same = torch.allclose(stiffness, self._stiffness)
        else:
            same = np.allclose(np.asarray(stiffness), np.asarray(self._stiffness))
        if not same:
            raise RuntimeError("播放过程中关节刚度被改写。遥操只允许写位置目标。")

    def _refresh_state(self) -> None:
        positions = self._view.get_dof_positions()
        if hasattr(positions, "detach"):
            values = positions.detach().to(device="cpu", dtype=torch.float32).reshape(1, -1)
        else:
            values = torch.as_tensor(np.asarray(positions), dtype=torch.float32).reshape(1, -1)
        self.scene["robot"].data.joint_pos = values
