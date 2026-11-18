"""在 ``ConveyorBelt.usd`` 里跑翻箱任务，并按快递盒朝向给奖励。

场景由 ``SceneRuntime`` 按 Isaac Lab 标准链路重建：``SimulationContext`` +
``InteractiveScene``，物理场景由 ``physics_cfg`` 对齐 USD。``num_envs > 1`` 时
每份环境都是同一份 USD 的克隆，传送带代理和盒子位姿按环境名册展开。这份场景没有
机械臂，由任务配置生成。专用策略可通过独立动作适配器控制单双臂。
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch

from simulation_rl_infra.envs.scene import SceneRuntime, TaskSceneSpec, as_env_ids
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config
from simulation_rl_infra.envs.scene.cameras import install_cameras, read_cameras
from simulation_rl_infra.tasks.box_flip.reward import FlipRewardTracker
from simulation_rl_infra.tasks.box_flip.score import (
    body_up_z,
    observation_vector,
    pose_from_xyzw,
    scene_box_paths,
)

BOX_STATE_DIM = 7


def _first_row(values) -> list[float]:
    """PhysX 视图可能返回 torch tensor、warp array 或 numpy。统一取第一行 7 个数。"""
    return _rows(values).tolist()[0]


def _rows(values) -> np.ndarray:
    """把 PhysX 视图返回的变换统一成 ``(N, 7)`` 的 numpy。"""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    elif hasattr(values, "numpy") and not isinstance(values, np.ndarray):
        values = values.numpy()
    return np.asarray(values, dtype=np.float32).reshape(-1, 7)


def covers_env(env_ids, index: int = 0) -> bool:
    """RLinf 用 env_ids 指定要重置的环境。None 表示全部。"""
    if env_ids is None:
        return True
    if isinstance(env_ids, slice):
        return index in range(index + 1)[env_ids]
    if isinstance(env_ids, (int, np.integer)):
        return int(env_ids) == index
    if hasattr(env_ids, "detach"):
        values = env_ids.detach().reshape(-1).cpu().tolist()
    else:
        values = np.asarray(env_ids).reshape(-1).tolist()
    return any(int(value) == index for value in values)


class BoxFlipEnv:
    """打开传送带场景并播放，按 USD 中实际存在的 longbox 计算翻面奖励。"""

    def __init__(self, cfg, seed: int | None = None) -> None:
        del seed
        self.cfg = cfg
        spec = TaskSceneSpec(
            task=getattr(cfg, "task_name", "box_flip"),
            robot=getattr(cfg, "robot", ""),
            usd_path=cfg.usd_path,
            robot_prim_path=getattr(cfg, "robot_prim_path", "") or "",
            robot_spawn=getattr(cfg, "robot_spawn", None),
            robot_spawns=getattr(cfg, "robot_spawns", ()) or (),
        )
        self.runtime = SceneRuntime(
            spec,
            num_envs=int(getattr(cfg, "num_envs", 1)),
            device=getattr(cfg, "device", None),
            env_spacing=getattr(cfg, "env_spacing", None),
            simulation_cfg=getattr(cfg, "sim", None),
        )
        self.usd_path = self.runtime.usd_path
        self.num_envs = self.runtime.num_envs
        self.camera_config = getattr(cfg, "cameras", {}) or {}
        install_cameras(self.runtime, self.camera_config)
        action_config = getattr(cfg, "action_adapter", {}) or default_joint_config(self.runtime.robot_spawns)
        self.action_spec = JointActionSpec(action_config, self.runtime.robot_spawns)
        self.action_adapter = None
        self.action_dim = self.action_spec.action_dim
        self.reward_tracker = FlipRewardTracker(self.num_envs, getattr(cfg, "reward_config", {}))
        # 只读一次源 USD，随后把实际盒子名册展开到各环境；不假定盒子数量或编号。
        box_suffixes = scene_box_paths("", self.usd_path)
        self.env_box_paths: tuple[tuple[str, ...], ...] = tuple(
            tuple(f"{root}{suffix}" for suffix in box_suffixes) for root in self.runtime.env_roots
        )
        self.box_paths: tuple[str, ...] = tuple(path for paths in self.env_box_paths for path in paths)
        self.action_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.num_envs, self.action_dim),
            dtype=np.float32,
        )
        self._closed = False
        self._view = None
        self._env_rows: tuple[tuple[int, ...], ...] = ()
        self._last_obs: dict | None = None

    @property
    def device(self) -> str:
        return self.runtime.device

    def auto_masses(self) -> dict[str, float]:
        """PhysX 为 auto compute 刚体算出的质量，用于和 GUI 播放对比。"""
        return dict(self.runtime.auto_masses)

    def reset(self, env_ids=None, *, seed: int | None = None, options=None):
        del seed, options
        indices = as_env_ids(env_ids, self.num_envs)
        if indices is not None:
            indices = [index for index in indices if 0 <= index < self.num_envs]
        if self._last_obs is not None and indices is not None and not indices:
            return self._last_obs, {}
        self.runtime.reset(indices)
        if self.action_adapter is None:
            self.action_adapter = self.action_spec.bind(self.runtime.robots)
        self.action_adapter.reset(indices)
        if self._view is None:
            self._bind_boxes()
        poses = self._read_poses()
        self.reward_tracker.reset(poses, indices)
        self._last_obs = self._observe(poses)
        return self._last_obs, {}

    def step(self, action):
        self._require_action(action)
        if self.action_adapter is None:
            raise RuntimeError("reset before applying configured joint actions")
        self.action_adapter.apply(action)
        physics_dt = float(self.runtime.sim.get_physics_dt())
        hz = getattr(self.cfg, "control_hz", None)
        frames = 1 if hz is None else round(1.0 / (float(hz) * physics_dt))
        if frames < 1 or (hz is not None and abs(frames * physics_dt * float(hz) - 1.0) > 1e-5):
            raise ValueError("control_hz must divide the USD physics frequency")
        self.runtime.step(frames)
        poses = self._read_poses()
        rewards, terminated, timeouts, info = self.reward_tracker.step(poses, frames * physics_dt)
        info["flipped"] = [all(body_up_z(p.quat_wxyz) < self.reward_tracker.cfg.target_up_z for p in ps) for ps in poses]
        reward = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        terminated_tensor = torch.tensor(terminated, dtype=torch.bool, device=self.device)
        truncated = torch.tensor(timeouts, dtype=torch.bool, device=self.device)
        return self._observe(poses), reward, terminated_tensor, truncated, info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._view = None
        self._env_rows = ()
        self.action_adapter = None
        self.runtime.close()

    def _require_action(self, action) -> None:
        array = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
        raw = np.asarray(array, dtype=np.float32)
        if self.num_envs == 1 and raw.shape == (self.action_dim,):
            return
        if raw.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"翻箱动作应为 ({self.num_envs}, {self.action_dim})，收到 {tuple(raw.shape)}"
            )

    def _bind_boxes(self) -> None:
        view = self.runtime.physics_sim_view.create_rigid_body_view(list(self.box_paths))
        view_paths = [str(path) for path in view.prim_paths]
        missing = sorted(set(self.box_paths) - set(view_paths))
        if missing:
            raise RuntimeError(
                f"USD {self.usd_path} 中的快递盒未被 PhysX 建立为刚体: {missing}；"
                f"实际匹配到: {view_paths}"
            )
        order = {path: row for row, path in enumerate(view_paths)}
        self._view = view
        self._env_rows = tuple(tuple(order[path] for path in env_paths) for env_paths in self.env_box_paths)

    def _read_poses(self):
        if self._view is None or len(self._env_rows) != self.num_envs:
            raise RuntimeError("快递盒刚体还没有绑上。先 reset。")
        transforms = _rows(self._view.get_transforms())
        poses = []
        for env_paths, rows in zip(self.env_box_paths, self._env_rows):
            poses.append(
                tuple(pose_from_xyzw(path, transforms[row]) for path, row in zip(env_paths, rows))
            )
        return tuple(poses)

    def _observe(self, poses) -> dict:
        rows = [observation_vector(env_poses) for env_poses in poses]
        state = torch.tensor(rows, dtype=torch.float32).view(self.num_envs, BOX_STATE_DIM)
        policy = {"box_state": state}
        if self.action_adapter is not None:
            policy["joint_state"] = self.action_adapter.observe()
        policy.update(read_cameras(self.runtime, self.camera_config))
        return {"policy": policy}
