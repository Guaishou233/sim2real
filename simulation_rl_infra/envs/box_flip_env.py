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

from simulation_rl_infra.envs.scene import PhysicsChoice, SceneRuntime, TaskSceneSpec, as_env_ids
from simulation_rl_infra.envs.scene.physics_cfg import physics_steps_per_action
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config
from simulation_rl_infra.envs.scene.cameras import install_cameras, read_cameras
from simulation_rl_infra.tasks.box_flip.reward import FlipRewardCfg, TensorFlipRewardTracker
from simulation_rl_infra.tasks.box_flip.score import (
    box_observations,
    scene_box_paths,
)

BOX_STATE_DIM = 7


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
            asset_name=cfg.scene_asset_name,
            robot=getattr(cfg, "robot", ""),
            usd_path=cfg.usd_path,
            physics=PhysicsChoice(cfg.physics_backend, cfg.physics_parser),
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
        self.reward_tracker = TensorFlipRewardTracker(FlipRewardCfg(**getattr(cfg, "reward_config", {})))
        self.label_trial = None
        self.contacts = None
        if self.reward_tracker.cfg.landing_surface_paths or self.reward_tracker.cfg.target_belt_paths:
            if cfg.physics_backend != "physx":
                raise ValueError("filtered landing-surface contact requires PhysX")
            self.runtime.scene_cfg.stage.spawn.activate_contact_sensors = True
            if self.runtime.deformable_suffixes:
                self.runtime.simulation_cfg.enable_scene_query_support = True
        # 只读一次源 USD，随后把实际盒子名册展开到各环境；不假定盒子数量或编号。
        self.box_suffixes = scene_box_paths("", self.usd_path)
        self.box_body_suffixes = tuple(
            body for box in self.box_suffixes for body in (box, *self.runtime.parcel_supports.get(box, ()))
        )
        self.env_box_paths: tuple[tuple[str, ...], ...] = tuple(
            tuple(f"{root}{suffix}" for suffix in self.box_suffixes) for root in self.runtime.env_roots
        )
        self.box_paths: tuple[str, ...] = tuple(path for paths in self.env_box_paths for path in paths)
        self.action_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.num_envs, self.action_dim),
            dtype=np.float32,
        )
        self._closed = False
        self._boxes = ()
        self._last_obs: dict | None = None

    @property
    def device(self) -> str:
        return self.runtime.device

    def auto_masses(self) -> dict[str, float]:
        """PhysX 为 auto compute 刚体算出的质量，用于和 GUI 播放对比。"""
        return dict(self.runtime.auto_masses)

    def reset(self, env_ids=None, *, seed: int | None = None, options=None):
        line_trial = (options or {}).get("box_line_trial")
        indices = as_env_ids(env_ids, self.num_envs)
        if indices is not None:
            indices = [index for index in indices if 0 <= index < self.num_envs]
        if self._last_obs is not None and indices is not None and not indices:
            return self._last_obs, {}
        self.runtime.reset(indices)
        if self.action_adapter is None:
            self.action_adapter = self.action_spec.bind(self.runtime.robots)
        self.action_adapter.reset(indices)
        if not self._boxes:
            self._bind_boxes()
            if self.reward_tracker.cfg.label_up_min_z is not None:
                from simulation_rl_infra.tasks.box_flip.label_trial import LabelFaceTrial
                self.label_trial = LabelFaceTrial(self)
            if self.reward_tracker.cfg.landing_surface_paths or self.reward_tracker.cfg.target_belt_paths:
                from simulation_rl_infra.tasks.box_flip.contacts import BoxContacts
                self.contacts = BoxContacts(self, self.reward_tracker.cfg.landing_surface_paths)
        info = {}
        if self.label_trial is not None:
            info["placement"] = self.label_trial.reset(seed, line_trial=line_trial)
            poses = self.label_trial.pose(at_spawn=True).unsqueeze(1)
            info["placement"]["center_pose_xyz_xyzw"] = poses[0, 0].tolist()
        else:
            poses = self._read_poses()
        self.reward_tracker.reset(poses, indices)
        self._last_obs = self._observe(poses)
        return self._last_obs, info

    def refill_boxes(self):
        """Start the next parcel at the USD infeed pose while the robot keeps moving."""
        self.runtime.bodies.reset(suffixes=self.box_body_suffixes)
        self.runtime.scene.update(0.0)
        poses = self._read_poses()
        self.reward_tracker.reset(poses)
        self._last_obs = self._observe(poses)
        return self._last_obs

    def step(self, action):
        return self._step(action, render=True)

    def step_board(self, action):
        """Advance every physics substep; the board or video writer requests RGB separately."""
        return self._step(action, render=False)

    def capture_rgb(self):
        return read_cameras(self.runtime, self.camera_config)

    def _step(self, action, *, render):
        if self.action_adapter is None:
            raise RuntimeError("reset before applying configured joint actions")
        self.action_adapter.apply(action)
        physics_dt = float(self.runtime.sim.get_physics_dt())
        hz = getattr(self.cfg, "control_hz", None)
        frames = physics_steps_per_action(physics_dt, hz)
        self.runtime.step(frames, render=render)
        poses = self._read_poses()
        contacts = self.contacts.read() if self.contacts is not None else {}
        if self.label_trial is not None:
            contacts.update(self.label_trial.target_support(poses, self.contacts))
        landed = (contacts["worktop_support"] & ~contacts["robot_contact"]) if contacts else None
        reward, done, timeout, flags = self.reward_tracker.step(
            poses, frames * physics_dt, landed=landed, target_belt_support=contacts.get("target_belt_support"))
        flags.update(contacts)
        if self.label_trial is not None:
            flags["box_center_pose_xyz_xyzw"] = poses
        info = {key: mask.tolist() for key, mask in flags.items()}
        return self._observe(poses, capture_rgb=render), reward, done, timeout, info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.contacts = None
        self._boxes = ()
        self.action_adapter = None
        self.runtime.close()

    def _bind_boxes(self) -> None:
        assets = self.runtime.bodies.assets
        missing = [path for path in self.box_suffixes if path not in assets]
        if missing:
            raise RuntimeError(f"场景 {self.usd_path} 未绑定任务刚体 {missing}")
        self._boxes = self.box_suffixes

    def _read_poses(self):
        if self.label_trial is not None:
            return self.label_trial.pose().unsqueeze(1)
        return torch.stack([self.runtime.bodies.pose(path) for path in self._boxes], dim=1)

    def _observe(self, poses, *, capture_rgb=True) -> dict:
        state = box_observations(poses)
        policy = {"box_state": state}
        if self.action_adapter is not None:
            policy["joint_state"] = self.action_adapter.observe()
        if capture_rgb:
            policy.update(self.capture_rgb())
        return {"policy": policy}
