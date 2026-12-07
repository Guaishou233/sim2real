"""Teleoperation with the same configurable joint-target boundary used by policies.

SceneRuntime owns scene reconstruction and physics. Teleoperation applies joint
targets and reports measured joints with any configured RGB observations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch

from simulation_rl_infra.envs.scene import PhysicsChoice, RobotSpawnCfg, SceneRuntime, TaskSceneSpec
from simulation_rl_infra.envs.scene.catalog import DEFAULT_SCENE_ASSET_NAME
from simulation_rl_infra.envs.scene.physics_cfg import physics_steps_per_action
from simulation_rl_infra.envs.scene.cameras import install_cameras, read_cameras
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config


@dataclass
class UsdTeleopCfg:
    usd_path: str
    robot_prim_path: str = ""
    task_name: str = "box_flip"
    robot_asset_id: str = ""
    robot: str = ""
    robot_spawn: RobotSpawnCfg | None = None
    robot_spawns: tuple[RobotSpawnCfg, ...] = ()
    num_envs: int = 1
    device: str | None = None
    default_instruction: str = "打开传送带场景 USD 后遥操 Piper"
    line: str = "teleop"
    seed: int | None = None
    action_adapter: dict = field(default_factory=dict)
    cameras: dict = field(default_factory=dict)
    class_type: str = "simulation_rl_infra.envs.usd_teleop_env:UsdTeleopEnv"
    physics_backend: str = "physx"
    physics_parser: str = "physx"
    scene_asset_name: str = DEFAULT_SCENE_ASSET_NAME
    control_hz: float | None = None
    show_deformable_collision: bool = False


class UsdTeleopEnv:
    """Apply per-arm [joint targets..., gripper opening] without changing drive gains."""

    def __init__(self, cfg: UsdTeleopCfg, seed: int | None = None) -> None:
        del seed
        if cfg.show_deformable_collision and cfg.physics_backend != "physx":
            raise ValueError("实时软体碰撞网格需要 PhysX 后端")
        self.cfg = cfg
        spec = TaskSceneSpec(task=cfg.task_name, robot=cfg.robot, usd_path=cfg.usd_path,
                             asset_name=cfg.scene_asset_name,
                             robot_prim_path=cfg.robot_prim_path,
                             physics=PhysicsChoice(cfg.physics_backend, cfg.physics_parser),
                             robot_spawn=cfg.robot_spawn, robot_spawns=cfg.robot_spawns)
        self.runtime = SceneRuntime(spec, num_envs=cfg.num_envs, device=cfg.device)
        install_cameras(self.runtime, cfg.cameras)
        self.usd_path = self.runtime.usd_path
        self.num_envs = self.runtime.num_envs
        self.action_spec = JointActionSpec(
            cfg.action_adapter or default_joint_config(self.runtime.robot_spawns),
            self.runtime.robot_spawns,
        )
        self.arm_joint_names = tuple(list(arm.joints) for arm in self.action_spec.arms)
        self.action_adapter = None
        shape = (self.action_spec.action_dim,) if self.num_envs == 1 else (self.num_envs, self.action_spec.action_dim)
        self.action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=np.float32)
        self.parsed_masses = {}
        self._closed = False
        self._deformable_collision_view = None

    @property
    def device(self):
        return self.runtime.device

    @property
    def scene(self):
        return self.runtime.scene

    @property
    def sim(self):
        return self.runtime.sim

    def reset(self, seed=None, env_ids=None):
        del seed
        self.runtime.reset(env_ids)
        self.parsed_masses = dict(self.runtime.auto_masses)
        if self.action_adapter is None:
            self.action_adapter = self.action_spec.bind(self.runtime.robots)
        self.action_adapter.reset(env_ids)
        if self.cfg.show_deformable_collision and self._deformable_collision_view is None:
            from .scene.deformable_collision_view import DeformableCollisionView

            self._deformable_collision_view = DeformableCollisionView(self.runtime)
        return self._observe(), {}

    def _observe(self):
        if self._deformable_collision_view is not None:
            self._deformable_collision_view.update()
        policy = {"joint_state": self.action_adapter.observe()}
        policy.update(read_cameras(self.runtime, self.cfg.cameras))
        return {"policy": policy}

    def step(self, action):
        if self.action_adapter is None:
            raise RuntimeError("reset before applying joint targets")
        self.action_adapter.apply(action)
        self.runtime.step(physics_steps_per_action(self.runtime.sim.get_physics_dt(), self.cfg.control_hz))
        return (self._observe(), torch.zeros(self.num_envs, device=self.device),
                torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
                torch.zeros(self.num_envs, device=self.device, dtype=torch.bool), {})

    def close(self):
        if not self._closed:
            self._closed = True
            if self._deformable_collision_view is not None:
                self._deformable_collision_view.close()
                self._deformable_collision_view = None
            self.action_adapter = None
            self.runtime.close()
