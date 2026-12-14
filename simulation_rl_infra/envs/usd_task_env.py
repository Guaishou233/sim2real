"""策略脚本和强化学习进入任务场景。

场景由 ``SceneRuntime`` 按 Isaac Lab 标准链路重建（``SimulationContext`` +
``InteractiveScene``），物理场景按 USD 的 ``PhysicsScene`` 对齐。
场景 USD、机器人和物理都来自同一份任务配置；奖励项写在 RL 配置上。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym

from simulation_rl_infra.envs.box_flip_env import BoxFlipEnv
from simulation_rl_infra.envs.scene import resolve_task_scene
from simulation_rl_infra.envs.scene.catalog import DEFAULT_SCENE_ASSET_NAME


@dataclass
class UsdTaskCfg:
    """脚本或 RL 要重建的任务场景。场景内容以 USD 为准。"""

    usd_path: str
    robot_prim_path: str
    task_name: str
    robot_asset_id: str
    line: str
    robot: str = ""
    robot_spawn: Any | None = None
    robot_spawns: Any = ()
    num_envs: int = 1
    env_spacing: float | None = None
    device: str | None = None
    sim: Any | None = None
    default_instruction: str = ""
    seed: int | None = None
    action_adapter: dict = field(default_factory=dict)
    cameras: dict = field(default_factory=dict)
    reward_config: dict = field(default_factory=dict)
    control_hz: float | None = None
    class_type: str = "simulation_rl_infra.envs.usd_task_env:UsdTaskEnv"
    physics_backend: str = "physx"
    physics_parser: str = "physx"
    scene_asset_name: str = DEFAULT_SCENE_ASSET_NAME


def robot_key(robot_asset_id: str) -> str:
    from simulation_rl_infra.robots import get_robot_asset

    return get_robot_asset(robot_asset_id).workspace_name()


def task_cfg_from_rl(cfg) -> UsdTaskCfg:
    """从 RL 配置取出任务和机型，读对应的场景 USD。不使用配置里摆出来的物体。"""
    task = str(getattr(cfg, "task_name", "") or "")
    robot_asset_id = str(getattr(cfg, "robot_asset_id", "") or "")
    if not task or not robot_asset_id:
        raise TypeError("RL 配置必须带 task_name 和 robot_asset_id，才能读取任务场景 USD")
    override = getattr(cfg, "usd_path", None) or getattr(cfg, "scene_usd", None)
    spec = resolve_task_scene(task, usd_path=override or None, robot_asset_id=robot_asset_id)
    num_envs = max(1, int(getattr(cfg, "num_envs", 1) or 1))
    control_hz = getattr(cfg, "control_hz", None)
    return UsdTaskCfg(
        usd_path=spec.usd_path,
        scene_asset_name=spec.asset_name,
        robot_prim_path=spec.robot_prim_path,
        task_name=task,
        robot_asset_id=(spec.robot_spawn.asset_id if spec.robot_spawn else robot_asset_id),
        line="rl",
        robot=spec.robot,
        robot_spawn=spec.robot_spawn,
        robot_spawns=spec.robot_spawns,
        num_envs=num_envs,
        env_spacing=getattr(cfg, "env_spacing", None),
        device=getattr(cfg, "device", None) or spec.physics.device,
        physics_backend=getattr(cfg, "physics_backend", None) or spec.physics.backend,
        physics_parser=getattr(cfg, "physics_parser", None) or spec.physics.parser,
        sim=getattr(cfg, "sim", None),
        default_instruction=str(getattr(cfg, "default_instruction", "") or ""),
        seed=getattr(cfg, "seed", None),
        action_adapter=getattr(cfg, "action_adapter", {}) or {},
        cameras=getattr(cfg, "cameras", {}) or {},
        reward_config=getattr(cfg, "reward_config", {}) or {},
        control_hz=spec.control_hz if control_hz is None else control_hz,
    )


class UsdTaskEnv(gym.Env):
    """读取任务 USD 并播放。脚本和 RL 共用这一次场景进入。"""

    def __init__(self, cfg, render_mode: str | None = None, seed: int | None = None, **kwargs) -> None:
        super().__init__()
        del render_mode, kwargs
        if not isinstance(cfg, UsdTaskCfg):
            cfg = task_cfg_from_rl(cfg)
        if cfg.line not in {"scripted", "rl"}:
            raise TypeError(f"UsdTaskEnv 只用于脚本或 RL，收到 line={cfg.line!r}")
        self.cfg = cfg
        if cfg.line == "scripted" and cfg.task_name in {"pick_place", "lemo_reach", "atom_medicine"}:
            if cfg.task_name == "atom_medicine":
                from simulation_rl_infra.envs.atom_medicine_env import AtomMedicineEnv

                self._env = AtomMedicineEnv(cfg)
            elif cfg.task_name == "lemo_reach":
                from simulation_rl_infra.envs.lemo_reach_env import LemoReachEnv

                self._env = LemoReachEnv(cfg)
            else:
                from simulation_rl_infra.envs.pick_place_env import PickPlaceEnv

                self._env = PickPlaceEnv(cfg)
            self.num_envs = self._env.num_envs
            self.action_space = self._env.action_space
            self.observation_space = self._env.observation_space
            return
        if cfg.task_name != "box_flip":
            raise TypeError(f"任务 {cfg.task_name!r} 不支持 {cfg.line!r} 线路")
        self._env = BoxFlipEnv(cfg, seed=seed if seed is not None else cfg.seed)
        self.num_envs = int(self._env.num_envs)
        state_dim = int(self._env.action_space.shape[-1])
        self.observation_space = gym.spaces.Dict(
            {
                "policy": gym.spaces.Dict(
                    {
                        "box_state": gym.spaces.Box(
                            low=-float("inf"),
                            high=float("inf"),
                            shape=(self.num_envs, 7),
                            dtype=self._env.action_space.dtype,
                        )
                    }
                )
            }
        )
        self.action_space = self._env.action_space
        self.observation_space["policy"]["joint_state"] = gym.spaces.Box(
            low=-float("inf"), high=float("inf"), shape=(self.num_envs, state_dim),
            dtype=self._env.action_space.dtype,
        )
        for name, camera in cfg.cameras.items():
            import numpy as np
            self.observation_space["policy"][name] = gym.spaces.Box(
                low=0, high=255,
                shape=(self.num_envs, int(camera.get("height", 224)), int(camera.get("width", 224)), 3),
                dtype=np.uint8,
            )

    def __getattr__(self, name: str):
        env = self.__dict__.get("_env")
        if env is None:
            raise AttributeError(name)
        return getattr(env, name)

    def reset(self, env_ids=None, *, seed: int | None = None, options=None):
        return self._env.reset(env_ids=env_ids, seed=seed, options=options)

    def step(self, action):
        return self._env.step(action)

    def close(self):
        self._env.close()
