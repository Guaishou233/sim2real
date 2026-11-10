"""RLinf Isaac Lab 任务适配基类。

已安装 rlinf 时继承 IsaaclabBaseEnv；否则保留同名骨架，便于单测和注册检查。
观测对齐当前 RLinf：main_images / wrist_images / states / task_descriptions。
动作保持 7 维末端增量，在 step 里按任务展开。
"""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import torch

from simulation_rl_infra.physics_select import (
    apply_physics_selection,
    physics_choice_from_cfg,
    resolve_physics_selection,
)
from simulation_rl_infra.rlinf.action_interface import (
    control_spec,
    expand_policy_action,
    install_chunk_interface,
)
from simulation_rl_infra.rlinf.utils import quat_xyzw_to_axis_angle

try:
    from rlinf.envs.sim.isaaclab.isaaclab_env import IsaaclabBaseEnv  # type: ignore
except ImportError:
    try:
        from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv  # type: ignore
    except ImportError:

        class IsaaclabBaseEnv:  # type: ignore
            """本地骨架：无 RLinf 时仍可 import / 注册。"""

            def __init__(self, cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None):
                self.cfg = cfg
                self.isaaclab_env_id = cfg.init_params.id
                self.num_envs = num_envs
                self.task_description = getattr(cfg.init_params, "task_description", "")
                self.seed = seed_offset

            def step(self, actions=None, auto_reset=True):
                raise NotImplementedError

            def _wrap_obs(self, obs):
                raise NotImplementedError


class SimRLInfraIsaaclabTaskEnv(IsaaclabBaseEnv):
    """业务任务通用适配：front/wrist 图像、7 维本体状态、任务文本。"""

    front_cam_key: str = "front_camera"
    wrist_cam_key: str = "wrist_camera"
    camera_height: int = 128
    camera_width: int = 128

    def _make_env_function(self) -> Callable:
        self._control = control_spec(self.isaaclab_env_id)
        env_id = self.isaaclab_env_id
        num_envs = self.cfg.init_params.num_envs
        height, width = _camera_size(self.cfg, self.camera_height, self.camera_width)
        spec = self._control
        seed = getattr(self, "seed", 0)
        self.enable_cameras = _flag(self.cfg, "enable_cameras", True)
        enable_cameras = self.enable_cameras
        physics_backend, physics_parser = physics_choice_from_cfg(self.cfg)
        resolve_physics_selection(physics_backend, physics_parser)

        def make_env_isaaclab():
            import argparse
            import os

            os.environ.pop("DISPLAY", None)
            from isaaclab.app import add_launcher_args, launch_simulation

            parser = argparse.ArgumentParser()
            add_launcher_args(parser)
            launch_args = parser.parse_args([])
            launch_args.enable_cameras = enable_cameras
            # 上下文要活过这次返回，否则生成器被回收时会关掉 Kit。
            # Lab 3 在进入 launch_simulation 之后才有 omni.kit。
            launch = launch_simulation(None, launch_args)
            launch.__enter__()
            self._launch = launch
            import omni.kit.app

            sim_app = omni.kit.app.get_app()
            import simulation_rl_infra

            simulation_rl_infra.register_tasks()
            from isaaclab_tasks.utils import load_cfg_from_registry

            isaac_env_cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
            isaac_env_cfg.scene.num_envs = num_envs
            if hasattr(isaac_env_cfg, "seed"):
                isaac_env_cfg.seed = seed
            kind = apply_physics_selection(isaac_env_cfg, physics_backend, physics_parser)
            physics_cfg = isaac_env_cfg.sim.physics
            solver_cfg = getattr(physics_cfg, "solver_cfg", None)
            solver = getattr(solver_cfg, "solver_type", "") if solver_cfg is not None else ""
            print(
                f"[simrl] physics backend={physics_backend} parser={physics_parser} "
                f"selection={kind} cfg={type(physics_cfg).__name__} solver={solver or kind}"
            )
            install_chunk_interface(isaac_env_cfg, spec, height, width, enable_cameras=enable_cameras)
            env = gym.make(env_id, cfg=isaac_env_cfg, render_mode="rgb_array").unwrapped
            return env, sim_app

        return make_env_isaaclab

    def step(self, actions=None, auto_reset=True):
        spec = getattr(self, "_control", None)
        if spec is None:
            spec = control_spec(self.isaaclab_env_id)
            self._control = spec
        return super().step(expand_policy_action(actions, spec), auto_reset=auto_reset)

    def _wrap_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        policy = obs["policy"] if isinstance(obs, dict) and isinstance(obs.get("policy"), dict) else obs
        if not isinstance(policy, dict):
            policy = {}
        instruction = [self.task_description] * self.num_envs
        states = self._build_states(policy)
        wrapped: dict[str, Any] = {"states": states, "task_descriptions": instruction}
        if not getattr(self, "enable_cameras", True):
            return wrapped
        front = self._get_image(policy, self.front_cam_key, fallbacks=("table_cam", "front_camera"))
        wrist = self._get_image(policy, self.wrist_cam_key, fallbacks=("wrist_cam", "wrist_camera"))
        wrapped["main_images"] = front
        wrapped["wrist_images"] = wrist
        wrapped["images"] = front
        return wrapped

    def _get_image(self, policy: dict, primary: str, fallbacks: tuple[str, ...]) -> torch.Tensor:
        for key in (primary, *fallbacks):
            if key in policy:
                image = policy[key]
                if image.ndim == 4 and image.shape[-1] in (3, 4):
                    return image[..., :3].contiguous()
                return image
        return torch.zeros(self.num_envs, self.camera_height, self.camera_width, 3)

    def _build_states(self, policy: dict) -> torch.Tensor:
        if "eef_pos" in policy and "gripper_pos" in policy and "eef_quat" in policy:
            pos = policy["eef_pos"]
            quat = policy["eef_quat"]
            grip = policy["gripper_pos"]
            if grip.ndim == 1:
                grip = grip.unsqueeze(-1)
            elif grip.shape[-1] != 1:
                grip = grip.mean(dim=-1, keepdim=True)
            return torch.cat([pos, quat_xyzw_to_axis_angle(quat), grip], dim=-1)
        if "joint_pos" in policy:
            return policy["joint_pos"]
        parts = [policy[key] for key in ("object_position", "target_object_position", "actions") if key in policy]
        if parts:
            return torch.cat(parts, dim=-1)
        return torch.zeros(self.num_envs, 7)


def _flag(cfg, key: str, default: bool) -> bool:
    value = getattr(cfg, key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _camera_size(cfg, default_h: int, default_w: int) -> tuple[int, int]:
    params = getattr(cfg, "init_params", None)
    block = getattr(params, "front_camera", None) if params is not None else None
    if block is None:
        block = getattr(params, "table_cam", None) if params is not None else None
    if block is None:
        return default_h, default_w
    return int(getattr(block, "height", default_h)), int(getattr(block, "width", default_w))
