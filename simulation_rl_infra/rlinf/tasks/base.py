"""RLinf Isaac Lab 任务适配基类。

已安装 rlinf 时继承 IsaaclabBaseEnv；否则保留同名骨架，便于单测和注册检查。
观测对齐当前 RLinf：main_images / wrist_images / states / task_descriptions。
动作直接交给环境的 JointActionAdapter，维度与单位来自关节动作配置。
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from simulation_rl_infra.physics_select import (
    apply_physics_selection,
    physics_choice_from_cfg,
    resolve_physics_selection,
<<<<<<< HEAD
=======
)
from simulation_rl_infra.rlinf.action_interface import (
    control_spec,
    expand_policy_action,
    install_chunk_interface,
>>>>>>> 575071c (修复openarm的urdf补上夹爪的质量和惯量。多后端接通rsl库)
)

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
    """业务任务适配：图像、可变维度本体状态、任务文本及关节动作。"""

    front_cam_key: str = "front_camera"
    wrist_cam_key: str = "wrist_camera"
    camera_height: int = 128
    camera_width: int = 128

    def _make_env_function(self) -> Callable:
        env_id = self.isaaclab_env_id
        num_envs = self.cfg.init_params.num_envs
        height, width = _camera_size(self.cfg, self.camera_height, self.camera_width)
        seed = getattr(self, "seed", 0)
        self.enable_cameras = _flag(self.cfg, "enable_cameras", True)
        enable_cameras = self.enable_cameras
<<<<<<< HEAD
        show_viewport = _flag(self.cfg, "show_viewport", False)
        physics_backend, physics_parser = physics_choice_from_cfg(self.cfg)
        resolve_physics_selection(physics_backend, physics_parser)
        from omegaconf import OmegaConf
        task_options = {}
        for key in ("action_adapter", "cameras", "reward_config", "control_hz", "robot_asset_id"):
            value = self.cfg.init_params.get(key)
            if value is not None:
                task_options[key] = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
        if task_options.get("cameras") and not enable_cameras:
            raise ValueError("configured camera observations require enable_cameras=true")
        if "reward_config" in task_options:
            task_options["reward_config"]["max_episode_steps"] = int(self.cfg.max_episode_steps)
=======
        physics_backend, physics_parser = physics_choice_from_cfg(self.cfg)
        resolve_physics_selection(physics_backend, physics_parser)
>>>>>>> 575071c (修复openarm的urdf补上夹爪的质量和惯量。多后端接通rsl库)

        def make_env_isaaclab():
            import argparse
            import os

            if show_viewport:
                if os.environ.get("HEADLESS") == "1":
                    os.environ["HEADLESS"] = "0"
                if not os.environ.get("DISPLAY"):
                    print(
                        "[simrl] 当前进程没有 DISPLAY，Kit 窗口不会出现。请在本机图形桌面的终端里启动。",
                        flush=True,
                    )
                else:
                    print("[simrl] 打开 Kit 视口。环境步进时画面会刷新，策略更新时会停住。", flush=True)
            else:
                os.environ.pop("DISPLAY", None)
            from simulation_rl_infra.rlinf.isaac_process import ensure_isaaclab_core
            ensure_isaaclab_core()
            from isaaclab.app import add_launcher_args, launch_simulation

            parser = argparse.ArgumentParser()
            add_launcher_args(parser)
            launch_args = parser.parse_args([])
            launch_args.enable_cameras = enable_cameras
            if show_viewport:
                launch_args.visualizer = ["kit"]
            # 上下文要活过这次返回，否则生成器被回收时会关掉 Kit。
            # Lab 3 在进入 launch_simulation 之后才有 omni.kit。
            launch = launch_simulation(None, launch_args)
            launch.__enter__()
            self._launch = launch
            import omni.kit.app

            sim_app = omni.kit.app.get_app()
            import simulation_rl_infra

            simulation_rl_infra.register_tasks()
            from simulation_rl_infra.envs import load_rl_cfg, make_rl_env

            isaac_env_cfg = load_rl_cfg(env_id)
            for key, value in task_options.items():
                setattr(isaac_env_cfg, key, value)
            if hasattr(isaac_env_cfg, "scene"):
                isaac_env_cfg.scene.num_envs = num_envs
            if hasattr(isaac_env_cfg, "num_envs"):
                isaac_env_cfg.num_envs = num_envs
            if hasattr(isaac_env_cfg, "seed"):
                isaac_env_cfg.seed = seed
<<<<<<< HEAD
            if hasattr(isaac_env_cfg, "sim"):
                if isaac_env_cfg.sim is None:
                    from simulation_rl_infra.envs.scene import (
                        build_simulation_cfg,
                        read_scene,
                        resolve_task_scene,
                    )
                    from simulation_rl_infra.envs.usd_task_env import robot_key

                    spec = resolve_task_scene(
                        str(isaac_env_cfg.task_name), robot_key(str(isaac_env_cfg.robot_asset_id))
                    )
                    device = getattr(isaac_env_cfg, "device", None) or "cuda:0"
                    isaac_env_cfg.sim = build_simulation_cfg(read_scene(spec.usd_path).physics, device=device)
                kind = apply_physics_selection(isaac_env_cfg, physics_backend, physics_parser)
                physics_cfg = isaac_env_cfg.sim.physics
                solver_cfg = getattr(physics_cfg, "solver_cfg", None)
                solver = getattr(solver_cfg, "solver_type", "") if solver_cfg is not None else ""
                print(
                    f"[simrl] physics backend={physics_backend} parser={physics_parser} "
                    f"selection={kind} cfg={type(physics_cfg).__name__} solver={solver or kind}"
                )
            else:
                print(
                    f"[simrl] physics backend={physics_backend} parser={physics_parser} "
                    "场景物理使用任务 USD 里的 PhysicsScene"
                )
            env = make_rl_env(env_id, isaac_env_cfg, render_mode="rgb_array")
=======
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
>>>>>>> 575071c (修复openarm的urdf补上夹爪的质量和惯量。多后端接通rsl库)
            return env, sim_app

        return make_env_isaaclab

    def step(self, actions=None, auto_reset=True):
        # Isaac Lab may return termination tensors on CPU, while RLinf keeps
        # elapsed_steps and metrics on the simulator device.  Keep this
        # adapter's step implementation here so the fix remains in the
        # project checkout instead of depending on an ignored third_party
        # patch.
        obs, step_reward, terminations, truncations, infos = self.env.step(actions)
        device = self.device
        step_reward = step_reward.to(device)
        terminations = terminations.to(device)
        truncations = truncations.to(device)
        obs = self._wrap_obs(obs)

        self._elapsed_steps += 1
        truncations = (self.elapsed_steps >= self.cfg.max_episode_steps) | truncations
        dones = terminations | truncations

        infos = self._record_metrics(step_reward, terminations, infos)
        if self.ignore_terminations:
            infos["episode"]["success_at_end"] = torch.as_tensor(infos.get("success", terminations), device=device)
            terminations[:] = False

        if dones.any() and auto_reset and self.auto_reset:
            obs, infos = self._handle_auto_reset(dones, obs, infos)

        return obs, step_reward, terminations, truncations, infos

    def _record_metrics(self, step_reward, terminations, infos):
        if "success" not in infos:
            return super()._record_metrics(step_reward, terminations, infos)
        success = torch.as_tensor(infos["success"], device=self.device, dtype=torch.bool)
        failure = torch.as_tensor(infos["fallen"], device=self.device, dtype=torch.bool)
        self.returns += step_reward
        self.success_once |= success
        self.fail_once |= failure
        infos["episode"] = {
            "success_once": self.success_once.clone(),
            "success_at_end": self.success_once.clone(),
            "return": self.returns.clone(),
            "episode_len": self.elapsed_steps.clone(),
            "reward": self.returns / self.elapsed_steps.clamp_min(1),
            "failure_at_end": self.fail_once.clone(),
        }
        return infos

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
        if "joint_state" not in policy:
            raise ValueError("policy observation must contain measured joint_state")
        return policy["joint_state"]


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
