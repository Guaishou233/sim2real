"""RLinf Isaac Lab 任务适配基类。

依赖可选：若已安装 rlinf，则继承 IsaaclabBaseEnv；否则提供同名骨架便于单测。
"""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import torch

from simulation_rl_infra.rlinf.utils import quat_wxyz_to_axis_angle

try:
    from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv  # type: ignore
except Exception:  # pragma: no cover

    class IsaaclabBaseEnv:  # type: ignore
        """本地骨架：无 RLinf 时仍可 import / 注册。"""

        def __init__(self, cfg, seed_offset=0, total_num_processes=1, **kwargs):
            self.cfg = cfg
            self.isaaclab_env_id = cfg.init_params.id
            self.num_envs = getattr(cfg.init_params, "num_envs", 1)
            self.task_description = getattr(cfg.init_params, "task_description", "")
            self._make_env_function = lambda: None

        def _wrap_obs(self, obs):
            raise NotImplementedError


class SimRLInfraIsaaclabTaskEnv(IsaaclabBaseEnv):
    """业务任务通用 RLinf 适配：统一 images / wrist_images / states / task_descriptions。"""

    front_cam_key: str = "front_camera"
    wrist_cam_key: str = "wrist_camera"
    camera_height: int = 128
    camera_width: int = 128

    def _make_env_function(self) -> Callable:
        env_id = self.isaaclab_env_id
        num_envs = self.cfg.init_params.num_envs
        h, w = self.camera_height, self.camera_width
        front_key, wrist_key = self.front_cam_key, self.wrist_cam_key

        def make_env_isaaclab():
            import os

            # 集群无 DISPLAY 时避免 GLX 问题
            os.environ.pop("DISPLAY", None)
            from isaaclab.app import AppLauncher

            sim_app = AppLauncher(headless=True, enable_cameras=True).app
            # 确保业务任务已注册
            import simulation_rl_infra  # noqa: F401
            from isaaclab_tasks.utils import load_cfg_from_registry

            isaac_env_cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
            isaac_env_cfg.scene.num_envs = num_envs
            _attach_front_wrist_cameras(isaac_env_cfg, env_id, front_key, wrist_key, h, w)
            # 若存在相机，统一分辨率
            for cam_name in (front_key, wrist_key, "table_cam", "wrist_cam"):
                cam = getattr(isaac_env_cfg.scene, cam_name, None)
                if cam is not None and hasattr(cam, "height"):
                    cam.height = h
                    cam.width = w
            env = gym.make(env_id, cfg=isaac_env_cfg, render_mode="rgb_array").unwrapped
            return env, sim_app

        return make_env_isaaclab

    def _wrap_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        policy = obs["policy"] if "policy" in obs else obs
        instruction = [self.task_description] * self.num_envs

        front = self._get_image(policy, self.front_cam_key, fallbacks=("table_cam", "front_camera"))
        wrist = self._get_image(policy, self.wrist_cam_key, fallbacks=("wrist_cam", "wrist_camera"))
        states = self._build_states(policy)

        return {
            "images": front,
            "wrist_images": wrist,
            "states": states,
            "task_descriptions": instruction,
        }

    def _get_image(self, policy: dict, primary: str, fallbacks: tuple[str, ...]) -> torch.Tensor:
        for key in (primary, *fallbacks):
            if key in policy:
                img = policy[key]
                if img.ndim == 4 and img.shape[-1] in (3, 4):
                    return img[..., :3].permute(0, 3, 1, 2).contiguous()
                return img
        # 相机应已由 _attach_front_wrist_cameras 挂上；此处仅作最后兜底
        return torch.zeros(self.num_envs, 3, self.camera_height, self.camera_width)


def _attach_front_wrist_cameras(cfg, env_id: str, front_key: str, wrist_key: str, h: int, w: int) -> None:
    """为 RLinf 环境挂 front + wrist 相机（去掉长期零图占位依赖）。"""
    if not hasattr(cfg, "scene"):
        return
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    scene = cfg.scene
    is_piper = "Piper" in env_id or "piper" in env_id.lower()
    wrist_body = "left_link6" if is_piper else "openarm_left_hand"
    if getattr(scene, front_key, None) is None:
        setattr(
            scene,
            front_key,
            CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{front_key}",
                update_period=0.0,
                height=h,
                width=w,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=18.0,
                    focus_distance=400.0,
                    horizontal_aperture=20.955,
                    clipping_range=(0.05, 12.0),
                ),
                offset=CameraCfg.OffsetCfg(
                    pos=(1.15, -0.85, 1.05),
                    rot=(0.5, 0.5, -0.5, -0.5),
                    convention="ros",
                ),
            ),
        )
    if getattr(scene, wrist_key, None) is None:
        setattr(
            scene,
            wrist_key,
            CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{wrist_body}/{wrist_key}",
                update_period=0.0,
                height=h,
                width=w,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=12.0,
                    focus_distance=200.0,
                    horizontal_aperture=20.955,
                    clipping_range=(0.02, 4.0),
                ),
                offset=CameraCfg.OffsetCfg(
                    pos=(0.06, 0.0, 0.04),
                    rot=(0.5, -0.5, 0.5, -0.5),
                    convention="ros",
                ),
            ),
        )

    def _build_states(self, policy: dict) -> torch.Tensor:
        if "eef_pos" in policy and "gripper_pos" in policy:
            eef = policy["eef_pos"]
            if eef.shape[-1] >= 7:
                pos, quat = eef[..., :3], eef[..., 3:7]
                grip = policy["gripper_pos"]
                if grip.ndim == 1:
                    grip = grip.unsqueeze(-1)
                return torch.cat([pos, quat_wxyz_to_axis_angle(quat), grip], dim=-1)
        if "joint_pos" in policy:
            return policy["joint_pos"]
        # fallback
        parts = []
        for k in ("object_position", "target_object_position", "actions"):
            if k in policy:
                parts.append(policy[k])
        if parts:
            return torch.cat(parts, dim=-1)
        return torch.zeros(self.num_envs, 7)
