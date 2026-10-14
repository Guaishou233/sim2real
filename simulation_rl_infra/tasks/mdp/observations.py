"""统一 Observation 辅助项。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    object = env.scene[object_cfg.name]
    if hasattr(object.data, "root_pos_w"):
        obj_pos = object.data.root_pos_w[:, :3]
    else:
        obj_pos = object.data.nodal_pos_w.mean(dim=1)
    object_pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, obj_pos)
    return object_pos_b


def ee_pose_w(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    pos = ee_frame.data.target_pos_w[..., 0, :]
    quat = ee_frame.data.target_quat_w[..., 0, :]
    return torch.cat([pos, quat], dim=-1)


def gripper_state(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["openarm_finger_joint.*"]),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    return robot.data.joint_pos[:, robot_cfg.joint_ids]


def language_instruction(env: ManagerBasedRLEnv, default: str = "pick the cube and place it at the target") -> torch.Tensor:
    """占位：返回常量 embedding 长度标记（真实语言由 RLinf task_description 注入）。"""
    # 用 1 维 float 作为 manager obs 占位，避免 string 与 concatenate 冲突
    return torch.ones(env.num_envs, 1, device=env.device)


def image_rgb(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("front_camera")) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    return sensor.data.output["rgb"][..., :3]
