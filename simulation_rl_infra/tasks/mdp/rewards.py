"""四类业务任务共享 Reward 项。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_is_lifted(
    env: ManagerBasedRLEnv, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    object = env.scene[object_cfg.name]
    if hasattr(object.data, "root_pos_w"):
        z = object.data.root_pos_w[:, 2]
    else:
        z = object.data.nodal_pos_w.mean(dim=1)[:, 2]
    return torch.where(z > minimal_height, 1.0, 0.0)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    distance = torch.norm(object.data.root_pos_w - ee_frame.data.target_pos_w[..., 0, :], dim=1)
    return 1.0 - torch.tanh(distance / std)


def object_place_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str = "object_pose",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3])
    distance = torch.norm(des_pos_w - object.data.root_pos_w, dim=1)
    lifted = object.data.root_pos_w[:, 2] > minimal_height
    return lifted.float() * (1.0 - torch.tanh(distance / std))


def release_near_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    pos_threshold: float = 0.05,
    height_threshold: float = 0.08,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    gripper_joint_name: str = "openarm_finger_joint",
) -> torch.Tensor:
    """物体接近目标且夹爪张开时给放置奖励。"""
    robot = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3])
    near = torch.norm(des_pos_w - object.data.root_pos_w, dim=1) < pos_threshold
    low = object.data.root_pos_w[:, 2] < height_threshold
    joint_ids = [i for i, n in enumerate(robot.joint_names) if gripper_joint_name in n]
    if not joint_ids:
        opened = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        grip = robot.data.joint_pos[:, joint_ids].mean(dim=1)
        opened = grip > 0.02
    return (near & low & opened).float()


def _body_pos(robot, name_substr: str) -> torch.Tensor:
    ids = [i for i, n in enumerate(robot.body_names) if name_substr in n]
    if not ids:
        raise ValueError(f"Body containing {name_substr!r} not found in {robot.body_names}")
    return robot.data.body_pos_w[:, ids[0], :]


def bimanual_height_alignment(
    env: ManagerBasedRLEnv,
    left_body: str = "openarm_left_hand",
    right_body: str = "openarm_right_hand",
    std: float = 0.05,
) -> torch.Tensor:
    robot = env.scene["robot"]
    left_z = _body_pos(robot, left_body)[:, 2]
    right_z = _body_pos(robot, right_body)[:, 2]
    return 1.0 - torch.tanh(torch.abs(left_z - right_z) / std)


def box_tilt_penalty(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    max_tilt_rad: float = 0.35,
) -> torch.Tensor:
    object: RigidObject = env.scene[object_cfg.name]
    quat = object.data.root_quat_w
    x, y = quat[:, 1], quat[:, 2]
    up_z = 1.0 - 2.0 * (x * x + y * y)
    tilt = torch.acos(torch.clamp(up_z, -1.0, 1.0))
    return torch.clamp(tilt / max_tilt_rad, 0.0, 2.0)


def dual_grasp_proxy(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    left_body: str = "openarm_left_hand",
    right_body: str = "openarm_right_hand",
    reach_threshold: float = 0.12,
) -> torch.Tensor:
    robot = env.scene["robot"]
    object = env.scene[object_cfg.name]
    if hasattr(object.data, "root_pos_w"):
        obj = object.data.root_pos_w
    else:
        obj = object.data.nodal_pos_w.mean(dim=1)
    left = _body_pos(robot, left_body)
    right = _body_pos(robot, right_body)
    left_ok = torch.norm(left - obj, dim=1) < reach_threshold
    right_ok = torch.norm(right - obj, dim=1) < reach_threshold
    return (left_ok & right_ok).float()


def ee_object_distance_reward(
    env: ManagerBasedRLEnv,
    std: float = 0.1,
    ee_body: str = "openarm_right_hand",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """末端到物体距离奖励（无需 ee_frame 传感器）。"""
    robot = env.scene["robot"]
    object: RigidObject = env.scene[object_cfg.name]
    ee = _body_pos(robot, ee_body)
    distance = torch.norm(ee - object.data.root_pos_w, dim=1)
    return 1.0 - torch.tanh(distance / std)
