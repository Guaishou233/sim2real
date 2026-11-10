"""统一 Observation 辅助项。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import subtract_frame_transforms

from simulation_rl_infra.sim_tensors import as_torch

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
        obj_pos = as_torch(object.data.root_pos_w)[:, :3]
    else:
        obj_pos = as_torch(object.data.nodal_pos_w).mean(dim=1)
    object_pos_b, _ = subtract_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), obj_pos
    )
    return object_pos_b


def ee_pose_w(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    pos = as_torch(ee_frame.data.target_pos_w)[..., 0, :]
    quat = as_torch(ee_frame.data.target_quat_w)[..., 0, :]
    return torch.cat([pos, quat], dim=-1)


def gripper_state(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["openarm_finger_joint.*"]),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    return as_torch(robot.data.joint_pos)[:, robot_cfg.joint_ids]


def language_instruction(env: ManagerBasedRLEnv, default: str = "pick the cube and place it at the target") -> torch.Tensor:
    """占位：返回常量 embedding 长度标记（真实语言由 RLinf task_description 注入）。"""
    # 用 1 维 float 作为 manager obs 占位，避免 string 与 concatenate 冲突
    return torch.ones(env.num_envs, 1, device=env.device)


def image_rgb(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("front_camera")) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    return sensor.data.output["rgb"][..., :3]


def _body_world(robot, name_substr: str) -> torch.Tensor:
    ids = [i for i, name in enumerate(robot.body_names) if name_substr in name]
    if not ids:
        raise ValueError(f"Body containing {name_substr!r} not found in {robot.body_names}")
    return as_torch(robot.data.body_pos_w)[:, ids[0], :]


def body_position_in_robot_root(env: ManagerBasedRLEnv, body_name: str) -> torch.Tensor:
    """末端在机器人根坐标系下的位置。"""
    robot = env.scene["robot"]
    pos_b, _ = subtract_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), _body_world(robot, body_name)
    )
    return pos_b


def gripper_joint_pos(env: ManagerBasedRLEnv, joint_names: list[str]) -> torch.Tensor:
    from simulation_rl_infra.tasks.mdp.joints import match_joint_ids

    robot = env.scene["robot"]
    ids = match_joint_ids(list(robot.joint_names), list(joint_names))
    return as_torch(robot.data.joint_pos)[:, ids]


def goal_position_in_robot_root(
    env: ManagerBasedRLEnv, goal_x: float, goal_y: float, goal_z: float
) -> torch.Tensor:
    """环境坐标系下的固定目标点，转到机器人根坐标系。"""
    robot = env.scene["robot"]
    goal_w = env.scene.env_origins.clone()
    goal_w[:, 0] = goal_w[:, 0] + goal_x
    goal_w[:, 1] = goal_w[:, 1] + goal_y
    goal_w[:, 2] = goal_w[:, 2] + goal_z
    pos_b, _ = subtract_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), goal_w
    )
    return pos_b


def object_quat_w(
    env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    return as_torch(env.scene[object_cfg.name].data.root_quat_w)


def bolt_tip_in_robot_root(env: ManagerBasedRLEnv, bolt_name: str = "bolt") -> torch.Tensor:
    from simulation_rl_infra.assets.objects import BOLT_TIP_OFFSET_Z

    robot = env.scene["robot"]
    tip = as_torch(env.scene[bolt_name].data.root_pos_w)[:, :3].clone()
    tip[:, 2] = tip[:, 2] + BOLT_TIP_OFFSET_Z
    pos_b, _ = subtract_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), tip
    )
    return pos_b


def nut_insertion_goal_in_robot_root(env: ManagerBasedRLEnv, bolt_name: str = "bolt") -> torch.Tensor:
    from simulation_rl_infra.assets.objects import (
        BOLT_THREAD_PITCH,
        BOLT_TIP_OFFSET_Z,
        NUT_THREAD_SUCCESS_PITCHES,
    )

    robot = env.scene["robot"]
    goal = as_torch(env.scene[bolt_name].data.root_pos_w)[:, :3].clone()
    goal[:, 2] = goal[:, 2] + BOLT_TIP_OFFSET_Z - NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH
    pos_b, _ = subtract_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), goal
    )
    return pos_b
