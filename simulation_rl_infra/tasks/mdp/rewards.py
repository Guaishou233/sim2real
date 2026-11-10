"""四类业务任务共享 Reward 项。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

from simulation_rl_infra.sim_tensors import as_torch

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
    des_pos_w, _ = combine_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), command[:, :3]
    )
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
    des_pos_w, _ = combine_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), command[:, :3]
    )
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
    quat = as_torch(object.data.root_quat_w)
    # xyzw：绕竖轴的倾斜只看 x、y 分量。
    x, y = quat[:, 0], quat[:, 1]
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
        obj = as_torch(object.data.root_pos_w)
    else:
        obj = as_torch(object.data.nodal_pos_w).mean(dim=1)
    left = _body_pos(robot, left_body)
    right = _body_pos(robot, right_body)
    left_ok = torch.norm(left - obj, dim=1) < reach_threshold
    right_ok = torch.norm(right - obj, dim=1) < reach_threshold
    return (left_ok & right_ok).float()


def _object_xyz(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg) -> torch.Tensor:
    object = env.scene[object_cfg.name]
    if hasattr(object.data, "root_pos_w"):
        return as_torch(object.data.root_pos_w)[:, :3]
    return as_torch(object.data.nodal_pos_w).mean(dim=1)[:, :3]


def _gripper_opening(env: ManagerBasedRLEnv, joint_names: list[str]) -> torch.Tensor:
    from simulation_rl_infra.tasks.mdp.joints import match_joint_ids

    robot = env.scene["robot"]
    ids = match_joint_ids(list(robot.joint_names), list(joint_names))
    return robot.data.joint_pos[:, ids].abs().mean(dim=-1)


def ee_object_distance_reward(
    env: ManagerBasedRLEnv,
    std: float = 0.1,
    ee_body: str = "openarm_right_hand",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """末端到物体距离奖励（无需 ee_frame 传感器）。"""
    robot = env.scene["robot"]
    ee = _body_pos(robot, ee_body)
    distance = torch.norm(ee - _object_xyz(env, object_cfg), dim=1)
    return 1.0 - torch.tanh(distance / std)


def gripper_closed_near_object(
    env: ManagerBasedRLEnv,
    ee_body: str,
    joint_names: list[str],
    reach_threshold: float = 0.08,
    closed_threshold: float = 0.02,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """主动手靠近物体且夹爪闭合。正动作张开、负动作闭合。"""
    robot = env.scene["robot"]
    near = torch.norm(_body_pos(robot, ee_body) - _object_xyz(env, object_cfg), dim=1) < reach_threshold
    closed = _gripper_opening(env, joint_names) < closed_threshold
    return (near & closed).float()


def dual_ee_distance_reward(
    env: ManagerBasedRLEnv,
    std: float,
    left_body: str,
    right_body: str,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """两只末端到物体的平均距离，连续接近奖励。"""
    robot = env.scene["robot"]
    obj = _object_xyz(env, object_cfg)
    dist = 0.5 * (
        torch.norm(_body_pos(robot, left_body) - obj, dim=1) + torch.norm(_body_pos(robot, right_body) - obj, dim=1)
    )
    return 1.0 - torch.tanh(dist / std)


def dual_gripper_closed_near_object(
    env: ManagerBasedRLEnv,
    left_body: str,
    right_body: str,
    left_joints: list[str],
    right_joints: list[str],
    reach_threshold: float = 0.16,
    closed_threshold: float = 0.02,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    near = dual_grasp_proxy(
        env,
        object_cfg=object_cfg,
        left_body=left_body,
        right_body=right_body,
        reach_threshold=reach_threshold,
    )
    closed = (_gripper_opening(env, left_joints) < closed_threshold) & (
        _gripper_opening(env, right_joints) < closed_threshold
    )
    return near * closed.float()


def object_lift_progress(
    env: ManagerBasedRLEnv,
    rest_height: float,
    target_height: float,
    cap: float = 1.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """从静置高度到目标高度的连续抬升，到顶后不再增加。"""
    z = _object_xyz(env, object_cfg)[:, 2]
    span = max(float(target_height) - float(rest_height), 1.0e-4)
    return torch.clamp((z - rest_height) / span, 0.0, cap)


def object_goal_xy(
    env: ManagerBasedRLEnv,
    std: float,
    goal_x: float,
    goal_y: float,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """抬起之后，物体水平位置靠近目标。"""
    obj = _object_xyz(env, object_cfg)
    local = obj - env.scene.env_origins
    goal = torch.tensor([goal_x, goal_y], device=obj.device, dtype=obj.dtype)
    dist = torch.norm(local[:, :2] - goal, dim=1)
    lifted = obj[:, 2] > minimal_height
    return lifted.float() * (1.0 - torch.tanh(dist / std))


def place_and_release(
    env: ManagerBasedRLEnv,
    goal_x: float,
    goal_y: float,
    xy_threshold: float,
    height_max: float,
    joint_names: list[str],
    open_threshold: float = 0.03,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体落到目标水平范围内、高度回落，且夹爪张开。"""
    obj = _object_xyz(env, object_cfg)
    local = obj - env.scene.env_origins
    goal = torch.tensor([goal_x, goal_y], device=obj.device, dtype=obj.dtype)
    near = torch.norm(local[:, :2] - goal, dim=1) < xy_threshold
    low = obj[:, 2] < height_max
    opened = _gripper_opening(env, joint_names) > open_threshold
    return (near & low & opened).float()


def _bolt_tip_w(env: ManagerBasedRLEnv, bolt_name: str) -> torch.Tensor:
    from simulation_rl_infra.assets.objects import BOLT_TIP_OFFSET_Z

    bolt = env.scene[bolt_name]
    tip = bolt.data.root_pos_w[:, :3].clone()
    tip[:, 2] = tip[:, 2] + BOLT_TIP_OFFSET_Z
    return tip


def nut_xy_alignment(
    env: ManagerBasedRLEnv,
    std: float = 0.02,
    bolt_name: str = "bolt",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    nut = _object_xyz(env, object_cfg)
    tip = _bolt_tip_w(env, bolt_name)
    return 1.0 - torch.tanh(torch.norm(nut[:, :2] - tip[:, :2], dim=1) / std)


def nut_thread_insertion(
    env: ManagerBasedRLEnv,
    xy_gate: float = 0.015,
    bolt_name: str = "bolt",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """水平对准后，螺母从螺栓尖旋入到成功深度。"""
    from simulation_rl_infra.assets.objects import BOLT_THREAD_PITCH, NUT_THREAD_SUCCESS_PITCHES

    nut = _object_xyz(env, object_cfg)
    tip = _bolt_tip_w(env, bolt_name)
    span = max(NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH, 1.0e-4)
    raw = (tip[:, 2] - nut[:, 2]) / span
    aligned = torch.norm(nut[:, :2] - tip[:, :2], dim=1) < xy_gate
    return aligned.float() * torch.clamp(raw, 0.0, 1.5)


def nut_spin_when_seated(
    env: ManagerBasedRLEnv,
    xy_gate: float = 0.012,
    z_window: float = 0.012,
    bolt_name: str = "bolt",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """螺母已经套到螺栓尖附近时，奖励绕竖直轴转动。"""
    nut_asset = env.scene[object_cfg.name]
    nut = _object_xyz(env, object_cfg)
    tip = _bolt_tip_w(env, bolt_name)
    seated = (torch.norm(nut[:, :2] - tip[:, :2], dim=1) < xy_gate) & (torch.abs(nut[:, 2] - tip[:, 2]) < z_window)
    spin = nut_asset.data.root_ang_vel_w[:, 2].abs()
    return seated.float() * torch.clamp(spin / 2.0, 0.0, 1.0)


def pick_place_success_reward(
    env: ManagerBasedRLEnv,
    target_x: float,
    target_y: float,
    xy_threshold: float,
    height_max: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    from simulation_rl_infra.tasks.mdp.terminations import object_placed_absolute

    return object_placed_absolute(
        env,
        target_x=target_x,
        target_y=target_y,
        xy_threshold=xy_threshold,
        height_max=height_max,
        object_cfg=object_cfg,
    ).float()


def bimanual_box_success_reward(
    env: ManagerBasedRLEnv,
    target_height: float = 0.25,
    xy_threshold: float = 0.1,
    max_tilt_rad: float = 0.4,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    left_body: str = "openarm_left_hand",
    right_body: str = "openarm_right_hand",
    reach_threshold: float = 0.15,
    target_x: float = 0.38,
    target_y: float = 0.0,
) -> torch.Tensor:
    from simulation_rl_infra.tasks.mdp.terminations import bimanual_box_success

    return bimanual_box_success(
        env,
        target_height=target_height,
        xy_threshold=xy_threshold,
        max_tilt_rad=max_tilt_rad,
        object_cfg=object_cfg,
        left_body=left_body,
        right_body=right_body,
        reach_threshold=reach_threshold,
        target_x=target_x,
        target_y=target_y,
    ).float()


def soft_lift_success_reward(
    env: ManagerBasedRLEnv,
    minimal_height: float = 0.30,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    from simulation_rl_infra.tasks.mdp.terminations import object_lifted

    return object_lifted(env, minimal_height=minimal_height, object_cfg=object_cfg).float()


def nut_thread_success_reward(
    env: ManagerBasedRLEnv,
    right_body: str = "openarm_right_hand",
    distance_threshold: float = 0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    bolt_name: str = "bolt",
    nut_to_bolt_threshold: float = 0.06,
) -> torch.Tensor:
    from simulation_rl_infra.tasks.mdp.terminations import nut_align_success

    return nut_align_success(
        env,
        right_body=right_body,
        distance_threshold=distance_threshold,
        object_cfg=object_cfg,
        bolt_name=bolt_name,
        nut_to_bolt_threshold=nut_to_bolt_threshold,
    ).float()
