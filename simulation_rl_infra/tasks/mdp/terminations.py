"""成功 / 失败终止条件。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms

from simulation_rl_infra.sim_tensors import as_torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_placed_at_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    pos_threshold: float = 0.05,
    height_max: float = 0.12,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_w, _ = combine_frame_transforms(
        as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w), command[:, :3]
    )
    near = torch.norm(des_pos_w - object.data.root_pos_w, dim=1) < pos_threshold
    height_ok = object.data.root_pos_w[:, 2] < height_max
    return near & height_ok


def object_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float = 0.08,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object = env.scene[object_cfg.name]
    if hasattr(object.data, "root_pos_w"):
        z = object.data.root_pos_w[:, 2]
    else:
        z = object.data.nodal_pos_w.mean(dim=1)[:, 2]
    return z > minimal_height


def nut_align_success(
    env: ManagerBasedRLEnv,
    right_body: str = "openarm_right_hand",
    distance_threshold: float = 0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    bolt_name: str = "bolt",
    nut_to_bolt_threshold: float = 0.06,
) -> torch.Tensor:
    """对齐 Factory NutThread：螺母轴心贴合螺栓，并旋入约 1.5 牙。"""
    object: RigidObject = env.scene[object_cfg.name]
    nut = object.data.root_pos_w
    try:
        from simulation_rl_infra.assets.objects import (
            BOLT_THREAD_PITCH,
            BOLT_TIP_OFFSET_Z,
            NUT_THREAD_SUCCESS_PITCHES,
            NUT_THREAD_SUCCESS_XY,
        )

        bolt = env.scene[bolt_name]
        bolt_root = bolt.data.root_pos_w
        bolt_tip = bolt_root.clone()
        bolt_tip[:, 2] = bolt_root[:, 2] + BOLT_TIP_OFFSET_Z
        target_z = bolt_tip[:, 2] - NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH
        xy_ok = torch.norm(nut[:, :2] - bolt_tip[:, :2], dim=1) < NUT_THREAD_SUCCESS_XY
        # 螺母不高于目标太多，且已下沉到目标附近（允许略低于目标）
        z_ok = (nut[:, 2] < target_z + 1.5 * BOLT_THREAD_PITCH) & (nut[:, 2] > target_z - 4.0 * BOLT_THREAD_PITCH)
        robot = env.scene["robot"]
        right = _body_pos(robot, right_body)
        ee_ok = torch.norm(right - nut, dim=1) < distance_threshold
        return ee_ok & xy_ok & z_ok
    except Exception:
        robot = env.scene["robot"]
        right = _body_pos(robot, right_body)
        return torch.norm(right - nut, dim=1) < distance_threshold


def object_placed_absolute(
    env: ManagerBasedRLEnv,
    target_x: float = 0.45,
    target_y: float = 0.12,
    xy_threshold: float = 0.12,
    height_max: float = 0.14,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """相对 env origin 的绝对落位成功（双臂 Reach 场景无 object_pose command 时用）。"""
    object: RigidObject = env.scene[object_cfg.name]
    origin = env.scene.env_origins
    pos = object.data.root_pos_w - origin
    xy = torch.stack([pos[:, 0] - target_x, pos[:, 1] - target_y], dim=1)
    near = torch.norm(xy, dim=1) < xy_threshold
    low = object.data.root_pos_w[:, 2] < height_max
    return near & low


def _body_pos(robot, name_substr: str) -> torch.Tensor:
    ids = [i for i, n in enumerate(robot.body_names) if name_substr in n]
    if not ids:
        raise ValueError(f"Body containing {name_substr!r} not found")
    return robot.data.body_pos_w[:, ids[0], :]


def bimanual_box_success(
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
    robot = env.scene["robot"]
    object: RigidObject = env.scene[object_cfg.name]
    obj = as_torch(object.data.root_pos_w)
    origin = env.scene.env_origins
    left = _body_pos(robot, left_body)
    right = _body_pos(robot, right_body)
    dual_grasp = (torch.norm(left - obj, dim=1) < reach_threshold) & (
        torch.norm(right - obj, dim=1) < reach_threshold
    )
    height_ok = obj[:, 2] > target_height
    local = obj - origin
    target_xy = torch.tensor([target_x, target_y], device=obj.device)
    xy_ok = torch.norm(local[:, :2] - target_xy, dim=1) < xy_threshold
    quat = as_torch(object.data.root_quat_w)
    # xyzw：绕竖轴的倾斜只看 x、y 分量。
    x, y = quat[:, 0], quat[:, 1]
    up_z = 1.0 - 2.0 * (x * x + y * y)
    tilt = torch.acos(torch.clamp(up_z, -1.0, 1.0))
    tilt_ok = tilt < max_tilt_rad
    return dual_grasp & height_ok & xy_ok & tilt_ok
