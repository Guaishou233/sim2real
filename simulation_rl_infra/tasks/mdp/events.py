"""任务自己的复位事件。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _spread_offset(
    pose_range: dict[str, tuple[float, float]],
    count: int,
    device: torch.device,
    dtype: torch.dtype,
    min_fraction: float,
) -> torch.Tensor:
    """各轴在对称区间的外侧抽样。min_fraction=0.7 时，偏移至少是半宽的 70%。"""
    offset = torch.zeros(count, 3, device=device, dtype=dtype)
    fraction = min(1.0, max(0.0, float(min_fraction)))
    for axis, key in enumerate(("x", "y", "z")):
        lo, hi = pose_range.get(key, (0.0, 0.0))
        half = 0.5 * (hi - lo)
        if half <= 1e-8:
            offset[:, axis] = 0.5 * (lo + hi)
            continue
        center = 0.5 * (lo + hi)
        floor = fraction * half
        magnitude = floor + torch.rand(count, device=device, dtype=dtype) * (half - floor)
        sign = torch.where(
            torch.rand(count, device=device, dtype=dtype) < 0.5,
            -torch.ones(count, device=device, dtype=dtype),
            torch.ones(count, device=device, dtype=dtype),
        )
        offset[:, axis] = center + sign * magnitude
    return offset


def reset_root_state_spread(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_fraction: float = 0.7,
) -> None:
    """复位平移抽在区间外侧，避免种子落在中心附近、画面上看起来几乎没动。"""
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = slice(None)
    # Lab 3 复位传入 slice，不能对它取 len。数量以索引后的位姿为准。
    root = asset.data.default_root_pose.torch[env_ids].clone()
    count = root.shape[0]
    offset = _spread_offset(pose_range, count, asset.device, root.dtype, min_fraction)
    pos = root[:, 0:3] + env.scene.env_origins[env_ids] + offset
    vel = torch.zeros(count, 6, device=asset.device, dtype=root.dtype)
    for key, index in (("x", 0), ("y", 1), ("z", 2), ("roll", 3), ("pitch", 4), ("yaw", 5)):
        lo, hi = velocity_range.get(key, (0.0, 0.0))
        if hi > lo:
            vel[:, index] = lo + torch.rand(count, device=asset.device, dtype=root.dtype) * (hi - lo)
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, root[:, 3:7]], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)


def reset_nut_with_rest(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    pose_range: dict[str, tuple[float, float]],
    nut_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    rest_cfg: SceneEntityCfg = SceneEntityCfg("nut_rest"),
    min_fraction: float = 0.6,
) -> None:
    """螺母和托台共用一次平移，并且落在区间外侧。托台留在螺母正下方。"""
    nut: RigidObject | Articulation = env.scene[nut_cfg.name]
    rest: RigidObject = env.scene[rest_cfg.name]
    if env_ids is None:
        env_ids = slice(None)
    count = nut.data.default_root_pose.torch[env_ids].shape[0]
    offset = _spread_offset(pose_range, count, nut.device, torch.float32, min_fraction)
    for asset in (nut, rest):
        root = asset.data.default_root_pose.torch[env_ids].clone()
        pos = root[:, 0:3] + env.scene.env_origins[env_ids] + offset.to(dtype=root.dtype)
        pose = torch.cat([pos, root[:, 3:7]], dim=-1)
        vel = torch.zeros(root.shape[0], 6, device=nut.device, dtype=root.dtype)
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
