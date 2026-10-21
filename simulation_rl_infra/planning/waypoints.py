"""由物体位姿 + ObjectSpec 生成符合几何约束的末端路点。

对齐官方 pick_and_place 遥操：先 XY 对准（高位悬停），再单独做 Z 升降。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from simulation_rl_infra.assets.objects import ObjectSpec


# 相对 env origin 的可达工作空间（几何裁剪）
# 与 apply_table_workspace 白垫台对齐：盒略大于垫台，供接近/悬停；
# OpenArm 垫台约 x∈[0.10,0.82] y∈±0.32；Piper 约 x∈[0.14,0.72] y∈±0.32
# Piper 短臂：远端略内收，避免路点落到物理够不着的桌沿外
_WS_DEFAULT = {
    "x": (0.08, 0.80),
    "y": (-0.34, 0.34),
    # 抬高 Z 上界，避免 lift / place_high 被裁剪压矮
    "z": (0.14, 0.72),
}
_WS_PIPER = {
    "x": (0.12, 0.66),
    "y": (-0.30, 0.30),
    "z": (0.14, 0.62),
}


def workspace_bounds(robot: str = "openarm") -> dict[str, tuple[float, float]]:
    """相对 env origin 的可达盒上下界（与 `_clamp_workspace` 一致）。"""
    return _WS_PIPER if robot == "piper" else _WS_DEFAULT


def _clamp_workspace(p: torch.Tensor, origin: torch.Tensor, *, robot: str = "openarm") -> torch.Tensor:
    """将世界坐标点裁剪到相对 env origin 的可达盒。"""
    ws = workspace_bounds(robot)
    local = p - origin
    local[0] = torch.clamp(local[0], ws["x"][0], ws["x"][1])
    local[1] = torch.clamp(local[1], ws["y"][0], ws["y"][1])
    local[2] = torch.clamp(local[2], ws["z"][0], ws["z"][1])
    return origin + local


@dataclass
class TaskWaypoints:
    left_approach: torch.Tensor
    left_grasp: torch.Tensor
    right_approach: torch.Tensor
    right_grasp: torch.Tensor
    left_lift: torch.Tensor
    right_lift: torch.Tensor
    left_place: torch.Tensor
    right_place: torch.Tensor
    left_hover: torch.Tensor
    right_hover: torch.Tensor
    left_place_high: torch.Tensor
    right_place_high: torch.Tensor
    place_object: torch.Tensor
    grasp_radius: float


def build_waypoints(
    object_pos_w: torch.Tensor,
    origin_w: torch.Tensor,
    spec: ObjectSpec,
    *,
    dual_side_grasp: bool = True,
    robot: str = "openarm",
) -> TaskWaypoints:
    """根据当前物体世界坐标生成路点（允许使用特权态物体位置）。"""
    device = object_pos_w.device
    dtype = object_pos_w.dtype
    obj = object_pos_w

    def offset(off: tuple[float, float, float]) -> torch.Tensor:
        return obj + torch.tensor(off, device=device, dtype=dtype)

    left_g = offset(spec.left_grasp_offset)
    right_g = offset(spec.right_grasp_offset)
    clr = spec.approach_clearance
    hover_z = 0.12 if robot == "piper" else 0.14

    if dual_side_grasp:
        # juyue 双臂：纯侧向接近（勿加 -X，否则易把箱子推向基座）
        # Piper：外侧 + 高位接近，肘越过垫台顶再内收贴面
        side_extra = 0.030 if robot == "piper" else 0.02
        z_up = 0.06 if robot == "piper" else 0.04
        left_a = left_g + torch.tensor([0.01, clr + side_extra, z_up], device=device, dtype=dtype)
        right_a = right_g + torch.tensor([0.01, -(clr + side_extra), z_up], device=device, dtype=dtype)
    else:
        # juyue pick：先 XY 高位悬停，再单独降 Z（顶抓）；Piper 降低悬停避免够不着
        z_off = float(spec.right_grasp_offset[2])
        left_g = obj + torch.tensor([0.0, 0.0, z_off], device=device, dtype=dtype)
        right_g = left_g.clone()
        # Piper 顶抓：悬停略低，短臂才能到盒顶上方
        approach_up = 0.04 if robot == "piper" else 0.06
        left_a = left_g + torch.tensor([0.0, 0.0, clr + approach_up], device=device, dtype=dtype)
        right_a = right_g + torch.tensor([0.0, 0.0, clr + approach_up], device=device, dtype=dtype)

    left_h = left_g.clone()
    right_h = right_g.clone()
    if dual_side_grasp:
        # 侧夹悬停：外侧高位（Piper 抬高越过垫台沿）
        y_hov = 0.045 if robot == "piper" else 0.025
        z_hov = min(hover_z, 0.10 if robot == "piper" else 0.08)
        left_h[1] = float(left_g[1]) + y_hov
        right_h[1] = float(right_g[1]) - y_hov
        left_h[2] = float(left_g[2]) + z_hov
        right_h[2] = float(right_g[2]) + z_hov
    else:
        left_h[2] = float(left_g[2]) + hover_z
        right_h[2] = float(right_g[2]) + hover_z

    lift_z = float(obj[2]) + spec.lift_height
    left_l = left_g.clone()
    right_l = right_g.clone()
    left_l[2] = lift_z
    right_l[2] = lift_z

    place = origin_w + torch.tensor(spec.place_pos, device=device, dtype=dtype)
    left_p = place + torch.tensor(spec.left_grasp_offset, device=device, dtype=dtype)
    right_p = place + torch.tensor(spec.right_grasp_offset, device=device, dtype=dtype)
    if not dual_side_grasp:
        left_p = place.clone()
        right_p = place.clone()
        left_p[2] = place[2] + 0.02
        right_p[2] = place[2] + 0.02
    else:
        left_p[2] = place[2] + abs(spec.left_grasp_offset[2]) + 0.02
        right_p[2] = place[2] + abs(spec.right_grasp_offset[2]) + 0.02

    left_ph = left_p.clone()
    right_ph = right_p.clone()
    if not dual_side_grasp:
        # 小料箱上沿约 0.33 m。盒底要比指缝低一个半高；OpenArm 指缝还在盒心上方 3.5 cm。
        # 再抬 12 cm 越过箱沿，不要抬到 lift（约 0.58 m），否则平移时和姿态任务对打。
        grasp_z = 0.0 if robot == "piper" else abs(float(spec.right_grasp_offset[2]))
        left_ph[2] = float(left_p[2]) + 0.12 + grasp_z
        right_ph[2] = float(right_p[2]) + 0.12 + grasp_z
    else:
        left_ph[2] = max(float(left_p[2]) + 0.10, lift_z)
        right_ph[2] = max(float(right_p[2]) + 0.10, lift_z)

    def clamp(p: torch.Tensor) -> torch.Tensor:
        return _clamp_workspace(p, origin_w, robot=robot)

    return TaskWaypoints(
        left_approach=clamp(left_a),
        left_grasp=clamp(left_g),
        right_approach=clamp(right_a),
        right_grasp=clamp(right_g),
        left_lift=clamp(left_l),
        right_lift=clamp(right_l),
        left_place=clamp(left_p),
        right_place=clamp(right_p),
        left_hover=clamp(left_h),
        right_hover=clamp(right_h),
        left_place_high=clamp(left_ph),
        right_place_high=clamp(right_ph),
        place_object=place,
        grasp_radius=spec.grasp_radius,
    )
