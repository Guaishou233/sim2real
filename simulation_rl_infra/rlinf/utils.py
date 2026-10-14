"""RLinf 适配工具。"""

from __future__ import annotations

import torch


def quat_wxyz_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    """Isaac Lab wxyz quaternion -> axis-angle (与 RLinf stack_cube 对齐)。"""
    # 参考 RLinf quat2axisangle_torch
    q = quaternions / torch.clamp(torch.norm(quaternions, dim=-1, keepdim=True), min=1e-8)
    w = torch.clamp(q[..., 0], -1.0, 1.0)
    xyz = q[..., 1:]
    angle = 2.0 * torch.acos(w)
    sin_half = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
    axis = xyz / torch.clamp(sin_half.unsqueeze(-1), min=1e-8)
    return axis * angle.unsqueeze(-1)
