"""RLinf 适配工具。"""

from __future__ import annotations

import torch


def quat_xyzw_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    """Isaac Lab 3 xyzw 四元数 → 轴角。"""
    q = quaternions / torch.clamp(torch.norm(quaternions, dim=-1, keepdim=True), min=1e-8)
    xyz = q[..., :3]
    w = torch.clamp(q[..., 3], -1.0, 1.0)
    angle = 2.0 * torch.acos(w)
    sin_half = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
    axis = xyz / torch.clamp(sin_half.unsqueeze(-1), min=1e-8)
    return axis * angle.unsqueeze(-1)
