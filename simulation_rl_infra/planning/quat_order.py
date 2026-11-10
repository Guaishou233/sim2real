"""Isaac Lab 3 四元数是 xyzw。本仓库的 IK / 闩锁仍用 wxyz，只在读写仿真数据时换序。"""

from __future__ import annotations

import torch


def xyzw_to_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """(x, y, z, w) → (w, x, y, z)。"""
    return quat[..., [3, 0, 1, 2]]


def wxyz_to_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) → (x, y, z, w)。"""
    return quat[..., [1, 2, 3, 0]]
