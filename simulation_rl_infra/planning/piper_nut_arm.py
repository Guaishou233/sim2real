"""Piper 左臂拧螺母的关节路点。

指尖竖直朝下，指缝先落在螺母上，再平移到螺栓正上方。关节 4 固定在 π/2，
用来保持这个朝向。抓取和抬起可以随螺母平移重算；对准、落座和旋入对着螺栓，不跟着螺母走。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

_BOX = Path(__file__).with_name("piper_box_arm.py")
_box_spec = importlib.util.spec_from_file_location("_piper_box_arm_for_nut", _BOX)
assert _box_spec is not None and _box_spec.loader is not None
_box = importlib.util.module_from_spec(_box_spec)
_box_spec.loader.exec_module(_box)
fk_wrist = _box.fk_wrist

_SHIFT = Path(__file__).with_name("arm_shift.py")
_shift_spec = importlib.util.spec_from_file_location("_arm_shift_for_piper_nut", _SHIFT)
assert _shift_spec is not None and _shift_spec.loader is not None
_shift = importlib.util.module_from_spec(_shift_spec)
_shift_spec.loader.exec_module(_shift)
_shift_joints = _shift.shift_joints

# link7/link8 的关节原点在 link6 局部 +Z 上 135.03 mm，两指在这里分开。
_JAW_OFFSET = (0.0, 0.0, 0.13503)
# 关节 4 的标定值是 1.570，URDF 写成 1.57。上限留出这点余量，避免重算时把腕压离竖直朝下。
_LIMITS = (
    (-2.618, 2.618),
    (0.0, 3.14),
    (-2.9671, 0.0),
    (-1.58, 1.58),
    (-1.57, 1.57),
    (-3.14, 3.14),
)
# 关节 4 不参与平移，尖轴保持朝下。
_FREE = (0, 1, 2, 4, 5)
_FOLLOW = {"approach_xy", "descend", "grasp", "lift"}

# 左臂关节 1–6。seat 停在螺栓顶端。press 只把关节 6 从 seat 转到旋入角。
ARM: dict[str, tuple[float, float, float, float, float, float]] = {
    "approach_xy": (-0.292, 1.484, -1.622, 1.570, -0.044, 1.284),
    "descend": (-0.269, 1.542, -1.486, 1.570, 0.000, 1.302),
    "grasp": (-0.269, 1.542, -1.486, 1.570, 0.000, 1.302),
    "lift": (-0.286, 1.503, -1.609, 1.570, -0.034, 1.288),
    "align": (-0.061, 1.634, -1.756, 1.570, -0.008, 1.511),
    "seat": (-0.058, 1.632, -1.755, 1.570, -0.003, 1.513),
    "press": (-0.058, 1.632, -1.755, 1.570, -0.001, 0.113),
    "done": (-0.058, 1.632, -1.755, 1.570, -0.001, 0.113),
}


def jaw_pose(
    q: torch.Tensor,
    origin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """关节 1–6 → 两指原点的中点，以及 link6 的旋转。"""
    pos, rot = fk_wrist(q, "left", origin)
    jaw = pos + rot @ torch.tensor(_JAW_OFFSET, device=q.device, dtype=q.dtype)
    return jaw, rot


def shifted_arm(name: str, delta: torch.Tensor) -> torch.Tensor:
    """该阶段的关节 1–6。抓取段随 delta 平移指缝，旋入段保持标定角。"""
    q0 = torch.tensor(ARM[name], device=delta.device, dtype=delta.dtype)
    if name not in _FOLLOW:
        return q0
    limits = torch.tensor(_LIMITS, device=delta.device, dtype=delta.dtype)

    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return jaw_pose(q)

    return _shift_joints(q0, delta, fk, free=_FREE, limits=limits)
