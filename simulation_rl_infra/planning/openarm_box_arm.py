"""OpenArm 双臂搬箱：两只掌根贴在方箱侧面，并且始终同一高度。

路点是左臂 joint1–7。右臂由安装镜像得到：
qR = (−q1, −q2, −q3, q4, −q5, −q6, −q7)。
这样插值时两只手的高度差保持为 0。接触点是手掌根（openarm_*_hand），
指尖沿世界 +X 朝前，掌侧贴着箱子，而不是把指缝伸进箱面。

靠近、下降、抓取和抬起按箱子相对名义位置的平移重算。放置段仍用标定角。
抓取时肩关节已经贴着限位，侧向只能跟几毫米，前后余量大约两厘米。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

_SHIFT = Path(__file__).with_name("arm_shift.py")
_shift_spec = importlib.util.spec_from_file_location("_arm_shift_for_openarm_box", _SHIFT)
assert _shift_spec is not None and _shift_spec.loader is not None
_shift_mod = importlib.util.module_from_spec(_shift_spec)
_shift_spec.loader.exec_module(_shift_mod)
_shift_joints = _shift_mod.shift_joints

# 肩部安装：相对机器人根。左基座 rpy 绕 X −90°，右基座 +90°。根在场景原点。
_BASE = {
    "left": ((0.0, 0.03, 0.697), (-1.5708, 0.0, 0.0)),
    "right": ((0.0, -0.03, 0.697), (1.5708, 0.0, 0.0)),
}

# URDF 固定变换：origin xyz、rpy、axis。与 openarm v1 双臂 joint1–7 一致。
# 右臂 joint2 的 rpy 和 joint7 的轴与左臂相反。
_CHAIN = {
    "left": (
        ((0.0, 0.0, 0.0625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((-0.0301, 0.0, 0.06), (-1.57079632679, 0.0, 0.0), (-1.0, 0.0, 0.0)),
        ((0.0301, 0.0, 0.06625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0315, 0.15375), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, -0.0315, 0.0955), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0375, 0.0, 0.1205), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((-0.0375, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ),
    "right": (
        ((0.0, 0.0, 0.0625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((-0.0301, 0.0, 0.06), (1.57079632679, 0.0, 0.0), (-1.0, 0.0, 0.0)),
        ((0.0301, 0.0, 0.06625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0315, 0.15375), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, -0.0315, 0.0955), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0375, 0.0, 0.1205), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((-0.0375, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ),
}

# link7 → hand，固定关节，无额外旋转。
_HAND_OFFSET = (0.0, 0.0, 0.1001)
_MIRROR = (-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0)
_LIMITS = {
    "left": (
        (-3.490659, 1.396263),
        (-3.316125, 0.174533),
        (-1.570796, 1.570796),
        (0.0, 2.443461),
        (-1.570796, 1.570796),
        (-0.785398, 0.785398),
        (-1.570796, 1.570796),
    ),
    "right": (
        (-1.396263, 3.490659),
        (-0.174533, 3.316125),
        (-1.570796, 1.570796),
        (0.0, 2.443461),
        (-1.570796, 1.570796),
        (-0.785398, 0.785398),
        (-1.570796, 1.570796),
    ),
}

# 左臂 joint1–7。箱子中心 (0.32, 0, 0.36)，12 cm 方箱坐在加高垫台上。
# 先在外侧上方就位，降到侧面后再收拢；抬、平移、放下都保持两腕同高。
_Goal = tuple[float, float, float, float, float, float, float]
_FOLLOW = {"approach_xy", "descend", "grasp", "lift"}
PHASE_GOALS: dict[str, tuple[_Goal, ...]] = {
    "approach_xy": ((-0.075, -0.018, -0.102, 1.330, -1.471, -0.543, 0.027),),
    "descend": ((-0.222, 0.095, -0.042, 0.705, -1.541, -0.711, -0.073),),
    "grasp": ((-0.222, 0.175, 0.038, 0.705, -1.571, -0.654, -0.073),),
    "lift": ((-0.079, 0.175, 0.161, 1.372, -1.571, -0.493, -0.116),),
    "place_xy": ((-0.427, 0.175, 0.105, 1.030, -1.568, -0.320, -0.140),),
    "lower": ((-0.590, 0.155, 0.051, 0.407, -1.571, -0.203, -0.150),),
    "release": ((-0.507, 0.060, -0.054, 0.650, -1.516, -0.435, -0.238),),
    "done": ((-0.507, 0.060, -0.054, 0.650, -1.516, -0.435, -0.238),),
}


def _rx(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z = torch.zeros((), device=a.device, dtype=a.dtype)
    o = torch.ones((), device=a.device, dtype=a.dtype)
    return torch.stack(
        [
            torch.stack([o, z, z]),
            torch.stack([z, c, -s]),
            torch.stack([z, s, c]),
        ]
    )


def _ry(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z = torch.zeros((), device=a.device, dtype=a.dtype)
    o = torch.ones((), device=a.device, dtype=a.dtype)
    return torch.stack(
        [
            torch.stack([c, z, s]),
            torch.stack([z, o, z]),
            torch.stack([-s, z, c]),
        ]
    )


def _rz(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z = torch.zeros((), device=a.device, dtype=a.dtype)
    o = torch.ones((), device=a.device, dtype=a.dtype)
    return torch.stack(
        [
            torch.stack([c, -s, z]),
            torch.stack([s, c, z]),
            torch.stack([z, z, o]),
        ]
    )


def _rpy(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    return _rz(yaw) @ _ry(pitch) @ _rx(roll)


def _raxis(axis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    x, y, z = axis
    c, s = torch.cos(q), torch.sin(q)
    C = 1.0 - c
    return torch.stack(
        [
            torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s]),
            torch.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s]),
            torch.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C]),
        ]
    )


def joint_limits(side: str) -> torch.Tensor:
    return torch.tensor(_LIMITS[side], dtype=torch.float32)


def clamp_joints(q: torch.Tensor, side: str) -> torch.Tensor:
    lim = joint_limits(side).to(device=q.device, dtype=q.dtype)
    return torch.max(torch.min(q, lim[:, 1]), lim[:, 0])


def phase_goals(phase: str) -> tuple[_Goal, ...]:
    if phase not in PHASE_GOALS:
        return PHASE_GOALS["approach_xy"]
    return PHASE_GOALS[phase]


def arm_joints(goal: _Goal, side: str) -> torch.Tensor:
    """一侧的 joint1–7。右臂取镜像，两只掌根才对称。"""
    q = torch.tensor(goal, dtype=torch.float32)
    if side == "right":
        q = q * torch.tensor(_MIRROR, dtype=torch.float32)
    return clamp_joints(q, side)


def fk_hand(
    q: torch.Tensor,
    side: str,
    origin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """joint1–7 → 手掌根（openarm_*_hand）世界位置和旋转。"""
    device, dtype = q.device, q.dtype
    xyz0, rpy0 = _BASE[side]
    pos = torch.tensor(xyz0, device=device, dtype=dtype)
    rr, pp, yy = (torch.tensor(v, device=device, dtype=dtype) for v in rpy0)
    rot = _rpy(rr, pp, yy)
    if origin is not None:
        pos = pos + origin.to(device=device, dtype=dtype)
    for i, (xyz, rpy, axis) in enumerate(_CHAIN[side]):
        # URDF：平移在父连杆坐标系，再乘关节原点的 rpy，最后绕轴转 q。
        rr, pp, yy = (torch.tensor(v, device=device, dtype=dtype) for v in rpy)
        pos = pos + rot @ torch.tensor(xyz, device=device, dtype=dtype)
        rot = rot @ _rpy(rr, pp, yy)
        ax = torch.tensor(axis, device=device, dtype=dtype)
        rot = rot @ _raxis(ax, q[i])
    pos = pos + rot @ torch.tensor(_HAND_OFFSET, device=device, dtype=dtype)
    return pos, rot


def wrist_target(
    phase: str,
    side: str,
    origin: torch.Tensor,
    *,
    which: int = -1,
) -> torch.Tensor:
    """该阶段路点对应的掌根位置。"""
    goals = phase_goals(phase if phase in PHASE_GOALS else "approach_xy")
    goal = goals[which]
    q = arm_joints(goal, side).to(device=origin.device, dtype=origin.dtype)
    pos, _rot = fk_hand(q, side, origin)
    return pos


def shifted_arm(phase: str, goal: _Goal, side: str, delta: torch.Tensor) -> torch.Tensor:
    """该阶段的 joint1–7。抓取段让掌根随箱子平移，放置段保持标定角。"""
    q0 = arm_joints(goal, side).to(device=delta.device, dtype=delta.dtype)
    if phase not in _FOLLOW:
        return q0
    limits = joint_limits(side).to(device=delta.device, dtype=delta.dtype)

    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return fk_hand(q, side, None)

    return _shift_joints(q0, delta, fk, free=tuple(range(7)), limits=limits)


def home_joint_pos() -> dict[str, float]:
    """开局停在外侧上方，避免手臂落进加高后的垫台。"""
    goal = phase_goals("approach_xy")[0]
    left = arm_joints(goal, "left")
    right = arm_joints(goal, "right")
    out: dict[str, float] = {}
    for i in range(7):
        out[f"openarm_left_joint{i + 1}"] = float(left[i])
        out[f"openarm_right_joint{i + 1}"] = float(right[i])
    return out
