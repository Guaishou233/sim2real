"""OpenArm 右臂拧螺母的关节路点。

指尖竖直朝下，指缝（TCP）先落在螺母网格中心上，再平移到螺栓正上方。
关节 6 从 −0.55 转到 +0.65 时，开口绕螺栓轴转过约 1.4 rad，肘关节不顶到限位。
TCP 高度与 ``objects.py`` 里的 OpenArm 螺母/螺栓摆放一致：

- 螺母网格中心 (0.28, −0.24, 0.25)，悬停 0.30，抬起 0.31
- 螺栓轴 (0.36, −0.16)：对准 0.31，落座 0.285，套入后停在 0.265
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

_BOX = Path(__file__).with_name("openarm_box_arm.py")
_spec = importlib.util.spec_from_file_location("_openarm_box_arm_for_nut", _BOX)
assert _spec is not None and _spec.loader is not None
_box = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_box)
fk_hand = _box.fk_hand
joint_limits = _box.joint_limits

_SHIFT = Path(__file__).with_name("arm_shift.py")
_shift_spec = importlib.util.spec_from_file_location("_arm_shift_for_openarm_nut", _SHIFT)
assert _shift_spec is not None and _shift_spec.loader is not None
_shift_mod = importlib.util.module_from_spec(_shift_spec)
_shift_spec.loader.exec_module(_shift_mod)
_shift_joints = _shift_mod.shift_joints

# 指缝中点（两指连杆原点的平均）沿手局部 +Z 再往前 75 mm 才是指腹。
# 手到 TCP 是 90 mm，指关节原点在手上 15 mm。
TCP_FROM_JAW = 0.075
_TCP = (0.0, 0.0, 0.090)

# 左臂停在外侧高处，避开右爪的螺母和螺栓。
LEFT_PARK = (-0.075, -0.018, -0.102, 1.330, -1.471, -0.543, 0.027)

_Goal = tuple[float, float, float, float, float, float, float]
ARM: dict[str, _Goal] = {
    "approach_xy": (0.4742, 0.6857, -0.6983, 1.2071, 1.0118, -0.5500, -1.2651),
    # 比网格中心高 4 mm，指尖停在托台顶面之上，合爪时不插进托台。
    "descend": (0.4556, 0.5449, -0.6509, 0.9540, 1.0249, -0.5500, -1.0973),
    "grasp": (0.4556, 0.5449, -0.6509, 0.9540, 1.0249, -0.5500, -1.0973),
    "lift": (0.4968, 0.7236, -0.7339, 1.2522, 1.0379, -0.5500, -1.2848),
    "align": (0.8549, 0.2853, -0.8779, 0.6888, 0.9847, -0.5500, -1.2483),
    "seat": (0.8545, 0.1981, -0.8253, 0.4904, 1.0113, -0.5500, -1.1197),
    "engaged": (0.9059, 0.0853, -0.7463, 0.2016, 1.0748, -0.5500, -0.9531),
    # 套入高度上只转关节 6。整条链的中间点也落在螺栓轴上。
    "press": (0.9446, 0.1110, -1.2172, 0.2016, 0.6794, 0.6500, -0.8479),
    "done": (0.9446, 0.1110, -1.2172, 0.2016, 0.6794, 0.6500, -0.8479),
}

# 抓取段随螺母平移。对准、落座和旋入对着螺栓，不跟着螺母走。
_FOLLOW = {"approach_xy", "descend", "grasp", "lift"}

# 落座之后：先沿螺栓轴下降，再在同一高度转腕。相邻点之间的直线插值偏离轴线不超过 2 mm。
PRESS_CHAIN: tuple[_Goal, ...] = (
    ARM["seat"],
    (0.8681, 0.1515, -0.7941, 0.3767, 1.0326, -0.5500, -1.0517),
    ARM["engaged"],
    (0.9148, 0.0938, -0.8701, 0.2016, 0.9856, -0.2500, -1.0269),
    (0.9217, 0.0991, -0.9573, 0.2016, 0.9203, 0.0000, -1.0388),
    (0.9287, 0.1035, -1.0404, 0.2016, 0.8465, 0.2500, -1.0126),
    (0.9379, 0.1083, -1.1443, 0.2016, 0.7595, 0.5000, -0.9352),
    ARM["press"],
)
# 下降用前三段（seat → 0.275 → 0.265），转腕用后面各段。
PRESS_DOWN_SEGMENTS = 2

# 路点对应的指腹位置（相对机器人根）。
TCP_TARGET: dict[str, tuple[float, float, float]] = {
    "approach_xy": (0.28, -0.24, 0.30),
    "descend": (0.28, -0.24, 0.254),
    "grasp": (0.28, -0.24, 0.254),
    "lift": (0.28, -0.24, 0.31),
    "align": (0.36, -0.16, 0.31),
    "seat": (0.36, -0.16, 0.285),
    "engaged": (0.36, -0.16, 0.265),
    "press": (0.36, -0.16, 0.265),
    "done": (0.36, -0.16, 0.265),
}


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def tcp_pose(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """关节 1–7 → 指腹位置、手的旋转。"""
    hand, rot = fk_hand(q, "right")
    tcp = hand + rot @ torch.tensor(_TCP, device=q.device, dtype=q.dtype)
    return tcp, rot


def _opening(goal: _Goal) -> float:
    q = torch.tensor(goal, dtype=torch.float32)
    _tcp, rot = tcp_pose(q)
    axis = rot[:, 1]
    return math.atan2(float(axis[1]), float(axis[0]))


def topdown_yaw() -> float:
    """抓取时 ``top_down_grasp_quat`` 的 yaw。局部 +Y 沿指缝。"""
    return _wrap(_opening(ARM["descend"]) + math.pi / 2.0)


def screw_yaw() -> float:
    """从抓取转到旋入终点，开口绕世界 Z 增加的角度。"""
    return _wrap(_opening(ARM["press"]) - _opening(ARM["descend"]))


def home_joint_pos() -> dict[str, float]:
    """开局：右爪停在螺母正上方，手指张开；左臂抬到外侧。"""
    out: dict[str, float] = {}
    for i, value in enumerate(LEFT_PARK):
        out[f"openarm_left_joint{i + 1}"] = float(value)
    for i, value in enumerate(ARM["approach_xy"]):
        out[f"openarm_right_joint{i + 1}"] = float(value)
    out["openarm_left_finger_joint.*"] = 0.044
    out["openarm_right_finger_joint.*"] = 0.044
    return out


def shifted_arm(name: str, delta: torch.Tensor) -> torch.Tensor:
    """该阶段的关节 1–7。抓取段让指腹随螺母平移，旋入链保持标定角。"""
    key = "descend" if name == "grasp" else name
    q0 = torch.tensor(ARM[key], device=delta.device, dtype=delta.dtype)
    if name not in _FOLLOW:
        return q0
    limits = joint_limits("right").to(device=delta.device, dtype=delta.dtype)
    return _shift_joints(q0, delta, tcp_pose, free=tuple(range(7)), limits=limits)


def within_limits(q: torch.Tensor) -> bool:
    lim = joint_limits("right").to(device=q.device, dtype=q.dtype)
    return bool(torch.all(q >= lim[:, 0] - 1e-4) and torch.all(q <= lim[:, 1] + 1e-4))
