"""Piper 双臂搬箱：两只腕同时贴在方箱侧面，并且始终同一高度。

路点是 (半开合 a, q2, q3, q4, 左腕 q5, 偏航 s)。
左 joint1 = -a + s，右 joint1 = +a + s。q4 两侧相同，q5 右臂取反，
弯肘时两只腕才是镜像。关节 6 只转腕，让 link6 的侧面朝向箱子。

靠近、下降、抓取和抬起按箱子相对名义位置的平移重算。放到中线前方的那几段
仍用下面的标定角，落点不跟着箱子走。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

_SHIFT = Path(__file__).with_name("arm_shift.py")
_shift_spec = importlib.util.spec_from_file_location("_arm_shift_for_piper_box", _SHIFT)
assert _shift_spec is not None and _shift_spec.loader is not None
_shift_mod = importlib.util.module_from_spec(_shift_spec)
_shift_spec.loader.exec_module(_shift_mod)
_shift_joints = _shift_mod.shift_joints

# 相对机器人根（双臂 USD：左基座 +Y，右基座 −Y）。根在场景里是 (-0.05, 0, 0.08)。
_ROOT = ( -0.05, 0.0, 0.08)
_SHOULDER_Y = {"left": 0.16, "right": -0.16}

# URDF 固定变换：origin xyz、rpy、axis。与 piper_dual.urdf 的 joint1–6 一致。
_CHAIN = (
    ((0.0, 0.0, 0.123), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (1.5708, -0.13586, 3.1416), (0.0, 0.0, 1.0)),
    ((0.28503, 0.0, 0.0), (0.0, 0.0, 2.8377), (0.0, 0.0, 1.0)),
    ((0.27264, 0.0, 0.0), (0.0, 0.0, 0.075129), (0.0, 0.0, 1.0)),
    ((0.076857, 0.00062395, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.035, 0.0, 0.0), (1.5708, 0.0, 1.5708), (0.0, 0.0, 1.0)),
)

# (半开合 a, q2, q3, q4, 左腕 q5, 偏航 s)。
# 箱子在垫台中线。先在外侧上方就位，降到侧面后再收拢；抬、平移、放下都保持两腕同高。
_Goal = tuple[float, float, float, float, float, float]
_FOLLOW = {"approach_xy", "descend", "grasp", "lift"}
# joint1–6，与 piper_dual.urdf 一致。重算时不放开关节 6，朝向仍由 solve_joint6 决定。
_LIMITS = (
    (-2.618, 2.618),
    (0.0, 3.14),
    (-2.9671, 0.0),
    (-1.57, 1.57),
    (-1.57, 1.57),
    (-3.14, 3.14),
)

PHASE_GOALS: dict[str, tuple[_Goal, ...]] = {
    "approach_xy": ((0.0, 1.70, -1.25, -0.30, -0.033, 0.0),),
    "descend": ((0.0, 2.05, -1.15, -0.70, -0.20, 0.0),),
    "grasp": ((0.20, 2.10, -1.15, -0.925, -0.20, 0.0),),
    "lift": ((0.18, 1.76, -1.45, -0.633, -0.333, 0.0),),
    # 沿中线向前，不把两臂往同一侧拧开。
    "place_xy": ((0.112, 2.40, -2.40, -0.30, 0.033, 0.0),),
    # 只降肩，肘和腕保持抬起时的角度，避免一只手臂压在箱沿上停住。
    "lower": ((0.112, 2.74, -2.40, -0.30, 0.033, 0.0),),
    "release": ((0.0, 2.74, -2.40, -0.30, 0.033, 0.0),),
    "done": ((0.0, 2.74, -2.40, -0.30, 0.033, 0.0),),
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


def arm_joints(goal: _Goal, side: str) -> torch.Tensor:
    """一侧的 joint1–5。q5 右臂取反，两腕才镜像。joint6 另算。"""
    a, q2, q3, q4, q5, s = goal
    q1 = (-a if side == "left" else a) + s
    q5s = q5 if side == "left" else -q5
    return torch.tensor([q1, q2, q3, q4, q5s], dtype=torch.float32)


def phase_goals(phase: str) -> tuple[_Goal, ...]:
    if phase not in PHASE_GOALS:
        return PHASE_GOALS["done"]
    return PHASE_GOALS[phase]


def fk_wrist(
    q: torch.Tensor,
    side: str,
    origin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """joint1–6 → 腕部（link6）世界位置和旋转。q 长度 6。"""
    device, dtype = q.device, q.dtype
    base = torch.tensor(_ROOT, device=device, dtype=dtype)
    base = base + torch.tensor((0.0, _SHOULDER_Y[side], 0.0), device=device, dtype=dtype)
    if origin is not None:
        base = base + origin.to(device=device, dtype=dtype)
    rot = torch.eye(3, device=device, dtype=dtype)
    pos = base
    for i, (xyz, rpy, axis) in enumerate(_CHAIN):
        rr, pp, yy = (torch.tensor(v, device=device, dtype=dtype) for v in rpy)
        R = _rz(yy) @ _ry(pp) @ _rx(rr)
        pos = pos + rot @ torch.tensor(xyz, device=device, dtype=dtype)
        rot = rot @ R
        ax = torch.tensor(axis, device=device, dtype=dtype)
        Rj = _raxis(ax, q[i])
        rot = rot @ Rj
    return pos, rot


def solve_joint6(
    q_arm: torch.Tensor,
    side: str,
    box_w: torch.Tensor,
    current_q6: float,
    origin: torch.Tensor | None = None,
) -> float:
    """让 link6 局部 +X 的水平分量指向箱子。分数接近时选离当前角更近的解。"""
    device, dtype = q_arm.device, q_arm.dtype
    qs = torch.linspace(-3.10, 3.10, 63, device=device, dtype=dtype)
    box_w = box_w.to(device=device, dtype=dtype)
    scored: list[tuple[float, float]] = []
    for q6 in qs:
        q = torch.cat([q_arm[:5], q6.reshape(1)])
        pos, rot = fk_wrist(q, side, origin)
        toward = box_w - pos
        toward = torch.stack([toward[0], toward[1], torch.zeros((), device=device, dtype=dtype)])
        n = torch.norm(toward)
        if float(n) < 1e-5:
            continue
        score = float(torch.dot(rot[:, 0], toward / n))
        scored.append((score, float(q6)))
    if not scored:
        return float(current_q6)
    best = max(score for score, _q6 in scored)
    near = [(abs(q6 - current_q6), q6) for score, q6 in scored if score >= best - 0.04]
    near.sort()
    return near[0][1]


def wrist_target(
    phase: str,
    side: str,
    origin: torch.Tensor,
    *,
    which: int = -1,
) -> torch.Tensor:
    """该阶段路点对应的腕部位置（不含 joint6，位置几乎与它无关）。"""
    goals = phase_goals(phase if phase in PHASE_GOALS else "approach_xy")
    goal = goals[which]
    q = torch.cat([arm_joints(goal, side), torch.zeros(1)])
    pos, _rot = fk_wrist(q, side, origin)
    return pos


def shifted_arm(phase: str, goal: _Goal, side: str, delta: torch.Tensor) -> torch.Tensor:
    """该阶段的 joint1–5。抓取段让腕随箱子平移，放置段保持标定角。"""
    q_arm = arm_joints(goal, side).to(device=delta.device, dtype=delta.dtype)
    if phase not in _FOLLOW:
        return q_arm
    q0 = torch.cat([q_arm, torch.zeros(1, device=delta.device, dtype=delta.dtype)])
    limits = torch.tensor(_LIMITS, device=delta.device, dtype=delta.dtype)

    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return fk_wrist(q, side, None)

    solved = _shift_joints(q0, delta, fk, free=(0, 1, 2, 3, 4), limits=limits)
    return solved[:5]
