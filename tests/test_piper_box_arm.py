"""Piper 搬箱：两腕贴在垫台中线的方箱两侧，放下时高度保持一致。无 Isaac。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "piper_box_arm", ROOT / "simulation_rl_infra" / "planning" / "piper_box_arm.py"
)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)

arm_joints = _mod.arm_joints
fk_wrist = _mod.fk_wrist
phase_goals = _mod.phase_goals
solve_joint6 = _mod.solve_joint6

# 与 PIPER_LOGISTICS_BOX_SPEC 一致：垫台中线上的 12 cm 方箱。
_BOX = torch.tensor([0.42, 0.0, 0.242])
_HALF = torch.tensor([0.06, 0.06, 0.06])
_ORIGIN = torch.zeros(3)


def _wrists(goal: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    left = fk_wrist(torch.cat([arm_joints(goal, "left"), torch.zeros(1)]), "left", _ORIGIN)[0]
    right = fk_wrist(torch.cat([arm_joints(goal, "right"), torch.zeros(1)]), "right", _ORIGIN)[0]
    return left, right


def test_q5_is_mirrored_so_the_wrists_stay_level() -> None:
    goal = phase_goals("grasp")[-1]
    left = arm_joints(goal, "left")
    right = arm_joints(goal, "right")
    assert float(right[4]) == -float(left[4])
    assert float(right[3]) == float(left[3])
    pos_l, pos_r = _wrists(goal)
    assert abs(float(pos_l[2] - pos_r[2])) < 1e-4
    assert abs(float(pos_l[1] + pos_r[1])) < 1e-3


def test_grasp_wrists_sit_on_the_box_sides() -> None:
    goal = phase_goals("grasp")[-1]
    pos_l, pos_r = _wrists(goal)
    for pos, sign in ((pos_l, 1.0), (pos_r, -1.0)):
        assert abs(float(pos[0]) - 0.42) < 0.03
        assert abs(float(pos[2]) - 0.24) < 0.02
        # 腕在侧面外，不要伸进 12 cm 方箱
        assert sign * float(pos[1]) > 0.06


def test_joint6_turns_the_wrist_face_toward_the_box() -> None:
    goal = phase_goals("grasp")[-1]
    for side, inward in (("left", torch.tensor([0.0, -1.0, 0.0])), ("right", torch.tensor([0.0, 1.0, 0.0]))):
        q_arm = arm_joints(goal, side)
        q6 = solve_joint6(q_arm, side, _BOX, 0.0, _ORIGIN)
        q = torch.cat([q_arm, torch.tensor([q6])])
        _pos, rot = fk_wrist(q, side, _ORIGIN)
        face = rot[:, 0]
        face_h = torch.stack([face[0], face[1], torch.zeros(())])
        face_h = face_h / torch.norm(face_h)
        assert float(torch.dot(face_h, inward)) > 0.85


def test_lift_stays_level_and_place_moves_forward() -> None:
    lift = phase_goals("lift")[-1]
    place = phase_goals("place_xy")[-1]
    lower = phase_goals("lower")[-1]
    pos_l, pos_r = _wrists(lift)
    pos_pl, pos_pr = _wrists(place)
    pos_dl, pos_dr = _wrists(lower)
    mid_lift = 0.5 * (pos_l + pos_r)
    mid_place = 0.5 * (pos_pl + pos_pr)
    mid_down = 0.5 * (pos_dl + pos_dr)
    assert float(mid_lift[2]) > 0.45
    assert abs(float(pos_l[2] - pos_r[2])) < 1e-4
    assert abs(float(pos_dl[2] - pos_dr[2])) < 1e-4
    assert float(mid_place[0] - float(mid_lift[0])) > 0.08
    assert abs(float(mid_place[1])) < 0.02
    assert float(mid_down[2]) < float(mid_lift[2]) - 0.15
    assert abs(float(mid_down[1])) < 0.02


def test_lower_interpolation_does_not_split_the_arms() -> None:
    """放下时两腕高度差保持为 0，不会出现一只先落地。"""
    sequence = [
        phase_goals("lift")[-1],
        phase_goals("place_xy")[-1],
        phase_goals("lower")[-1],
    ]
    for start, end in zip(sequence, sequence[1:]):
        q_l0 = arm_joints(start, "left")
        q_l1 = arm_joints(end, "left")
        q_r0 = arm_joints(start, "right")
        q_r1 = arm_joints(end, "right")
        for u in torch.linspace(0, 1, 12):
            ql = torch.cat([q_l0 + (q_l1 - q_l0) * u, torch.zeros(1)])
            qr = torch.cat([q_r0 + (q_r1 - q_r0) * u, torch.zeros(1)])
            zl = float(fk_wrist(ql, "left", _ORIGIN)[0][2])
            zr = float(fk_wrist(qr, "right", _ORIGIN)[0][2])
            assert abs(zl - zr) < 1e-3


def test_approach_swing_misses_the_box() -> None:
    """靠近之前腕从箱子外侧经过。贴上侧面是 grasp 才做的事。"""
    home = torch.tensor([0.25, 0.55, -0.70, 0.0, 0.45, 0.0])
    goals = [arm_joints(goal, "left") for goal in phase_goals("approach_xy")]
    goals.append(arm_joints(phase_goals("descend")[-1], "left"))
    cur = home[:5].clone()
    half = _HALF + 0.015
    for goal5 in goals:
        for _ in range(80):
            delta = (goal5 - cur).clamp(-0.06, 0.06)
            cur = cur + delta
            q = torch.cat([cur, torch.zeros(1)])
            pos, _rot = fk_wrist(q, "left", _ORIGIN)
            d = torch.abs(pos - _BOX) - half
            assert not bool(torch.all(d <= 0)), pos
            if float(torch.max(torch.abs(goal5 - cur))) < 0.02:
                break
