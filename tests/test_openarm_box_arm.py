"""OpenArm 搬箱：两掌根贴在加高垫台上的 12 cm 方箱两侧，放下时高度保持一致。无 Isaac。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "openarm_box_arm", ROOT / "simulation_rl_infra" / "planning" / "openarm_box_arm.py"
)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)

arm_joints = _mod.arm_joints
fk_hand = _mod.fk_hand
joint_limits = _mod.joint_limits
phase_goals = _mod.phase_goals

# 与 OPENARM_LOGISTICS_BOX_SPEC 一致：垫台中线上的 12 cm 方箱。
_BOX = torch.tensor([0.32, 0.0, 0.360])
_HALF = torch.tensor([0.06, 0.06, 0.06])
_PLACE = torch.tensor([0.40, 0.0, 0.360])
_ORIGIN = torch.zeros(3)


def _hands(goal: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_l = arm_joints(goal, "left")
    q_r = arm_joints(goal, "right")
    pos_l, rot_l = fk_hand(q_l, "left", _ORIGIN)
    pos_r, rot_r = fk_hand(q_r, "right", _ORIGIN)
    return pos_l, pos_r, rot_l, rot_r


def test_right_arm_is_the_mirror_and_stays_in_limits() -> None:
    for name in ("approach_xy", "grasp", "lift", "place_xy", "lower"):
        goal = phase_goals(name)[-1]
        left = arm_joints(goal, "left")
        right = arm_joints(goal, "right")
        lim_l = joint_limits("left")
        lim_r = joint_limits("right")
        assert bool(torch.all(left >= lim_l[:, 0] - 1e-4))
        assert bool(torch.all(left <= lim_l[:, 1] + 1e-4))
        assert bool(torch.all(right >= lim_r[:, 0] - 1e-4))
        assert bool(torch.all(right <= lim_r[:, 1] + 1e-4))
        pos_l, pos_r, _rot_l, _rot_r = _hands(goal)
        assert abs(float(pos_l[2] - pos_r[2])) < 1e-3
        assert abs(float(pos_l[1] + pos_r[1])) < 1e-3
        assert abs(float(pos_l[0] - pos_r[0])) < 1e-3


def test_grasp_palms_sit_on_the_box_sides() -> None:
    goal = phase_goals("grasp")[-1]
    pos_l, pos_r, rot_l, rot_r = _hands(goal)
    for pos, rot, sign in ((pos_l, rot_l, 1.0), (pos_r, rot_r, -1.0)):
        assert abs(float(pos[0]) - 0.32) < 0.03
        assert abs(float(pos[2]) - 0.36) < 0.02
        # 掌根在侧面外，不要伸进 12 cm 方箱
        assert sign * float(pos[1]) > 0.06
        # 指尖朝前，不指向箱面
        assert float(rot[0, 2]) > 0.9


def test_lift_stays_level_and_place_moves_forward() -> None:
    pos_l, pos_r, _rl, _rr = _hands(phase_goals("lift")[-1])
    pos_pl, pos_pr, _a, _b = _hands(phase_goals("place_xy")[-1])
    pos_dl, pos_dr, _c, _d = _hands(phase_goals("lower")[-1])
    mid_lift = 0.5 * (pos_l + pos_r)
    mid_place = 0.5 * (pos_pl + pos_pr)
    mid_down = 0.5 * (pos_dl + pos_dr)
    assert float(mid_lift[2]) > 0.48
    assert abs(float(pos_l[2] - pos_r[2])) < 1e-3
    assert abs(float(pos_dl[2] - pos_dr[2])) < 1e-3
    assert float(mid_place[0] - float(mid_lift[0])) > 0.06
    assert abs(float(mid_place[1])) < 0.02
    assert abs(float(mid_place[0]) - float(_PLACE[0])) < 0.03
    assert float(mid_down[2]) < float(mid_lift[2]) - 0.12
    assert abs(float(mid_down[1])) < 0.02


def test_lower_interpolation_does_not_split_the_arms() -> None:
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
            zl = float(fk_hand(q_l0 + (q_l1 - q_l0) * u, "left", _ORIGIN)[0][2])
            zr = float(fk_hand(q_r0 + (q_r1 - q_r0) * u, "right", _ORIGIN)[0][2])
            assert abs(zl - zr) < 1e-3


def test_approach_swing_misses_the_box() -> None:
    """靠近之前掌根从箱子外侧经过。贴上侧面是 grasp 才做的事。"""
    goals = [arm_joints(goal, "left") for goal in phase_goals("approach_xy")]
    goals.append(arm_joints(phase_goals("descend")[-1], "left"))
    goals.append(arm_joints(phase_goals("grasp")[-1], "left"))
    # 从外侧上方走到贴箱，插值中途不要钻进箱子。贴上是最后一段的终点。
    half = _HALF + 0.0
    for start, end in zip(goals, goals[1:]):
        for u in torch.linspace(0, 1, 16):
            q = start + (end - start) * u
            pos, _rot = fk_hand(q, "left", _ORIGIN)
            d = torch.abs(pos - _BOX) - half
            assert not bool(torch.all(d <= 0)), pos
