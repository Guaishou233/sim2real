"""搬箱和拧螺母：关节路点随物体平移。无 Isaac。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "simulation_rl_infra" / "planning"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, PLAN / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


piper = _load("piper_box_shift", "piper_box_arm.py")
openarm = _load("openarm_box_shift", "openarm_box_arm.py")
piper_nut = _load("piper_nut_shift", "piper_nut_arm.py")
openarm_nut = _load("openarm_nut_shift", "openarm_nut_arm.py")

_ORIGIN = torch.zeros(3)
# 与环境里的复位范围一致。
_PIPER_BOX = ((0.05, 0.03), (-0.05, -0.03), (0.05, -0.03), (-0.05, 0.03))
_OPENARM_BOX = ((0.03, 0.004), (-0.03, -0.004), (0.03, -0.004), (-0.03, 0.004))
_NUT = ((0.025, 0.025), (-0.025, -0.025), (0.025, -0.025), (-0.025, 0.025))


def _piper_wrist(phase, goal, side, delta):
    q5 = piper.shifted_arm(phase, goal, side, delta)
    nominal_box = torch.tensor([0.42, 0.0, 0.242])
    q6 = piper.solve_joint6(q5, side, nominal_box + delta, 0.0, _ORIGIN)
    q = torch.cat([q5, q5.new_tensor([q6])])
    return piper.fk_wrist(q, side, _ORIGIN)


def test_zero_shift_keeps_the_calibrated_joints() -> None:
    delta = torch.zeros(3)
    for phase in ("approach_xy", "grasp", "lift", "place_xy", "lower"):
        goal = piper.phase_goals(phase)[-1]
        oa = openarm.phase_goals(phase)[-1]
        for side in ("left", "right"):
            assert torch.equal(piper.shifted_arm(phase, goal, side, delta), piper.arm_joints(goal, side))
            assert torch.equal(openarm.shifted_arm(phase, oa, side, delta), openarm.arm_joints(oa, side))
    for name, goal in piper_nut.ARM.items():
        q = piper_nut.shifted_arm(name, delta)
        assert torch.equal(q, torch.tensor(goal))
    for name, goal in openarm_nut.ARM.items():
        q = openarm_nut.shifted_arm(name, delta)
        nominal = openarm_nut.ARM["descend"] if name == "grasp" else goal
        assert torch.equal(q, torch.tensor(nominal))


def test_place_and_threading_ignore_the_object_shift() -> None:
    delta = torch.tensor([0.03, -0.02, 0.01])
    for phase in ("place_xy", "lower", "release"):
        goal = piper.phase_goals(phase)[-1]
        oa = openarm.phase_goals(phase)[-1]
        for side in ("left", "right"):
            assert torch.equal(piper.shifted_arm(phase, goal, side, delta), piper.arm_joints(goal, side))
            got = openarm.shifted_arm(phase, oa, side, delta)
            assert torch.equal(got, openarm.arm_joints(oa, side).to(dtype=got.dtype))
    for name in ("align", "seat", "press", "done"):
        assert torch.equal(piper_nut.shifted_arm(name, delta), torch.tensor(piper_nut.ARM[name]))
        assert torch.equal(openarm_nut.shifted_arm(name, delta), torch.tensor(openarm_nut.ARM[name]))


def test_piper_box_wrists_follow_the_box() -> None:
    for dx, dy in _PIPER_BOX:
        delta = torch.tensor([dx, dy, 0.0])
        for phase in ("approach_xy", "descend", "grasp", "lift"):
            goal = piper.phase_goals(phase)[-1]
            zs = []
            for side in ("left", "right"):
                pos0, _rot0 = _piper_wrist(phase, goal, side, torch.zeros(3))
                pos, rot = _piper_wrist(phase, goal, side, delta)
                assert float(torch.linalg.norm(pos - (pos0 + delta))) < 0.004
                zs.append(float(pos[2]))
                if phase == "grasp":
                    face = rot[:, 0]
                    face_h = torch.stack([face[0], face[1], torch.zeros(())])
                    face_h = face_h / torch.linalg.norm(face_h)
                    box = torch.tensor([0.42 + dx, dy, 0.242])
                    toward = box - pos
                    toward = torch.stack([toward[0], toward[1], torch.zeros(())])
                    toward = toward / torch.linalg.norm(toward)
                    assert float(torch.dot(face_h, toward)) > 0.85
                    moved = piper.shifted_arm(phase, goal, side, delta) - piper.arm_joints(goal, side)
                    assert float(torch.max(torch.abs(moved))) > 0.01
            assert abs(zs[0] - zs[1]) < 0.003


def test_openarm_box_palms_follow_the_box() -> None:
    for dx, dy in _OPENARM_BOX:
        delta = torch.tensor([dx, dy, 0.0])
        zs = []
        for phase in ("approach_xy", "descend", "grasp", "lift"):
            goal = openarm.phase_goals(phase)[-1]
            heights = []
            for side in ("left", "right"):
                q0 = openarm.arm_joints(goal, side)
                q = openarm.shifted_arm(phase, goal, side, delta)
                pos0, _r0 = openarm.fk_hand(q0, side, _ORIGIN)
                pos, rot = openarm.fk_hand(q, side, _ORIGIN)
                assert float(torch.linalg.norm(pos - (pos0 + delta))) < 0.004
                assert float(rot[0, 2]) > 0.85
                heights.append(float(pos[2]))
                if phase == "grasp":
                    assert float(torch.max(torch.abs(q - q0))) > 1e-3
            assert abs(heights[0] - heights[1]) < 0.004
            zs.append(heights)
        assert zs


def test_nut_pickup_follows_the_nut_and_threading_stays() -> None:
    for dx, dy in _NUT:
        delta = torch.tensor([dx, dy, 0.0])
        q0 = torch.tensor(piper_nut.ARM["grasp"])
        q = piper_nut.shifted_arm("grasp", delta)
        jaw0, _r0 = piper_nut.jaw_pose(q0)
        jaw, rot = piper_nut.jaw_pose(q)
        assert float(torch.linalg.norm(jaw - (jaw0 + delta))) < 0.003
        assert abs(float(q[3]) - float(q0[3])) < 1e-3
        assert float(rot[2, 2]) < -0.95
        assert float(torch.max(torch.abs(q - q0))) > 0.01

        tcp0, _rot0 = openarm_nut.tcp_pose(torch.tensor(openarm_nut.ARM["descend"]))
        qo = openarm_nut.shifted_arm("descend", delta)
        tcp, orot = openarm_nut.tcp_pose(qo)
        assert float(torch.linalg.norm(tcp - (tcp0 + delta))) < 0.003
        assert float(orot[2, 2]) < -0.9
        assert float(torch.max(torch.abs(qo - torch.tensor(openarm_nut.ARM["descend"])))) > 0.01
