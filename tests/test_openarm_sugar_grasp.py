"""OpenArm 顶抓糖盒：夹爪正运动学。合爪到 0 时指腹在盒内；贴短边则只接触侧面。无 Isaac。"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_grip = _load("openarm_gripper", ROOT / "simulation_rl_infra" / "planning" / "openarm_gripper.py")
_ee = _load("ee_ik", ROOT / "simulation_rl_infra" / "planning" / "ee_ik.py")

# SUGAR_BOX_SPEC：竖放后世界 AABB，指缝在盒心上方 3.5 cm。闩锁之后物体一直保持这个相对位姿。
_BOX = (0.045, 0.176, 0.093)
_GRASP_Z = 0.035
_CLOSED = 0.0


def _box_aabb(center=(0.0, 0.0, 0.0)):
    half = tuple(0.5 * s for s in _BOX)
    lo = tuple(center[i] - half[i] for i in range(3))
    hi = tuple(center[i] + half[i] for i in range(3))
    return lo, hi


def _grasp_jaw(center=(0.0, 0.0, 0.0)):
    return (center[0], center[1], center[2] + _GRASP_Z)


def test_sugar_yaw_maps_opening_onto_the_short_edge() -> None:
    """局部 +Y 经 yaw=π/2 后沿世界 +X，与糖盒短边重合；指尖仍朝下。"""
    quat = _ee.top_down_grasp_quat("cpu", yaw=math.pi / 2)
    opening = _ee.quat_apply(quat, torch.tensor([0.0, 1.0, 0.0]))
    across = _ee.quat_apply(quat, torch.tensor([1.0, 0.0, 0.0]))
    tip = _ee.quat_apply(quat, torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(opening, torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(across, torch.tensor([0.0, 1.0, 0.0]), atol=1e-5)
    assert torch.allclose(tip, torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)
    jaw = torch.tensor(_grasp_jaw())
    local = torch.tensor([0.01, 0.02, 0.04])
    got = jaw + _ee.quat_apply(quat, local)
    want = torch.tensor(_grip.sugar_jaw_to_world((0.01, 0.02, 0.04), _grasp_jaw()))
    assert torch.allclose(got, want, atol=1e-5)


def test_closed_fingers_penetrate_while_carrying_the_box() -> None:
    """默认合爪是 0。抓取和放进料箱时物体都锁在这个指缝上，指腹留在盒身里。"""
    for center in ((0.0, 0.0, 0.0), (0.20, 0.0, 0.12)):
        box = _box_aabb(center)
        fingers = _grip.finger_aabbs_sugar(_CLOSED, _grasp_jaw(center))
        assert all(_grip.penetrates(finger, box) for finger in fingers)
        # 短边方向至少吃进半个指腹厚度
        assert all(_grip.overlap_depths(finger, box)[0] > 0.5 * _grip.FINGER_THICKNESS for finger in fingers)


def test_sugar_width_puts_pads_on_the_short_faces() -> None:
    """指关节收到短边宽度时，内侧面贴上 ±X 面，体积留在盒外，上下仍盖住侧面。"""
    q = _grip.sugar_finger_joint(_BOX[0])
    assert abs(_grip.pad_gap(q) - _BOX[0]) < 1e-9
    assert 0.0 < q < _grip.FINGER_JOINT_LIMIT
    box = _box_aabb()
    half_x = 0.5 * _BOX[0]
    fingers = _grip.finger_aabbs_sugar(q, _grasp_jaw())
    assert len(fingers) == 2
    for finger in fingers:
        assert not _grip.penetrates(finger, box)
        # 内侧面贴在短边上：沿 X 的间隙不超过 1 mm，沿 Y/Z 仍与盒身重叠
        gap_x = max(finger[0][0], box[0][0]) - min(finger[1][0], box[1][0])
        # 分开时 gap_x 为负的重叠；贴住时重叠约 0。内侧面到盒面的距离：
        if finger[0][0] >= half_x - 1e-6:
            face_gap = finger[0][0] - half_x
        else:
            face_gap = (-half_x) - finger[1][0]
        assert abs(face_gap) < 1e-6
        depths = _grip.overlap_depths(finger, box)
        assert depths[1] > 0.5 * _grip.FINGER_WIDTH
        assert depths[2] > 0.02
        assert gap_x <= 1e-6
    # 指尖还在盒底之上，不插进台面
    tip_z = _GRASP_Z - _grip.PAD_FROM_JAW
    assert tip_z > -0.5 * _BOX[2]


def test_pick_place_close_command_uses_the_sugar_joint() -> None:
    text = (ROOT / "simulation_rl_infra" / "tasks" / "pick_place" / "openarm_env_cfg.py").read_text()
    assert "sugar_finger_joint" in text


if __name__ == "__main__":
    test_sugar_yaw_maps_opening_onto_the_short_edge()
    test_closed_fingers_penetrate_while_carrying_the_box()
    test_sugar_width_puts_pads_on_the_short_faces()
    test_pick_place_close_command_uses_the_sugar_joint()
    print("[ok] openarm sugar grasp fk")
