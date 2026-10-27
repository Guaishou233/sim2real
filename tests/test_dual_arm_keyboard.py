"""双手关节键盘状态机（无 Isaac 依赖）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from simulation_rl_infra.policy.dual_arm_keyboard import DualArmKeyState


def test_left_and_right_move_together() -> None:
    keys = DualArmKeyState(sensitivity=0.04)
    keys.on_key("A", True)
    keys.on_key("UP", True)
    left, right, grip_l, grip_r = keys.commands()
    assert float(left[1]) > 0.0
    assert float(right[0]) > 0.0
    assert float(left[0]) == 0.0
    assert float(right[1]) == 0.0
    assert grip_l > 0.0 and grip_r > 0.0
    keys.on_key("A", False)
    keys.on_key("UP", False)
    left, right, _, _ = keys.commands()
    assert float(left[1]) == 0.0
    assert float(right[0]) == 0.0


def test_joint_pairs_and_grippers() -> None:
    keys = DualArmKeyState(sensitivity=0.04)
    pairs = [
        ("D", "left", 1, -1.0),
        ("W", "left", 0, 1.0),
        ("H", "left", 2, -1.0),
        ("U", "left", 3, 1.0),
        ("Q", "left", 4, 1.0),
        ("K", "left", 5, -1.0),
        ("RIGHT", "right", 1, -1.0),
        ("DOWN", "right", 0, -1.0),
        ("PAGE_DOWN", "right", 2, -1.0),
        ("2", "right", 3, -1.0),
        ("NUMPAD_4", "right", 4, 1.0),
        ("KEY_9", "right", 5, -1.0),
    ]
    for name, side, index, sign in pairs:
        state = DualArmKeyState(sensitivity=0.04)
        state.on_key(name, True)
        left, right, _, _ = state.commands()
        rate = left if side == "left" else right
        assert float(rate[index]) * sign > 0.0, name
        state.on_key(name, False)
        left, right, _, _ = state.commands()
        rate = left if side == "left" else right
        assert float(rate[index]) == 0.0

    keys.on_key("L", True)
    keys.on_key("NUMPAD_0", True)
    _, _, grip_l, grip_r = keys.commands()
    assert grip_l < 0.0 and grip_r < 0.0
    keys.on_key("L", True)
    _, _, grip_l, _ = keys.commands()
    assert grip_l < 0.0
    keys.on_key("L", False)
    keys.on_key("L", True)
    _, _, grip_l, _ = keys.commands()
    assert grip_l > 0.0


def test_openarm_seventh_joint_and_semicolon_gripper() -> None:
    keys = DualArmKeyState(sensitivity=0.04, arm_dof=7)
    keys.on_key("O", True)
    keys.on_key("KEY_1", True)
    left, right, grip_l, grip_r = keys.commands()
    assert left.shape == (7,) and right.shape == (7,)
    assert abs(float(left[6]) - 0.04) < 1e-6
    assert abs(float(right[6]) - 0.04) < 1e-6
    assert grip_l > 0.0 and grip_r > 0.0
    keys.on_key("O", False)
    keys.on_key("KEY_1", False)
    keys.on_key("L", True)
    keys.on_key("NUMPAD_3", True)
    keys.on_key("SEMICOLON", True)
    left, right, grip_l, grip_r = keys.commands()
    assert abs(float(left[6]) + 0.04) < 1e-6
    assert abs(float(right[6]) + 0.04) < 1e-6
    assert grip_l < 0.0 and grip_r > 0.0
    keys.on_key("SEMICOLON", False)
    keys.on_key(";", True)
    _, _, grip_l, _ = keys.commands()
    assert grip_l > 0.0
    keys.on_key("0", True)
    _, _, _, grip_r = keys.commands()
    assert grip_r < 0.0


def test_openarm_shoulder_matches_on_both_arms() -> None:
    keys = DualArmKeyState(sensitivity=0.04, arm_dof=7)
    keys.on_key("W", True)
    keys.on_key("UP", True)
    left, right, _, _ = keys.commands()
    assert float(left[0]) < 0.0
    assert float(right[0]) > 0.0
    keys.reset()
    keys.on_key("S", True)
    keys.on_key("DOWN", True)
    left, right, _, _ = keys.commands()
    assert float(left[0]) > 0.0
    assert float(right[0]) < 0.0
    keys.reset()
    keys.on_key("A", True)
    keys.on_key("RIGHT", True)
    left, right, _, _ = keys.commands()
    assert float(left[1]) < 0.0
    assert float(right[1]) > 0.0
    keys.reset()
    keys.on_key("D", True)
    keys.on_key("LEFT", True)
    left, right, _, _ = keys.commands()
    assert float(left[1]) > 0.0
    assert float(right[1]) < 0.0


def test_piper_keeps_l_as_gripper() -> None:
    keys = DualArmKeyState(sensitivity=0.04, arm_dof=6)
    keys.on_key("L", True)
    keys.on_key("O", True)
    left, _, grip_l, _ = keys.commands()
    assert left.shape == (6,)
    assert grip_l < 0.0
    assert float(np.max(np.abs(left))) == 0.0


def test_key_repeat_does_not_stack() -> None:
    keys = DualArmKeyState(sensitivity=0.04)
    keys.on_key("A", True)
    keys.on_key("A", True)
    left, _, _, _ = keys.commands()
    assert abs(float(left[1]) - 0.04) < 1e-6


if __name__ == "__main__":
    test_left_and_right_move_together()
    test_joint_pairs_and_grippers()
    test_openarm_seventh_joint_and_semicolon_gripper()
    test_openarm_shoulder_matches_on_both_arms()
    test_piper_keeps_l_as_gripper()
    test_key_repeat_does_not_stack()
    print("[ok] dual arm keyboard tests")
