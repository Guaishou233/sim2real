"""ActionChunkBridge 单测（无 Isaac 依赖）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation_rl_infra.policy.action_bridge import (
    ActionChunkBridge,
    BIMANUAL_JOINT_ACTION_DIM,
    HoldJointTeleop,
)
from simulation_rl_infra.protocol.action import ActionChunk


def test_roundtrip_left() -> None:
    bridge = ActionChunkBridge(primary_side="left")
    src = ActionChunk(actions=[0.1, -0.05, 0.02, 0.01, -0.02, 0.03, -1.0])
    joint = bridge.to_joint_position_action(src)
    assert joint.shape == (BIMANUAL_JOINT_ACTION_DIM,)
    assert abs(float(joint[0]) - 0.1) < 1e-5
    assert float(joint[6]) == 0.0
    assert float(joint[-2]) < 0.0
    back = bridge.from_joint_position_action(joint)
    assert abs(float(back.actions[0, 0]) - 0.1) < 1e-5
    assert float(back.actions[0, -1]) < 0.0


def test_right_primary() -> None:
    bridge = ActionChunkBridge(primary_side="right")
    joint = bridge.to_joint_position_action(ActionChunk(actions=[0.2, 0, 0, 0, 0, 0, 1.0]))
    assert abs(float(joint[6]) - 0.2) < 1e-5
    assert float(joint[0]) == 0.0
    assert float(joint[-1]) > 0.0


def test_hold_keeps_moving_while_key_is_down() -> None:
    tele = HoldJointTeleop(arm_dof=6, primary_side="left")
    zeros = np.zeros(6, dtype=np.float32)
    tele.reset(zeros, zeros, zeros, zeros)
    held = np.array([0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    first = tele.step(held)
    second = tele.step(held)
    assert first.shape == (14,)
    assert second[0] > first[0] > 0.0
    released = tele.step(np.zeros(7, dtype=np.float32))
    assert abs(float(released[0] - second[0])) < 1e-6
    assert float(released[6]) == 0.0


def test_openarm_gripper_stays_off_the_right_arm() -> None:
    tele = HoldJointTeleop(arm_dof=7, primary_side="left")
    zeros = np.zeros(7, dtype=np.float32)
    tele.reset(zeros, zeros, zeros, zeros)
    closed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    action = tele.step(closed)
    assert action.shape == (16,)
    assert float(action[12]) == 0.0
    assert float(action[13]) == 0.0
    assert float(action[14]) < 0.0
    assert float(action[15]) > 0.0


def test_openarm_seventh_joint_integrates() -> None:
    tele = HoldJointTeleop(arm_dof=7, primary_side="left")
    zeros = np.zeros(7, dtype=np.float32)
    tele.reset(zeros, zeros, zeros, zeros)
    left = np.zeros(7, dtype=np.float32)
    right = np.zeros(7, dtype=np.float32)
    left[6] = 0.04
    right[6] = -0.04
    action = tele.step_bimanual(left, right, 1.0, 1.0)
    assert action.shape == (16,)
    assert float(action[6]) > 0.0
    assert float(action[13]) < 0.0
    assert float(action[0]) == 0.0
    assert float(action[7]) == 0.0
    held = tele.step_bimanual(left, right, 1.0, 1.0)
    assert float(held[6]) > float(action[6])
    assert float(held[13]) < float(action[13])
    stopped = tele.step_bimanual(zeros, zeros, 1.0, 1.0)
    assert abs(float(stopped[6] - held[6])) < 1e-6
    assert abs(float(stopped[13] - held[13])) < 1e-6


def test_both_arms_integrate_together() -> None:
    tele = HoldJointTeleop(arm_dof=6, primary_side="left")
    zeros = np.zeros(6, dtype=np.float32)
    tele.reset(zeros, zeros, zeros, zeros)
    left = np.array([0.04, 0, 0, 0, 0, 0], dtype=np.float32)
    right = np.array([0, 0.04, 0, 0, 0, 0], dtype=np.float32)
    action = tele.step_bimanual(left, right, 1.0, -1.0)
    assert action.shape == (14,)
    assert float(action[0]) > 0.0
    assert float(action[7]) > 0.0
    assert float(action[6]) == 0.0
    assert float(action[-2]) > 0.0
    assert float(action[-1]) < 0.0
    held = tele.step_bimanual(left, right, 1.0, -1.0)
    assert float(held[0]) > float(action[0])
    assert float(held[7]) > float(action[7])
    stopped = tele.step_bimanual(zeros, zeros, 1.0, -1.0)
    assert abs(float(stopped[0] - held[0])) < 1e-6
    assert abs(float(stopped[7] - held[7])) < 1e-6


if __name__ == "__main__":
    test_roundtrip_left()
    test_right_primary()
    test_hold_keeps_moving_while_key_is_down()
    test_openarm_gripper_stays_off_the_right_arm()
    test_openarm_seventh_joint_integrates()
    test_both_arms_integrate_together()
    print("[ok] action bridge tests")
