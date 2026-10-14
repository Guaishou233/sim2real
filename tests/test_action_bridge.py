"""ActionChunkBridge 单测（无 Isaac 依赖）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation_rl_infra.policy.action_bridge import ActionChunkBridge, BIMANUAL_JOINT_ACTION_DIM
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


if __name__ == "__main__":
    test_roundtrip_left()
    test_right_primary()
    print("[ok] action bridge tests")
