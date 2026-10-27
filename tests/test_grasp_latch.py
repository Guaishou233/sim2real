"""软体袋子遥操闩锁（无 Isaac 依赖）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation_rl_infra.policy.grasp_latch import DeformableGraspLatch

_LOW = np.array([-0.05, -0.05, -0.05])
_HIGH = np.array([0.05, 0.05, 0.05])


def _bag() -> np.ndarray:
    return np.array(
        [
            [0.0, -0.02, 0.0],
            [0.0, -0.02, 0.01],
            [0.0, 0.0, 0.04],
            [0.0, 0.02, 0.0],
            [0.0, 0.02, 0.01],
        ],
        dtype=np.float64,
    )


def test_gripped_nodes_follow_one_hand_and_the_middle_stays() -> None:
    latch = DeformableGraspLatch(grip_radius=0.025, min_nodes=1)
    nodes = _bag()
    left = np.array([0.0, -0.02, 0.0])
    right = np.array([0.3, 0.0, 0.0])
    out = latch.update_nodes(nodes, left, right, True, False, _LOW, _HIGH)
    assert out is not None
    raised = left + np.array([0.0, 0.0, 0.1])
    out = latch.update_nodes(nodes, raised, right, True, False, _LOW, _HIGH)
    assert np.allclose(out[0], nodes[0] + np.array([0.0, 0.0, 0.1]))
    assert np.allclose(out[1], nodes[1] + np.array([0.0, 0.0, 0.1]))
    assert np.allclose(out[2], nodes[2])
    assert np.allclose(out[3], nodes[3])


def test_each_hand_carries_its_own_nodes_when_hands_separate() -> None:
    latch = DeformableGraspLatch(grip_radius=0.025, min_nodes=1)
    nodes = _bag()
    left = np.array([0.0, -0.02, 0.0])
    right = np.array([0.0, 0.02, 0.0])
    latch.update_nodes(nodes, left, right, True, True, _LOW, _HIGH)
    assert latch.sides == {"left", "right"}
    left2 = left + np.array([0.0, -0.05, 0.1])
    right2 = right + np.array([0.0, 0.05, 0.0])
    out = latch.update_nodes(nodes, left2, right2, True, True, _LOW, _HIGH)
    assert np.allclose(out[0], nodes[0] + (left2 - left))
    assert np.allclose(out[3], nodes[3] + (right2 - right))
    assert np.allclose(out[2], nodes[2])


def test_opening_one_gripper_releases_only_that_hand() -> None:
    latch = DeformableGraspLatch(grip_radius=0.025, min_nodes=1)
    nodes = _bag()
    left = np.array([0.0, -0.02, 0.0])
    right = np.array([0.0, 0.02, 0.0])
    latch.update_nodes(nodes, left, right, True, True, _LOW, _HIGH)
    left2 = left + np.array([0.0, 0.0, 0.1])
    right2 = right + np.array([0.1, 0.0, 0.0])
    out = latch.update_nodes(nodes, left2, right2, False, True, _LOW, _HIGH)
    assert latch.sides == {"right"}
    assert np.allclose(out[0], nodes[0])
    assert np.allclose(out[3], nodes[3] + (right2 - right))


def test_openarm_gap_latches_when_only_the_pad_is_in_the_bag() -> None:
    latch = DeformableGraspLatch(grip_radius=0.03, min_nodes=1)
    nodes = _bag()
    base = np.array([-0.09, 0.0, 0.0])
    pad = np.array([0.0, -0.02, 0.0])
    right = np.array([0.3, 0.0, 0.0])
    out = latch.update_nodes(
        nodes,
        pad,
        right,
        True,
        False,
        _LOW,
        _HIGH,
        margin=0.02,
        left_base=base,
        right_base=right,
    )
    assert out is not None
    assert latch.sides == {"left"}
    raised = pad + np.array([0.0, 0.0, 0.08])
    out = latch.update_nodes(
        nodes,
        raised,
        right,
        True,
        False,
        _LOW,
        _HIGH,
        margin=0.02,
        left_base=base,
        right_base=right,
    )
    assert np.allclose(out[0], nodes[0] + np.array([0.0, 0.0, 0.08]))


def test_gap_outside_the_bag_does_not_latch() -> None:
    latch = DeformableGraspLatch(grip_radius=0.03, min_nodes=1)
    nodes = _bag()
    base = np.array([0.20, 0.0, 0.0])
    pad = np.array([0.12, 0.0, 0.0])
    right = np.array([0.30, 0.0, 0.0])
    assert (
        latch.update_nodes(
            nodes,
            pad,
            right,
            True,
            False,
            _LOW,
            _HIGH,
            margin=0.02,
            left_base=base,
            right_base=right,
        )
        is None
    )
    assert not latch.latched


def test_hand_forward_points_out_of_the_palm() -> None:
    from simulation_rl_infra.policy.grasp_latch import _hand_forward

    identity = _hand_forward(np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(identity, [0.0, 0.0, 1.0])
    half = np.sqrt(0.5)
    pitched = _hand_forward(np.array([half, 0.0, half, 0.0]))
    assert np.allclose(pitched, [1.0, 0.0, 0.0], atol=1e-6)


def test_outside_gap_does_not_latch() -> None:
    latch = DeformableGraspLatch(grip_radius=0.025, min_nodes=1)
    nodes = _bag()
    left = np.array([0.2, 0.0, 0.0])
    right = np.array([0.3, 0.0, 0.0])
    assert latch.update_nodes(nodes, left, right, True, True, _LOW, _HIGH) is None
    assert not latch.latched


if __name__ == "__main__":
    test_gripped_nodes_follow_one_hand_and_the_middle_stays()
    test_each_hand_carries_its_own_nodes_when_hands_separate()
    test_opening_one_gripper_releases_only_that_hand()
    test_openarm_gap_latches_when_only_the_pad_is_in_the_bag()
    test_gap_outside_the_bag_does_not_latch()
    test_hand_forward_points_out_of_the_palm()
    test_outside_gap_does_not_latch()
    print("[ok] grasp latch tests")
