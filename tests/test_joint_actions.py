"""Public policy output and scene routes use only configurable joint targets."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simulation_rl_infra.policy import DummyPolicy, VAPolicyAdapter
from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config
from simulation_rl_infra.rlinf.models.policy import ChunkVisionPolicy


@pytest.mark.parametrize("dim", [7, 8, 14, 16])
def test_dummy_preserves_full_joint_targets(dim):
    state = np.arange(dim, dtype=np.float32) * 2
    policy = DummyPolicy(action_dim=dim, chunk_size=3)
    actions = policy.predict({}, state)
    assert isinstance(actions, np.ndarray)
    np.testing.assert_array_equal(actions, np.repeat(state[None], 3, axis=0))
    with pytest.raises(ValueError, match="expected"):
        policy.predict({}, state[:-1])


def test_policy_adapter_keeps_all_fourteen_state_values(tmp_path):
    model = ChunkVisionPolicy({"action_dim": 14, "state_dim": 14, "hidden_dim": 32,
                               "num_action_chunks": 2, "image_size": 16}, use_language=False)
    path = tmp_path / "joint_policy.pt"
    torch.save(model.state_dict_payload(), path)
    adapter = VAPolicyAdapter(action_dim=14)
    adapter.load_checkpoint(str(path))
    state = np.arange(14, dtype=np.float32)
    np.testing.assert_allclose(adapter.predict({}, state), model.act_numpy({}, state, ""), atol=1e-6)
    with pytest.raises(ValueError, match="state values"):
        adapter.predict({}, state[:7])


def test_default_joint_layout_follows_assets_not_a_fixed_dimension():
    for asset_id, dim in [("piper_uni", 7), ("piper_bi", 14), ("openarm_bi", 16)]:
        spawns = [SimpleNamespace(name="robot", asset_id=asset_id, control="joint")]
        spec = JointActionSpec(default_joint_config(spawns), spawns)
        assert spec.action_dim == dim
    spawns = [SimpleNamespace(name=name, asset_id="piper_uni", control="joint")
              for name in ("robot_left", "robot_right")]
    assert JointActionSpec(default_joint_config(spawns), spawns).action_dim == 14


def test_openarm_gripper_patterns_resolve_to_real_finger_joints():
    asset = get_robot_asset("openarm_bi")
    names = asset.arm_joints("left") + ["openarm_left_finger_joint1", "openarm_left_finger_joint2"]
    robot = SimpleNamespace(joint_names=names, data=SimpleNamespace(
        default_joint_pos=torch.zeros(1, len(names)), joint_pos=torch.zeros(1, len(names)),
        soft_joint_pos_limits=torch.tensor([-3., 3.]).repeat(1, len(names), 1)))
    targets = []
    robot.set_joint_position_target = lambda q: targets.append(q.clone())
    spec = JointActionSpec({"arms": [{"robot": "robot", "asset_side": "left"}]},
                           [SimpleNamespace(name="robot", asset_id="openarm_bi")])
    adapter = spec.bind({"robot": robot})
    command = torch.tensor([[10., 20., 30., 40., 50., 60., 70., 25.]])
    adapter.apply(command)
    assert targets[-1][0, -2:].tolist() == pytest.approx([.011, .011])
    robot.data.joint_pos = targets[-1]
    assert torch.allclose(adapter.observe(), command, atol=1e-5)


def test_retired_protocol_and_conversion_modules_are_absent():
    import importlib.util
    import simulation_rl_infra.protocol as protocol
    import simulation_rl_infra.policy as policy

    assert not hasattr(protocol, "ActionChunk")
    assert not hasattr(policy, "ActionChunkBridge")
    for name in ("simulation_rl_infra.protocol.action", "simulation_rl_infra.policy.action_bridge",
                 "simulation_rl_infra.rlinf.action_interface", "simulation_rl_infra.robots.control"):
        assert importlib.util.find_spec(name) is None
