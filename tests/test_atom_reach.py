import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config
from simulation_rl_infra.tasks.atom_reach import _chain_urdf


@pytest.mark.parametrize(("side", "hand"), [("left", "lh"), ("right", "rh")])
def test_curobo_chain_matches_authored_palm_frame(side, hand):
    asset = get_robot_asset("atom_bi")
    stage = Usd.Stage.Open(asset.urdf_or_usd_path)
    root = stage.GetDefaultPrim()
    palm_name = f"{hand}_hand_base_link"
    palm = root.GetPrimAtPath(asset.body_prim_paths[palm_name])
    torso = next(p for p in palm.GetPath().GetPrefixes() if p.name == "body_yaw_link")
    expected, _ = UsdGeom.XformCache().ComputeRelativeTransform(palm, stage.GetPrimAtPath(torso))

    motor_names = getattr(asset, f"{side}_arm_joints")
    joints = [*motor_names, f"{hand}_o6_mount_joint", f"{hand}_falan_to_hand_joint"]
    chain = ET.fromstring(_chain_urdf(stage, joints, "body_yaw_link")).findall("joint")
    assert [j.get("name") for j in chain if j.get("type") == "revolute"] == motor_names
    tip = np.eye(4)
    for joint in chain:
        origin = joint.find("origin")
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        frame[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        tip = tip @ frame
    np.testing.assert_allclose(tip, np.asarray(expected).T, atol=1e-6)


def test_three_finger_opening_and_folded_joint_limits():
    asset = get_robot_asset("atom_bi")
    stage = Usd.Stage.Open(asset.urdf_or_usd_path)
    stages_joints = stage.GetDefaultPrim().GetChild("Physics")
    names = list(asset.default_joint_pose)
    defaults = torch.tensor([[asset.default_joint_pose.get(name, 0.) for name in names]])
    data = SimpleNamespace(default_joint_pos=defaults, joint_pos=defaults.clone(),
                           soft_joint_pos_limits=torch.tensor([-4., 4.]).repeat(1, len(names), 1))
    robot = SimpleNamespace(joint_names=names, data=data, set_joint_position_target=data.joint_pos.copy_)
    spawns = [SimpleNamespace(name="robot", asset_id=asset.robot_asset_id, control="joint")]
    spec = JointActionSpec(default_joint_config(spawns), spawns)
    adapter = spec.bind({"robot": robot})
    assert spec.action_dim == 16
    # Close and open in opposite directions on the two arms, then exchange them.
    for openings in [(0., 100.), (100., 0.), (31., 68.)]:
        command = adapter.commanded()
        command[0, spec.gripper_indices] = torch.tensor(openings)
        adapter.apply(command)
        for hand, arm, opening in zip(("lh", "rh"), spec.arms, openings, strict=True):
            assert {name for name, _, _ in arm.gripper} == {
                f"{hand}_thumb_cmc_yaw", f"{hand}_thumb_cmc_pitch",
                f"{hand}_index_mcp_pitch", f"{hand}_middle_mcp_pitch",
            }
            for name, closed, opened in arm.gripper:
                assert data.joint_pos[0, names.index(name)].item() == pytest.approx(
                    closed + (opened - closed) * opening / 100)
            for finger in ("ring", "pinky"):
                mcp = f"{hand}_{finger}_mcp_pitch"
                assert data.joint_pos[0, names.index(mcp)].item() == pytest.approx(1.6)
                joint = stages_joints.GetChild(mcp)
                assert joint.GetAttribute("physics:lowerLimit").Get() == pytest.approx(np.degrees(1.6) - .05)
                assert joint.GetAttribute("physics:upperLimit").Get() == pytest.approx(np.degrees(1.6))
                follower = f"{hand}_{finger}_dip"
                mimic = stages_joints.GetChild(follower)
                assert mimic.GetRelationship("newton:mimicJoint").GetTargets() == [joint.GetPath()]
                assert defaults[0, names.index(follower)].item() == pytest.approx(
                    1.6 * mimic.GetAttribute("newton:mimicCoef1").Get())
        torch.testing.assert_close(adapter.observe(), command)


def test_reference_pose_and_hand_curve_survive_action_layout_roundtrip():
    import json
    from pathlib import Path

    asset = get_robot_asset("atom_bi")
    source = Path(asset.urdf_or_usd_path).with_name("initial_pose.json")
    expected = json.loads(source.read_text())["joints_rad"]
    assert len(expected) == 44 and asset.default_joint_pose == expected
    stage = Usd.Stage.Open(asset.urdf_or_usd_path)
    joints = stage.GetDefaultPrim().GetChild("Physics")
    for k, rad in expected.items():
        joint = joints.GetChild(k)
        lo, hi = [joint.GetAttribute("physics:" + limit + "Limit").Get() for limit in ("lower", "upper")]
        if lo is not None:
            assert lo - .0001 <= np.rad2deg(rad) <= hi + .0001
    spawns = [SimpleNamespace(name="robot", asset_id="atom_bi", control="joint")]
    spec = JointActionSpec(default_joint_config(spawns), spawns)
    restored = JointActionSpec(json.loads(json.dumps(spec.to_config())), spawns)
    names = list(expected)
    defaults = torch.tensor([list(expected.values())])
    for layout in (spec, restored):
        data = SimpleNamespace(default_joint_pos=defaults, joint_pos=defaults.clone(),
                               soft_joint_pos_limits=torch.tensor([-4., 4.]).repeat(1, len(names), 1))
        robot = SimpleNamespace(joint_names=names, data=data, set_joint_position_target=data.joint_pos.copy_)
        adapter = layout.bind({"robot": robot})
        start = adapter.commanded()
        adapter.apply(start)
        torch.testing.assert_close(data.joint_pos, defaults)
        for percent in (0., 50., 68., 75., 84., 90., 100.):
            cmd = start.clone()
            cmd[:, layout.gripper_indices] = percent
            adapter.apply(cmd)
            torch.testing.assert_close(adapter.observe(), cmd, atol=2.e-5, rtol=1.e-6)
        for name, value in asset.gripper_open.items():
            assert data.joint_pos[0, names.index(name)].item() == pytest.approx(value)
