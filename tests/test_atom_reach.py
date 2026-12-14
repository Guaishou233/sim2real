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
    names = asset.arm_joint_expr + list(asset.default_joint_pose)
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
        command = torch.zeros(1, spec.action_dim)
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
                assert data.joint_pos[0, names.index(mcp)].item() == pytest.approx(np.deg2rad(90))
                joint = stages_joints.GetChild(mcp)
                assert joint.GetAttribute("physics:lowerLimit").Get() == pytest.approx(89.95)
                assert joint.GetAttribute("physics:upperLimit").Get() == pytest.approx(90.05)
                follower = f"{hand}_{finger}_dip"
                mimic = stages_joints.GetChild(follower)
                assert mimic.GetRelationship("newton:mimicJoint").GetTargets() == [joint.GetPath()]
                assert defaults[0, names.index(follower)].item() == pytest.approx(
                    np.deg2rad(90) * mimic.GetAttribute("newton:mimicCoef1").Get())
        torch.testing.assert_close(adapter.observe(), command)
