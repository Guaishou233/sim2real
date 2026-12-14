"""Robot Asset Adapter 的关节、夹爪和 IK 参数（不启动 Isaac）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation_rl_infra.robots import get_robot_asset


def test_bimanual_assets_drive_joints_gripper_and_ik() -> None:
    piper = get_robot_asset("piper_bi")
    assert piper.arm_joints("left") == [f"left_joint{i}" for i in range(1, 7)]
    assert piper.arm_joints("right") == [f"right_joint{i}" for i in range(1, 7)]
    assert piper.gripper_expr("left") == ["left_joint[7-8]"]
    assert piper.gripper_command("left", "open") == {"left_joint7": 0.04, "left_joint8": -0.04}
    assert piper.gripper_command("right", "close") == {"right_joint7": 0.0, "right_joint8": 0.0}
    assert piper.active_side == "left"
    assert piper.ee_body("left") == "left_link6"
    assert piper.workspace_name() == "piper"
    assert piper.joint_action_scale() == 0.5
    assert piper.ik_action_scale() == 0.25
    assert piper.ik_controller_kwargs() == {
        "command_type": "pose",
        "use_relative_mode": True,
        "ik_method": "dls",
    }
    assert piper.default_joint_pose["left_joint2"] == 0.55

    openarm = get_robot_asset("openarm_bi")
    assert openarm.active_side == "right"
    assert len(openarm.arm_joints("left")) == 7
    assert openarm.arm_joints("right")[0] == "openarm_right_joint1"
    assert openarm.gripper_expr("right") == ["openarm_right_finger_joint.*"]
    assert openarm.gripper_command("left", "open") == {"openarm_left_finger_joint.*": 0.044}
    assert openarm.ee_body("right") == "openarm_right_hand"
    assert openarm.workspace_name() == "openarm"


def test_unimanual_gripper_has_no_side_prefix() -> None:
    piper = get_robot_asset("piper_uni")
    assert piper.gripper_command("left", "open") == {"joint7": 0.04, "joint8": -0.04}
    assert piper.gripper_command("right", "open") == {}
    assert piper.default_joint_pose["joint2"] == 0.75


def test_atom_drives_seven_arm_joints_and_four_pinch_motors_per_hand():
    from math import radians

    from pxr import Usd, UsdPhysics

    atom = get_robot_asset("atom")
    assert atom.robot_asset_id == "atom_bi"
    stage = Usd.Stage.Open(atom.urdf_or_usd_path)
    physics = stage.GetDefaultPrim().GetChild("Physics")
    for side, hand in (("left", "lh"), ("right", "rh")):
        joints = atom.arm_joints(side)
        opened = atom.gripper_command(side, "open")
        closed = atom.gripper_command(side, "close")
        active = {f"{hand}_{motor}" for motor in (
            "thumb_cmc_yaw", "thumb_cmc_pitch", "index_mcp_pitch", "middle_mcp_pitch",
        )}
        folded = {f"{hand}_{finger}_mcp_pitch" for finger in ("ring", "pinky")}
        assert len(joints) == 7
        assert opened.keys() == closed.keys() == active
        for name in [*joints, *active, *folded]:
            assert physics.GetChild(name).IsA(UsdPhysics.RevoluteJoint)
        assert all(atom.default_joint_pose[name] == radians(90) for name in folded)
        assert all(opened[name] < closed[name] for name in opened)
