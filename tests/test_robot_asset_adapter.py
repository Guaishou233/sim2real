"""Robot Asset Adapter 的关节、夹爪和 IK 参数（不启动 Isaac）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation_rl_infra.rlinf.action_interface import control_spec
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


def test_control_spec_reads_the_asset() -> None:
    piper = get_robot_asset("piper_bi")
    spec = control_spec("SimRL-Infra-PickPlace-Piper-v0")
    assert spec.active_side == piper.active_side
    assert spec.left.joints == tuple(piper.arm_joints("left"))
    assert spec.left.ee == piper.ee_body("left")
    assert spec.left.open_expr == tuple(piper.gripper_command("left", "open").items())
    assert spec.wrist_body == "left_link6"

    openarm = get_robot_asset("openarm_bi")
    box = control_spec("SimRL-Infra-BimanualBox-OpenArm-v0")
    assert box.bimanual is True
    assert box.right.joints == tuple(openarm.arm_joints("right"))
    assert box.right.grip_patterns == tuple(openarm.gripper_expr("right"))


def test_unimanual_gripper_has_no_side_prefix() -> None:
    piper = get_robot_asset("piper_uni")
    assert piper.gripper_command("left", "open") == {"joint7": 0.04, "joint8": -0.04}
    assert piper.gripper_command("right", "open") == {}
    assert piper.default_joint_pose["joint2"] == 0.75
