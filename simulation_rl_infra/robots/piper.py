"""松灵 Piper 资产规格。"""

from __future__ import annotations

from simulation_rl_infra.paths import piper_asset_dir

from .types import RobotAssetConfig

_PIPER_USD = str(piper_asset_dir() / "piper.usd")
_PIPER_DUAL_USD = str(piper_asset_dir() / "piper_dual.usd")


def unimanual_config() -> RobotAssetConfig:
    return RobotAssetConfig(
        robot_asset_id="piper_uni",
        brand="agilex_piper",
        modality="unimanual",
        urdf_or_usd_path=_PIPER_USD,
        joint_name_map={
            "arm": "joint[1-6]",
            "gripper": "joint[7-8]",
            "ee": "link6",
            "tcp": "gripper_base",
            "base": "base_link",
        },
        arm_joint_expr=["joint[1-6]"],
        gripper_joint_expr=["joint[7-8]"],
        ee_body_name="link6",
        ee_tcp_name="gripper_base",
        gripper_open={"joint7": 0.04, "joint8": -0.04},
        gripper_close={"joint7": 0.0, "joint8": 0.0},
        default_joint_pose={
            "joint1": 0.0,
            "joint2": 1.0,
            "joint3": -1.2,
            "joint4": 0.0,
            "joint5": 0.8,
            "joint6": 0.0,
            "joint7": 0.035,
            "joint8": -0.035,
        },
        action_scale_limits={"pos": 0.5, "rot": 0.5},
        ik_or_osc_params={"command_type": "pose", "use_relative_mode": True, "ik_method": "dls"},
        notes="松灵 Piper 单臂，USD 来自官方 piper_description URDF 转换。",
    )


def bimanual_config() -> RobotAssetConfig:
    return RobotAssetConfig(
        robot_asset_id="piper_bi",
        brand="agilex_piper",
        modality="bimanual",
        urdf_or_usd_path=_PIPER_DUAL_USD,
        joint_name_map={
            "left_arm": "left_joint[1-6]",
            "right_arm": "right_joint[1-6]",
            "left_gripper": "left_joint[7-8]",
            "right_gripper": "right_joint[7-8]",
            "left_ee": "left_link6",
            "right_ee": "right_link6",
        },
        arm_joint_expr=["left_joint[1-6]", "right_joint[1-6]"],
        gripper_joint_expr=["left_joint[7-8]", "right_joint[7-8]"],
        ee_body_name="left_link6",
        ee_tcp_name="left_gripper_base",
        gripper_open={
            "left_joint7": 0.04,
            "left_joint8": -0.04,
            "right_joint7": 0.04,
            "right_joint8": -0.04,
        },
        gripper_close={
            "left_joint7": 0.0,
            "left_joint8": 0.0,
            "right_joint7": 0.0,
            "right_joint8": 0.0,
        },
        default_joint_pose={},
        action_scale_limits={"pos": 0.5, "rot": 0.5},
        ik_or_osc_params={"command_type": "pose", "use_relative_mode": True, "ik_method": "dls"},
        notes="双 Piper：左右臂各一，用于搬箱任务。",
    )
