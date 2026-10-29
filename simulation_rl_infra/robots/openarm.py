"""OpenArm 资产规格（单臂 / 双臂）。"""

from __future__ import annotations

from .types import RobotAssetConfig


def _nucleus_dir() -> str:
    try:
        from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

        return ISAAC_NUCLEUS_DIR
    except Exception:
        return "{ISAAC_NUCLEUS_DIR}"


def unimanual_config() -> RobotAssetConfig:
    nucleus = _nucleus_dir()
    return RobotAssetConfig(
        robot_asset_id="openarm_uni",
        brand="openarm",
        modality="unimanual",
        urdf_or_usd_path=f"{nucleus}/Robots/OpenArm/openarm_unimanual/openarm_unimanual.usd",
        joint_name_map={
            "arm": "openarm_joint.*",
            "gripper": "openarm_finger_joint.*",
            "ee": "openarm_hand",
            "tcp": "openarm_ee_tcp",
            "base": "openarm_link0",
        },
        arm_joint_expr=["openarm_joint.*"],
        gripper_joint_expr=["openarm_finger_joint.*"],
        ee_body_name="openarm_hand",
        ee_tcp_name="openarm_ee_tcp",
        gripper_open={"openarm_finger_joint.*": 0.044},
        gripper_close={"openarm_finger_joint.*": 0.0},
        default_joint_pose={
            "openarm_joint1": 1.57,
            "openarm_joint2": 0.0,
            "openarm_joint3": -1.57,
            "openarm_joint4": 1.57,
            "openarm_joint5": 0.0,
            "openarm_joint6": 0.0,
            "openarm_joint7": 0.0,
            "openarm_finger_joint.*": 0.044,
        },
        action_scale_limits={"pos": 0.5, "rot": 0.5},
        ik_or_osc_params={
            "command_type": "pose",
            "use_relative_mode": True,
            "ik_method": "dls",
            "scale": 0.25,
            "body_offset": [0.0, 0.0, 0.0],
        },
        active_side="left",
        left_arm_joints=[f"openarm_joint{i}" for i in range(1, 8)],
        left_gripper_expr=["openarm_finger_joint.*"],
        left_ee_body_name="openarm_hand",
        notes="Isaac Lab 内置 OpenArm 单臂，一期 Pick&Place / Soft 主用机型。",
    )


def bimanual_config() -> RobotAssetConfig:
    nucleus = _nucleus_dir()
    return RobotAssetConfig(
        robot_asset_id="openarm_bi",
        brand="openarm",
        modality="bimanual",
        urdf_or_usd_path=f"{nucleus}/Robots/OpenArm/openarm_bimanual/openarm_bimanual.usd",
        joint_name_map={
            "left_arm": "openarm_left_joint.*",
            "right_arm": "openarm_right_joint.*",
            "left_gripper": "openarm_left_finger_joint.*",
            "right_gripper": "openarm_right_finger_joint.*",
            "left_ee": "openarm_left_hand",
            "right_ee": "openarm_right_hand",
        },
        arm_joint_expr=["openarm_left_joint.*", "openarm_right_joint.*"],
        gripper_joint_expr=["openarm_left_finger_joint.*", "openarm_right_finger_joint.*"],
        ee_body_name="openarm_left_hand",
        ee_tcp_name="openarm_left_hand",
        gripper_open={
            "openarm_left_finger_joint.*": 0.044,
            "openarm_right_finger_joint.*": 0.044,
        },
        gripper_close={
            "openarm_left_finger_joint.*": 0.0,
            "openarm_right_finger_joint.*": 0.0,
        },
        default_joint_pose={
            "openarm_left_joint.*": 0.0,
            "openarm_right_joint.*": 0.0,
            "openarm_left_finger_joint.*": 0.0,
            "openarm_right_finger_joint.*": 0.0,
        },
        action_scale_limits={"pos": 0.5, "rot": 0.5},
        ik_or_osc_params={
            "command_type": "pose",
            "use_relative_mode": True,
            "ik_method": "dls",
            "scale": 0.25,
        },
        active_side="right",
        left_arm_joints=[f"openarm_left_joint{i}" for i in range(1, 8)],
        right_arm_joints=[f"openarm_right_joint{i}" for i in range(1, 8)],
        left_gripper_expr=["openarm_left_finger_joint.*"],
        right_gripper_expr=["openarm_right_finger_joint.*"],
        left_ee_body_name="openarm_left_hand",
        right_ee_body_name="openarm_right_hand",
        notes="OpenArm 双臂，一期双臂搬箱主用机型。",
    )


def unimanual_articulation_cfg(*, high_pd: bool = False):
    """官方 OpenArm 单臂 ArticulationCfg。物理与 PD 仍由 isaaclab_assets 维护。"""
    from isaaclab_assets.robots.openarm import OPENARM_UNI_CFG, OPENARM_UNI_HIGH_PD_CFG

    return OPENARM_UNI_HIGH_PD_CFG if high_pd else OPENARM_UNI_CFG


def bimanual_articulation_cfg(*, high_pd: bool = False):
    """官方 OpenArm 双臂 ArticulationCfg。物理与 PD 仍由 isaaclab_assets 维护。"""
    from isaaclab_assets.robots.openarm import OPENARM_BI_CFG, OPENARM_BI_HIGH_PD_CFG

    return OPENARM_BI_HIGH_PD_CFG if high_pd else OPENARM_BI_CFG
