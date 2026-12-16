"""ATOM stationary manipulation with its two seven-axis arms and coupled O6 hands."""
from __future__ import annotations

import json
from math import radians

from simulation_rl_infra.paths import assets_dir

from .types import RobotAssetConfig

ARM_AXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch",
            "elbow_roll", "wirst_pitch", "wirst_yaw")
PINCH_FINGERS = ("index", "middle")
FOLDED_FINGERS = ("ring", "pinky")


def bimanual_config() -> RobotAssetConfig:
    sides = ("left", "right")
    arms = {side: [f"{side}_{axis}_joint" for axis in ARM_AXES] for side in sides}
    open_hand, closed_hand, grippers = {}, {}, {}
    body_paths = {"base": "Geometry/chassis_link"}
    trunk = "Geometry/chassis_link/crus_pitch_link/thigh_pitch_link/plevis_pitch_link/body_yaw_link"
    # Already expressed in URDF radians, including the coupled distal joints.
    defaults = json.loads((assets_dir() / "robots/atom/initial_pose.json").read_text(encoding="utf-8"))["joints_rad"]
    for side, prefix in zip(sides, ("lh", "rh"), strict=True):
        palm = f"{prefix}_hand_base_link"
        wrist_path = trunk + "/" + "/".join(f"{side}_{axis}_link" for axis in ARM_AXES)
        body_paths[palm] = f"{wrist_path}/{prefix}_falan/{palm}"
        # Each hand has two thumb motors and one flexion motor per long finger.
        # The thumbs have different USD mimic ratios and the same 61.88° distal limit.
        closed = {f"{prefix}_{finger}_mcp_pitch": radians(78) for finger in PINCH_FINGERS}
        thumb_ratio = 2.29 if side == "left" else 1.86
        closed.update({f"{prefix}_thumb_cmc_yaw": radians(70),
                       f"{prefix}_thumb_cmc_pitch": radians(min(32, 61.8 / thumb_ratio))})
        opened = {f"{prefix}_{finger}_mcp_pitch": radians(10) for finger in PINCH_FINGERS}
        opened.update({f"{prefix}_thumb_cmc_yaw": radians(55), f"{prefix}_thumb_cmc_pitch": radians(4)})
        grippers[side] = list(closed)
        open_hand.update(opened)
        closed_hand.update(closed)
    return RobotAssetConfig(
        robot_asset_id="atom_bi", brand="atom", family="atom", modality="bimanual",
        urdf_or_usd_path=str(assets_dir() / "robots/atom/atom_tabletop.usda"),
        arm_joint_expr=arms["left"] + arms["right"], left_arm_joints=arms["left"], right_arm_joints=arms["right"],
        gripper_joint_expr=list(closed_hand), left_gripper_expr=grippers["left"], right_gripper_expr=grippers["right"],
        gripper_open=open_hand, gripper_close=closed_hand, default_joint_pose=defaults,
        # Resting fingers are less extended than the clearance pose for a wide carton.
        gripper_via={name: defaults[name] for name in open_hand}, gripper_via_start=.68,
        ee_body_name="lh_hand_base_link", ee_tcp_name="lh_hand_base_link",
        left_ee_body_name="lh_hand_base_link", right_ee_body_name="rh_hand_base_link",
        # The camera mount and O6 flange are overlapping, fixed siblings on
        # the same wrist. Their internal contact loads distort the hand servo.
        # At the reference head pitch the neck cutout is filled by the torso
        # convex hull, overlapping the head hull by 10.2 mm.
        self_collision_filtered_pairs=[("left_camera_link", "lh_falan"), ("right_camera_link", "rh_falan"),
                                       ("body_yaw_link", "head_pitch_link")],
        body_prim_paths=body_paths, physx_replication_compatible=False,
    )


def bimanual_articulation_cfg(*, high_pd: bool = True):
    del high_pd
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    asset = bimanual_config()
    # The source contains effort limits, but zero position/velocity drive gains.
    # These are simulation servos for the stationary task (SI units).
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(usd_path=asset.urdf_or_usd_path),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=asset.default_joint_pose),
        actuators={
            "posture": ImplicitActuatorCfg(
                joint_names_expr=["crus_pitch_joint", "thigh_pitch_joint", "plevis_pitch_joint", "body_yaw_joint"],
                stiffness=45000., damping=900.,
            ),
            "wheels_head": ImplicitActuatorCfg(joint_names_expr=[".*_wheel_joint", "head_.*_joint"],
                                               stiffness=40., damping=3.),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=asset.arm_joint_expr,
                stiffness={".*_shoulder_.*": 1200., ".*_elbow_.*": 850., ".*_wirst_.*": 400.},
                damping={".*_shoulder_.*": 50., ".*_elbow_.*": 30., ".*_wirst_.*": 12.},
            ),
            # With 10⁻⁸ kg·m² finger link inertias on a 150 kg robot, the GPU
            # solver needs reflected inertia at both ends of the mimic constraints.
            "hands": ImplicitActuatorCfg(joint_names_expr=[*asset.gripper_joint_expr, ".*_(ring|pinky)_mcp_pitch"],
                                         stiffness=2.5, damping=.065, joint_effort_limit=.55, armature=.001),
            "finger_followers": ImplicitActuatorCfg(joint_names_expr=[".*_dip", ".*_thumb_ip"],
                                                    stiffness=0., damping=0., armature=.001),
        },
        soft_joint_pos_limit_factor=1.,
    )
