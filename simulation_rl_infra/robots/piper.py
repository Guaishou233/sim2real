"""松灵 Piper：资产规格 + ArticulationCfg。

规格（关节名、夹爪、IK）不依赖 Isaac，可被 adapter 在无仿真进程里读取。
ArticulationCfg 在第一次 spawn 时才 import Isaac Lab。
"""

from __future__ import annotations

from simulation_rl_infra.paths import piper_asset_dir

from .types import RobotAssetConfig

def _piper_usd(stem: str) -> str:
    """Lab 3 的 URDF 导入写 ``<stem>/<stem>.usda``；旧的扁平 ``.usd`` 仍可用。"""
    root = piper_asset_dir()
    layered = root / stem / f"{stem}.usda"
    if layered.is_file():
        return str(layered)
    return str(root / f"{stem}.usd")


_PIPER_USD = _piper_usd("piper")
_PIPER_DUAL_USD = _piper_usd("piper_dual")

_UNI_JOINT_POS = {
    "joint1": 0.0,
    "joint2": 0.75,
    "joint3": -0.95,
    "joint4": 0.0,
    "joint5": 0.55,
    "joint6": 0.0,
    "joint7": 0.035,
    "joint8": -0.035,
}
_BI_JOINT_POS = {
    # 就绪位：抬肘高位，越过垫台顶面再前伸（对齐 juyue，避免肘扫台）
    "left_joint1": 0.25,
    "left_joint2": 0.55,
    "left_joint3": -0.70,
    "left_joint4": 0.0,
    "left_joint5": 0.45,
    "left_joint6": 0.0,
    "left_joint7": 0.035,
    "left_joint8": -0.035,
    "right_joint1": -0.25,
    "right_joint2": 0.55,
    "right_joint3": -0.70,
    "right_joint4": 0.0,
    "right_joint5": 0.45,
    "right_joint6": 0.0,
    "right_joint7": 0.035,
    "right_joint8": -0.035,
}
_BI_ROOT_POS = (-0.05, 0.0, 0.08)

_IK = {"command_type": "pose", "use_relative_mode": True, "ik_method": "dls", "scale": 0.25}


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
        default_joint_pose=dict(_UNI_JOINT_POS),
        action_scale_limits={"pos": 0.5, "rot": 0.5},
        ik_or_osc_params=dict(_IK),
        active_side="left",
        left_arm_joints=[f"joint{i}" for i in range(1, 7)],
        left_gripper_expr=["joint[7-8]"],
        left_ee_body_name="link6",
        camera_rig_usd=str(piper_asset_dir() / "piper_camera_rig.usda"),
        camera_optics_usd=str(piper_asset_dir() / "piper_camera_optics.usda"),
        camera_calibrations={
            "overview_rgb": {"camera_prim_path": "base_link/OverviewCamera/Sensor"},
            "wrist_rgb": {"camera_prim_path": "link6/WristCamera/Sensor"},
        },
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
        default_joint_pose=dict(_BI_JOINT_POS),
        action_scale_limits={"pos": 0.5, "rot": 0.5},
        ik_or_osc_params=dict(_IK),
        active_side="left",
        left_arm_joints=[f"left_joint{i}" for i in range(1, 7)],
        right_arm_joints=[f"right_joint{i}" for i in range(1, 7)],
        left_gripper_expr=["left_joint[7-8]"],
        right_gripper_expr=["right_joint[7-8]"],
        left_ee_body_name="left_link6",
        right_ee_body_name="right_link6",
        notes="双 Piper：左右臂各一，用于搬箱任务。",
        arm_mount_joint_paths={side: f"joints/world_to_{side}_base" for side in ("left", "right")},
    )


def unimanual_articulation_cfg(*, high_pd: bool = False):
    """单臂 ArticulationCfg。每次新建，避免任务改开局角时写回共享对象。"""
    cfg = _unimanual_articulation()
    if high_pd:
        _apply_unimanual_high_pd(cfg)
    return cfg


def bimanual_articulation_cfg(*, high_pd: bool = False):
    """双臂 ArticulationCfg。每次新建，避免任务改开局角时写回共享对象。"""
    cfg = _bimanual_articulation()
    if high_pd:
        _apply_bimanual_high_pd(cfg)
    return cfg


def _unimanual_articulation():
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets.articulation import ArticulationCfg

    from simulation_rl_infra.sim_schema import articulation_props, rigid_body_props

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=_PIPER_USD,
            rigid_props=rigid_body_props(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=articulation_props(
                enabled_self_collisions=True,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=dict(_UNI_JOINT_POS),
            pos=(0.0, 0.0, 0.0),
        ),
        actuators={
            "piper_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-3]"],
                joint_effort_limit=80.0,
                joint_velocity_limit=3.0,
                stiffness=80.0,
                damping=4.0,
            ),
            "piper_forearm": ImplicitActuatorCfg(
                joint_names_expr=["joint[4-6]"],
                joint_effort_limit=40.0,
                joint_velocity_limit=3.0,
                stiffness=60.0,
                damping=3.0,
            ),
            "piper_gripper": ImplicitActuatorCfg(
                joint_names_expr=["joint[7-8]"],
                joint_effort_limit=25.0,
                joint_velocity_limit=1.0,
                stiffness=280.0,
                damping=28.0,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )


def _bimanual_articulation():
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets.articulation import ArticulationCfg

    from simulation_rl_infra.sim_schema import articulation_props, rigid_body_props

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=_PIPER_DUAL_USD,
            rigid_props=rigid_body_props(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=articulation_props(
                enabled_self_collisions=False,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=dict(_BI_JOINT_POS),
            # XY：垫台后方；Z：抬到桌面顶（table top≈0.08），禁止基座穿进桌面（对齐 juyue）
            pos=_BI_ROOT_POS,
        ),
        actuators={
            "left_arm": ImplicitActuatorCfg(
                joint_names_expr=["left_joint[1-6]"],
                joint_effort_limit=80.0,
                joint_velocity_limit=3.0,
                stiffness=80.0,
                damping=4.0,
            ),
            "right_arm": ImplicitActuatorCfg(
                joint_names_expr=["right_joint[1-6]"],
                joint_effort_limit=80.0,
                joint_velocity_limit=3.0,
                stiffness=80.0,
                damping=4.0,
            ),
            "grippers": ImplicitActuatorCfg(
                joint_names_expr=["left_joint[7-8]", "right_joint[7-8]"],
                joint_effort_limit=25.0,
                joint_velocity_limit=1.0,
                stiffness=280.0,
                damping=28.0,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )


def _apply_unimanual_high_pd(cfg) -> None:
    from simulation_rl_infra.sim_schema import set_articulation_position_iterations, set_disable_gravity

    set_disable_gravity(cfg.spawn, True)
    set_articulation_position_iterations(cfg.spawn, 12)
    cfg.actuators["piper_shoulder"].stiffness = 400.0
    cfg.actuators["piper_shoulder"].damping = 40.0
    cfg.actuators["piper_forearm"].stiffness = 300.0
    cfg.actuators["piper_forearm"].damping = 30.0
    cfg.actuators["piper_gripper"].stiffness = 320.0
    cfg.actuators["piper_gripper"].damping = 32.0


def _apply_bimanual_high_pd(cfg) -> None:
    from simulation_rl_infra.sim_schema import set_articulation_position_iterations, set_disable_gravity

    set_disable_gravity(cfg.spawn, True)
    set_articulation_position_iterations(cfg.spawn, 12)
    cfg.actuators["left_arm"].stiffness = 450.0
    cfg.actuators["left_arm"].damping = 45.0
    cfg.actuators["right_arm"].stiffness = 450.0
    cfg.actuators["right_arm"].damping = 45.0
    cfg.actuators["grippers"].stiffness = 320.0
    cfg.actuators["grippers"].damping = 32.0
