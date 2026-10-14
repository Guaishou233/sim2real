"""松灵 Piper ArticulationCfg（单臂 / 双臂）。"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from simulation_rl_infra.paths import piper_asset_dir

_PIPER_USD = str(piper_asset_dir() / "piper.usd")
_PIPER_DUAL_USD = str(piper_asset_dir() / "piper_dual.usd")

PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_PIPER_USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # 前伸就绪姿：肩略抬、肘打开，便于摸到垫台前方物体
        joint_pos={
            "joint1": 0.0,
            "joint2": 0.75,
            "joint3": -0.95,
            "joint4": 0.0,
            "joint5": 0.55,
            "joint6": 0.0,
            "joint7": 0.035,
            "joint8": -0.035,
        },
        pos=(0.0, 0.0, 0.0),
    ),
    actuators={
        "piper_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-3]"],
            effort_limit_sim=80.0,
            velocity_limit_sim=3.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "piper_forearm": ImplicitActuatorCfg(
            joint_names_expr=["joint[4-6]"],
            effort_limit_sim=40.0,
            velocity_limit_sim=3.0,
            stiffness=60.0,
            damping=3.0,
        ),
        "piper_gripper": ImplicitActuatorCfg(
            joint_names_expr=["joint[7-8]"],
            effort_limit_sim=25.0,
            velocity_limit_sim=1.0,
            stiffness=280.0,
            damping=28.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

PIPER_HIGH_PD_CFG = PIPER_CFG.copy()
PIPER_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
PIPER_HIGH_PD_CFG.spawn.articulation_props.solver_position_iteration_count = 12
PIPER_HIGH_PD_CFG.actuators["piper_shoulder"].stiffness = 400.0
PIPER_HIGH_PD_CFG.actuators["piper_shoulder"].damping = 40.0
PIPER_HIGH_PD_CFG.actuators["piper_forearm"].stiffness = 300.0
PIPER_HIGH_PD_CFG.actuators["piper_forearm"].damping = 30.0
PIPER_HIGH_PD_CFG.actuators["piper_gripper"].stiffness = 320.0
PIPER_HIGH_PD_CFG.actuators["piper_gripper"].damping = 32.0

# 双臂：两个 Piper 拼成一个 articulation USD（由 prepare 脚本生成）
PIPER_BI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_PIPER_DUAL_USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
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
        },
        # XY：垫台后方；Z：抬到桌面顶（table top≈0.08），禁止基座穿进桌面（对齐 juyue）
        pos=(-0.05, 0.0, 0.08),
    ),
    actuators={
        "left_arm": ImplicitActuatorCfg(
            joint_names_expr=["left_joint[1-6]"],
            effort_limit_sim=80.0,
            velocity_limit_sim=3.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "right_arm": ImplicitActuatorCfg(
            joint_names_expr=["right_joint[1-6]"],
            effort_limit_sim=80.0,
            velocity_limit_sim=3.0,
            stiffness=80.0,
            damping=4.0,
        ),
        "grippers": ImplicitActuatorCfg(
            joint_names_expr=["left_joint[7-8]", "right_joint[7-8]"],
            effort_limit_sim=25.0,
            velocity_limit_sim=1.0,
            stiffness=280.0,
            damping=28.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

PIPER_BI_HIGH_PD_CFG = PIPER_BI_CFG.copy()
PIPER_BI_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
PIPER_BI_HIGH_PD_CFG.spawn.articulation_props.solver_position_iteration_count = 12
PIPER_BI_HIGH_PD_CFG.actuators["left_arm"].stiffness = 450.0
PIPER_BI_HIGH_PD_CFG.actuators["left_arm"].damping = 45.0
PIPER_BI_HIGH_PD_CFG.actuators["right_arm"].stiffness = 450.0
PIPER_BI_HIGH_PD_CFG.actuators["right_arm"].damping = 45.0
PIPER_BI_HIGH_PD_CFG.actuators["grippers"].stiffness = 320.0
PIPER_BI_HIGH_PD_CFG.actuators["grippers"].damping = 32.0
