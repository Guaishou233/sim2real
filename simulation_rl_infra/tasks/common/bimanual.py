"""双臂 OpenArm / Piper 动作与观测覆盖工具。"""

from __future__ import annotations

from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
import isaaclab_tasks.manager_based.manipulation.reach.mdp as reach_mdp

from simulation_rl_infra.tasks import mdp as l_mdp


# 桌面之上再加垫台，使物体中心落在双臂舒适工作高度（≈0.20–0.28m）
# 视觉对齐 juyue：浅木色台面 + 网格地面 + 柔和顶光
_STAND_TOP_Z = 0.18
_TABLE_SIZE_XY = (0.90, 0.70)
_TABLE_EDGE = 0.03  # 垫台相对桌沿留白
# 白垫台铺满桌面「除机械臂基座」区域：后沿留给基座，前沿/侧沿贴桌边留白
# OpenArm：基座≈原点；Piper：基座 x≈-0.05，后沿再前移以免穿模
_OPENARM_TABLE_X = 0.40
_OPENARM_STAND_REAR = 0.10
_PIPER_TABLE_X = 0.30
_PIPER_STAND_REAR = 0.14


def _stand_pose(robot: str) -> tuple[float, tuple[float, float]]:
    """返回 (stand_center_x, (size_x, size_y))。"""
    piper = robot == "piper"
    table_x = _PIPER_TABLE_X if piper else _OPENARM_TABLE_X
    rear = _PIPER_STAND_REAR if piper else _OPENARM_STAND_REAR
    half_x, half_y = 0.5 * _TABLE_SIZE_XY[0], 0.5 * _TABLE_SIZE_XY[1]
    front = table_x + half_x - _TABLE_EDGE
    size_x = max(0.20, front - rear)
    size_y = _TABLE_SIZE_XY[1] - 2.0 * _TABLE_EDGE
    return 0.5 * (rear + front), (size_x, size_y)


def apply_table_workspace(cfg, *, robot: str = "openarm", stand_top_z: float | None = None) -> None:
    """juyue 风格桌面作业台：浅木色大桌 + 白垫台，柔和照明。

    垫台覆盖桌面除基座后沿以外的区域；Piper 后沿更靠前，避免基座穿模。
    stand_top_z 只抬高这一处垫台（OpenArm 搬箱够不到 12 cm 方箱时用）。
    """
    import isaaclab.sim as sim_utils

    piper = robot == "piper"
    table_x = _PIPER_TABLE_X if piper else _OPENARM_TABLE_X
    stand_x, stand_xy = _stand_pose(robot)
    stand_top = _STAND_TOP_Z if stand_top_z is None else float(stand_top_z)

    cfg.scene.ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=GroundPlaneCfg(color=(0.15, 0.15, 0.18)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )
    # 浅木色主桌（替代深色 SeattleLab 桌，贴近 juyue pick&place）
    cfg.scene.table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(table_x, 0.0, 0.04)),
        spawn=sim_utils.CuboidCfg(
            size=(_TABLE_SIZE_XY[0], _TABLE_SIZE_XY[1], 0.08),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.76, 0.62, 0.45), roughness=0.55),
        ),
    )
    # 白垫台：坐在桌面顶（≈0.08）之上，顶面约 stand_top
    table_top_z = 0.08
    stand_h = max(0.04, stand_top - table_top_z)
    stand_cz = table_top_z + stand_h * 0.5
    cfg.scene.stand = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Stand",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(stand_x, 0.0, stand_cz)),
        spawn=sim_utils.CuboidCfg(
            size=(stand_xy[0], stand_xy[1], stand_h),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.90), roughness=0.45),
        ),
    )
    # 柔和顶光，减少死黑阴影
    cfg.scene.dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.95, 0.95, 0.98), intensity=1200.0),
    )
    cfg.scene.key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.2, -0.8, 2.0)),
        spawn=sim_utils.DiskLightCfg(color=(1.0, 0.98, 0.95), intensity=3500.0, radius=0.6),
    )


def openarm_bi_joint_lists() -> tuple[list[str], list[str]]:
    left = [f"openarm_left_joint{i}" for i in range(1, 8)]
    right = [f"openarm_right_joint{i}" for i in range(1, 8)]
    return left, right


def piper_bi_joint_lists() -> tuple[list[str], list[str]]:
    left = [f"left_joint{i}" for i in range(1, 7)]
    right = [f"right_joint{i}" for i in range(1, 7)]
    return left, right


def disable_command_debug_vis(cfg) -> None:
    commands = getattr(cfg, "commands", None)
    if commands is None:
        return
    for name in dir(commands):
        if name.startswith("_"):
            continue
        term = getattr(commands, name, None)
        if term is not None and hasattr(term, "debug_vis"):
            try:
                term.debug_vis = False
            except Exception:
                pass


def _override_reach_obs(cfg, left_joints: list[str], right_joints: list[str]) -> None:
    cfg.observations.policy.left_joint_pos = ObsTerm(
        func=reach_mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=left_joints)},
    )
    cfg.observations.policy.right_joint_pos = ObsTerm(
        func=reach_mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=right_joints)},
    )
    cfg.observations.policy.left_joint_vel = ObsTerm(
        func=reach_mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=left_joints)},
    )
    cfg.observations.policy.right_joint_vel = ObsTerm(
        func=reach_mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=right_joints)},
    )
    if hasattr(cfg.rewards, "left_joint_vel"):
        cfg.rewards.left_joint_vel = RewTerm(
            func=reach_mdp.joint_vel_l2,
            weight=-0.0001,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=left_joints)},
        )
    if hasattr(cfg.rewards, "right_joint_vel"):
        cfg.rewards.right_joint_vel = RewTerm(
            func=reach_mdp.joint_vel_l2,
            weight=-0.0001,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=right_joints)},
        )


def apply_openarm_bi_actions(
    cfg,
    *,
    left_ee: str = "openarm_left_hand",
    right_ee: str = "openarm_right_hand",
    stand_top_z: float | None = None,
) -> None:
    apply_table_workspace(cfg, stand_top_z=stand_top_z)
    left, right = openarm_bi_joint_lists()
    cfg.actions.left_arm_action = l_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=left, scale=0.5, use_default_offset=True
    )
    cfg.actions.right_arm_action = l_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=right, scale=0.5, use_default_offset=True
    )
    cfg.actions.left_gripper_action = l_mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["openarm_left_finger_joint.*"],
        open_command_expr={"openarm_left_finger_joint.*": 0.044},
        close_command_expr={"openarm_left_finger_joint.*": 0.0},
    )
    cfg.actions.right_gripper_action = l_mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["openarm_right_finger_joint.*"],
        open_command_expr={"openarm_right_finger_joint.*": 0.044},
        close_command_expr={"openarm_right_finger_joint.*": 0.0},
    )
    if hasattr(cfg, "commands"):
        if hasattr(cfg.commands, "left_ee_pose"):
            cfg.commands.left_ee_pose.body_name = left_ee
            cfg.commands.left_ee_pose.debug_vis = False
        if hasattr(cfg.commands, "right_ee_pose"):
            cfg.commands.right_ee_pose.body_name = right_ee
            cfg.commands.right_ee_pose.debug_vis = False
    _override_reach_obs(cfg, left, right)
    for attr in (
        "left_end_effector_position_tracking",
        "left_end_effector_position_tracking_fine_grained",
        "left_end_effector_orientation_tracking",
        "right_end_effector_position_tracking",
        "right_end_effector_position_tracking_fine_grained",
        "right_end_effector_orientation_tracking",
    ):
        term = getattr(cfg.rewards, attr, None)
        if term is not None and "asset_cfg" in getattr(term, "params", {}):
            side = left_ee if "left" in attr else right_ee
            term.params["asset_cfg"] = SceneEntityCfg("robot", body_names=[side])


def apply_piper_bi_actions(cfg, *, left_ee: str = "left_link6", right_ee: str = "right_link6") -> None:
    apply_table_workspace(cfg, robot="piper")
    left, right = piper_bi_joint_lists()
    cfg.actions.left_arm_action = l_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=left, scale=0.5, use_default_offset=True
    )
    cfg.actions.right_arm_action = l_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=right, scale=0.5, use_default_offset=True
    )
    cfg.actions.left_gripper_action = l_mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["left_joint[7-8]"],
        open_command_expr={"left_joint7": 0.04, "left_joint8": -0.04},
        close_command_expr={"left_joint7": 0.0, "left_joint8": 0.0},
    )
    cfg.actions.right_gripper_action = l_mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["right_joint[7-8]"],
        open_command_expr={"right_joint7": 0.04, "right_joint8": -0.04},
        close_command_expr={"right_joint7": 0.0, "right_joint8": 0.0},
    )
    if hasattr(cfg, "commands"):
        if hasattr(cfg.commands, "left_ee_pose"):
            cfg.commands.left_ee_pose.body_name = left_ee
            cfg.commands.left_ee_pose.debug_vis = False
        if hasattr(cfg.commands, "right_ee_pose"):
            cfg.commands.right_ee_pose.body_name = right_ee
            cfg.commands.right_ee_pose.debug_vis = False
    _override_reach_obs(cfg, left, right)
    for attr in (
        "left_end_effector_position_tracking",
        "left_end_effector_position_tracking_fine_grained",
        "left_end_effector_orientation_tracking",
        "right_end_effector_position_tracking",
        "right_end_effector_position_tracking_fine_grained",
        "right_end_effector_orientation_tracking",
    ):
        term = getattr(cfg.rewards, attr, None)
        if term is not None and "asset_cfg" in getattr(term, "params", {}):
            side = left_ee if "left" in attr else right_ee
            term.params["asset_cfg"] = SceneEntityCfg("robot", body_names=[side])
