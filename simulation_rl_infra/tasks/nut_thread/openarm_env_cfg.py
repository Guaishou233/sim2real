"""OpenArm 双臂精密对准（左臂固定/护持，右臂工具对准）。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg

from simulation_rl_infra.sim_schema import collision_props

from simulation_rl_infra.assets.objects import (
    BOLT_INIT_POS_OPENARM,
    BOLT_PEDESTAL_OPENARM,
    NUT_INIT_POS_OPENARM,
    NUT_MESH_Z_MIN,
    NUT_RESET_POSE_RANGE,
    NUT_REST_SIZE_OPENARM,
    make_bolt_fixture,
    make_nut_rest,
    make_nut_target,
)
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.planning.openarm_nut_arm import home_joint_pos
from simulation_rl_infra.robots import install_arm_control, spawn_robot
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


def install_openarm_nut_thread_scene(cfg) -> None:
    """场景、开局姿态和复位。不安装奖励或成功终止。"""
    cfg.task_name = "nut_thread"
    cfg.robot_asset_id = "openarm_bi"
    cfg.default_instruction = (
        "Factory-style nut thread: hold the M16 nut in the right gripper, align to the bolt tip, "
        "then press and rotate to engage the first threads."
    )
    spawn_robot(cfg, cfg.robot_asset_id)
    # 右爪开局就停在螺母正上方。继承的 reach 事件会把关节乘到 0.5–1.5 倍，路点会对不上。
    jp = {
        k: v
        for k, v in cfg.scene.robot.init_state.joint_pos.items()
        if k not in ("openarm_left_joint.*", "openarm_right_joint.*")
    }
    jp.update(home_joint_pos())
    cfg.scene.robot.init_state.joint_pos = jp
    if hasattr(cfg.events, "reset_robot_joints"):
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.scene.env_spacing = 2.5
    install_arm_control(cfg, cfg.robot_asset_id)
    # M16 对边 24 mm。指关节 13 mm 时两指腹间距约 24 mm。
    _nut_w = 0.013
    cfg.actions.left_gripper_action.close_command_expr = {"openarm_left_finger_joint.*": _nut_w}
    cfg.actions.right_gripper_action.close_command_expr = {"openarm_right_finger_joint.*": _nut_w}

    # 深色垫台：对齐 Franka 黑台对比度，突出黄螺母/螺栓
    if getattr(cfg.scene, "stand", None) is not None and getattr(cfg.scene.stand, "spawn", None) is not None:
        cfg.scene.stand.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.10, 0.10, 0.11), roughness=0.55
        )
    # 螺栓、螺母分开摆。两者都落在右臂能竖直朝下够到的区域。
    px, py, pz = BOLT_INIT_POS_OPENARM
    sx, sy, sz = BOLT_PEDESTAL_OPENARM
    cfg.scene.bolt_pedestal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BoltPedestal",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(px, py, pz - 0.5 * sz)),
        spawn=sim_utils.CuboidCfg(
            size=(sx, sy, sz),
            collision_props=collision_props(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.88, 0.88, 0.86), roughness=0.5),
        ),
    )
    nx, ny, nz = NUT_INIT_POS_OPENARM
    rx, ry, rz = NUT_REST_SIZE_OPENARM
    nut_bottom = nz + NUT_MESH_Z_MIN
    cfg.scene.nut_rest = make_nut_rest((nx, ny, nut_bottom - 0.5 * rz), (rx, ry, rz))
    cfg.scene.bolt = make_bolt_fixture()
    cfg.scene.bolt.init_state.pos = list(BOLT_INIT_POS_OPENARM)
    cfg.scene.object = make_nut_target()
    cfg.scene.object.init_state.pos = list(NUT_INIT_POS_OPENARM)
    cfg.scene.object.init_state.rot = (0.0, 0.0, 0.0, 1.0)
    if hasattr(cfg.scene, "bolt_head"):
        cfg.scene.bolt_head = None  # type: ignore
    # 抓取路点按螺母平移重算。托台用同一次平移，对准和旋入仍对着固定螺栓。
    cfg.events.reset_object_position = EventTerm(
        func=l_mdp.reset_nut_with_rest,
        mode="reset",
        params={
            "pose_range": dict(NUT_RESET_POSE_RANGE),
            "nut_cfg": SceneEntityCfg("object"),
            "rest_cfg": SceneEntityCfg("nut_rest"),
        },
    )


@configclass
class OpenArmNutThreadEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "nut_thread"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = (
        "Factory-style nut thread: hold the M16 nut in the right gripper, align to the bolt tip, "
        "then press and rotate to engage the first threads."
    )

    def __post_init__(self):
        super().__post_init__()
        install_openarm_nut_thread_scene(self)
        self.scene.num_envs = 64
        self.episode_length_s = 18.0
        apply_task_rl(self, task="nut_thread", robot="openarm")


@configclass
class OpenArmNutThreadEnvCfg_PLAY(OpenArmNutThreadEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
