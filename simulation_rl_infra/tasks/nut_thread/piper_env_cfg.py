"""松灵 Piper 双臂精密拧螺丝（Factory M16 资产 + Franka 同款交互）。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg

from simulation_rl_infra.sim_schema import collision_props

from simulation_rl_infra.assets.objects import (
    BOLT_INIT_POS_PIPER,
    BOLT_PEDESTAL_PIPER,
    NUT_INIT_POS_PIPER,
    NUT_MESH_Z_MIN,
    NUT_RESET_POSE_RANGE,
    NUT_REST_SIZE_PIPER,
    make_bolt_fixture,
    make_nut_rest,
    make_nut_target,
)
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.robots import install_arm_control, spawn_robot
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


def install_piper_nut_thread_scene(cfg) -> None:
    """场景、开局姿态和复位。不安装奖励或成功终止。"""
    cfg.task_name = "nut_thread"
    cfg.robot_asset_id = "piper_bi"
    cfg.default_instruction = (
        "Factory-style nut thread: hold the M16 nut in the left gripper (Piper reach), align to the bolt tip, "
        "then press and rotate to engage the first threads."
    )
    spawn_robot(cfg, cfg.robot_asset_id)
    cfg.scene.env_spacing = 2.5
    install_arm_control(cfg, cfg.robot_asset_id)
    # M16 对边 24 mm。指腹几乎在关节原点上，±12.5 mm 是 25 mm 间隙：
    # 贴住对边，又不会嵌进螺母，避免移动时穿模把螺母弹出指缝。
    _nut_w = 0.0125
    cfg.actions.left_gripper_action.close_command_expr = {
        "left_joint7": _nut_w,
        "left_joint8": -_nut_w,
    }
    cfg.actions.right_gripper_action.close_command_expr = {
        "right_joint7": _nut_w,
        "right_joint8": -_nut_w,
    }

    # 深色垫台：对齐 Franka 黑台对比度
    if getattr(cfg.scene, "stand", None) is not None and getattr(cfg.scene.stand, "spawn", None) is not None:
        cfg.scene.stand.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.10, 0.10, 0.11), roughness=0.55
        )
    # 螺栓、螺母分开摆。两者都落在左臂能竖直朝下够到的区域。
    px, py, pz = BOLT_INIT_POS_PIPER
    sx, sy, sz = BOLT_PEDESTAL_PIPER
    cfg.scene.bolt_pedestal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BoltPedestal",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(px, py, pz - 0.5 * sz)),
        spawn=sim_utils.CuboidCfg(
            size=(sx, sy, sz),
            collision_props=collision_props(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.88, 0.88, 0.86), roughness=0.5),
        ),
    )
    nx, ny, nz = NUT_INIT_POS_PIPER
    rx, ry, rz = NUT_REST_SIZE_PIPER
    # 顶面贴住网格底面（根 + NUT_MESH_Z_MIN），底面落在垫台上。
    nut_bottom = nz + NUT_MESH_Z_MIN
    cfg.scene.nut_rest = make_nut_rest((nx, ny, nut_bottom - 0.5 * rz), (rx, ry, rz))
    cfg.scene.bolt = make_bolt_fixture()
    cfg.scene.bolt.init_state.pos = list(BOLT_INIT_POS_PIPER)
    cfg.scene.object = make_nut_target()
    cfg.scene.object.init_state.pos = list(NUT_INIT_POS_PIPER)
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
class PiperNutAlignEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "nut_thread"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = (
        "Factory-style nut thread: hold the M16 nut in the left gripper (Piper reach), align to the bolt tip, "
        "then press and rotate to engage the first threads."
    )

    def __post_init__(self):
        super().__post_init__()
        install_piper_nut_thread_scene(self)
        self.scene.num_envs = 32
        self.episode_length_s = 18.0
        apply_task_rl(self, task="nut_thread", robot="piper")


@configclass
class PiperNutAlignEnvCfg_PLAY(PiperNutAlignEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
