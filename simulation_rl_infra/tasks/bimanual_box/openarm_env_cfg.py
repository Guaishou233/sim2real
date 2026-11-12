"""OpenArm 双臂搬物流箱。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from simulation_rl_infra.assets.objects import (
    OPENARM_BOX_STAND_TOP,
    OPENARM_LOGISTICS_BOX_SPEC,
    make_logistics_box,
)
from simulation_rl_infra.planning.openarm_box_arm import home_joint_pos
from simulation_rl_infra.robots import install_arm_control, spawn_robot
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


def install_openarm_bimanual_box_scene(cfg) -> None:
    """场景、开局姿态和复位。不安装奖励或成功终止。"""
    cfg.task_name = "bimanual_box"
    cfg.robot_asset_id = "openarm_bi"
    cfg.default_instruction = "Use both OpenArm arms to lift the logistics box and place it at the target."
    spawn_robot(cfg, cfg.robot_asset_id)
    # 开局停在箱侧上方。零位手臂会落进加高垫台。复制 dict，避免写回共享默认姿态。
    jp = {
        k: v
        for k, v in cfg.scene.robot.init_state.joint_pos.items()
        if k not in ("openarm_left_joint.*", "openarm_right_joint.*")
    }
    jp.update(home_joint_pos())
    jp["openarm_left_finger_joint.*"] = 0.044
    jp["openarm_right_finger_joint.*"] = 0.044
    cfg.scene.robot.init_state.joint_pos = jp
    if hasattr(cfg.events, "reset_robot_joints"):
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.scene.env_spacing = 3.0
    install_arm_control(cfg, cfg.robot_asset_id, stand_top_z=OPENARM_BOX_STAND_TOP)

    cfg.scene.object = make_logistics_box(spec=OPENARM_LOGISTICS_BOX_SPEC)
    cfg.events.reset_object_position = EventTerm(
        func=l_mdp.reset_root_state_spread,
        mode="reset",
        params={
            # 抓取段掌根按复位后的箱心重算。肩关节在抓取角上已经贴着限位，
            # 左右只能跟 4 mm；前后最多 3 cm，抽样落在外侧，至少约 2.1 cm。
            # 放置段仍去固定落点。
            "pose_range": {"x": (-0.03, 0.03), "y": (-0.004, 0.004), "z": (0.0, 0.0)},
            "velocity_range": {},
            "min_fraction": 0.7,
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class OpenArmBimanualBoxEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "bimanual_box"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = "Use both OpenArm arms to lift the logistics box and place it at the target."

    def __post_init__(self):
        super().__post_init__()
        install_openarm_bimanual_box_scene(self)
        self.scene.num_envs = 64
        self.episode_length_s = 28.0
        apply_task_rl(self, task="bimanual_box", robot="openarm")


@configclass
class OpenArmBimanualBoxEnvCfg_PLAY(OpenArmBimanualBoxEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
