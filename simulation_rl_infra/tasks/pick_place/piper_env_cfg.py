"""松灵 Piper 双臂 Pick & Place。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from simulation_rl_infra.assets.objects import make_pick_object, make_place_bin
from simulation_rl_infra.robots import install_arm_control, spawn_robot
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


def install_piper_pick_place_scene(cfg) -> None:
    """场景、开局姿态和复位。不安装奖励或成功终止。"""
    cfg.task_name = "pick_place"
    cfg.robot_asset_id = "piper_bi"
    cfg.default_instruction = "Use dual Piper arms to pick the sugar box and place it into the bin."
    spawn_robot(cfg, cfg.robot_asset_id)
    # 左臂开局即为顶抓：夹爪在糖盒（偏 +Y）上方朝下，开口沿贴台面的 5 cm 短边。
    # 求解过程中 joint4 可以动，这里只给开局姿态。
    # 复制 dict，避免写回共享的 PIPER_BI 默认姿态。
    jp = dict(cfg.scene.robot.init_state.joint_pos)
    jp.update(
        {
            # 开局顶抓：爪在糖盒(+Y)上方，尖轴朝下，开口沿短边
            "left_joint1": -0.12,
            "left_joint2": 1.00,
            "left_joint3": -1.10,
            "left_joint4": 1.40,
            "left_joint5": 0.15,
            "left_joint6": 1.57,
        }
    )
    cfg.scene.robot.init_state.joint_pos = jp
    # 脚本演示依赖这组开局角；继承的 reach 事件会把关节乘到 0.5–1.5 倍。
    if hasattr(cfg.events, "reset_robot_joints"):
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.scene.env_spacing = 2.5
    install_arm_control(cfg, cfg.robot_asset_id)

    # 左臂抓取，糖盒在桌面中线左侧。
    cfg.scene.object = make_pick_object(side="left")
    cfg.scene.place_bin = make_place_bin()
    # 复位抖动收窄，避免短臂够不着
    cfg.events.reset_object_position = EventTerm(
        func=l_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class PiperPickPlaceEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "pick_place"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "Use dual Piper arms to pick the sugar box and place it into the bin."

    def __post_init__(self):
        super().__post_init__()
        install_piper_pick_place_scene(self)
        self.scene.num_envs = 32
        self.episode_length_s = 20.0
        apply_task_rl(self, task="pick_place", robot="piper")


@configclass
class PiperPickPlaceEnvCfg_PLAY(PiperPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
