"""OpenArm 双臂 Pick & Place（右手主抓，左手协同护持）。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from simulation_rl_infra.assets.objects import SUGAR_BOX_SPEC, make_pick_object, make_place_bin
from simulation_rl_infra.planning.openarm_gripper import sugar_finger_joint
from simulation_rl_infra.robots import install_arm_control, spawn_robot
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


def install_openarm_pick_place_scene(cfg) -> None:
    """场景、开局姿态和复位。不安装奖励或成功终止。"""
    cfg.task_name = "pick_place"
    cfg.robot_asset_id = "openarm_bi"
    cfg.default_instruction = "Use the dual OpenArm to pick the sugar box and place it into the bin."
    spawn_robot(cfg, cfg.robot_asset_id)
    # 右臂开局接近顶抓：肘关节只能正向弯，零位雅可比会往负向顶到限位，指缝抬不起来。
    # 复制 dict，避免写回共享的 OPENARM_BI 默认姿态。
    jp = {
        k: v
        for k, v in cfg.scene.robot.init_state.joint_pos.items()
        if k != "openarm_right_joint.*"
    }
    jp.update(
        {
            # 肘正向弯、腕留有余量；拆腕伺服再把尖轴和开口收到顶抓
            "openarm_right_joint1": 0.6,
            "openarm_right_joint2": 0.5,
            "openarm_right_joint3": -1.2,
            "openarm_right_joint4": 1.5,
            "openarm_right_joint5": 0.2,
            "openarm_right_joint6": -0.5,
            "openarm_right_joint7": 0.0,
        }
    )
    cfg.scene.robot.init_state.joint_pos = jp
    # 脚本演示依赖这组开局角；继承的 reach 事件会把关节乘到 0.5–1.5 倍
    if hasattr(cfg.events, "reset_robot_joints"):
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.scene.env_spacing = 2.5
    install_arm_control(cfg, cfg.robot_asset_id)
    # 脚本演示的合爪动作是 −1，关节目标来自这里。收到 0 时两指腹交在中线上，
    # 糖盒短边约 45 mm，指腹会从两侧穿进盒身，抬到料箱的路上一直穿着。
    _box_w = sugar_finger_joint(SUGAR_BOX_SPEC.size_xyz[0])
    cfg.actions.left_gripper_action.close_command_expr = {"openarm_left_finger_joint.*": _box_w}
    cfg.actions.right_gripper_action.close_command_expr = {"openarm_right_finger_joint.*": _box_w}

    # juyue 风格：黄糖盒 + 白色放置盒。右臂抓取，糖盒在桌面中线右侧。
    cfg.scene.object = make_pick_object(side="right")
    cfg.scene.place_bin = make_place_bin()
    cfg.events.reset_object_position = EventTerm(
        func=l_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.05), "y": (-0.08, 0.08), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class OpenArmPickPlaceEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "pick_place"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = "Use the dual OpenArm to pick the sugar box and place it into the bin."

    def __post_init__(self):
        super().__post_init__()
        install_openarm_pick_place_scene(self)
        self.scene.num_envs = 64
        self.episode_length_s = 20.0
        apply_task_rl(self, task="pick_place", robot="openarm")


@configclass
class OpenArmPickPlaceEnvCfg_PLAY(OpenArmPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False


# 兼容旧 IK-Rel 入口名：指向双臂 PLAY 配置
OpenArmPickPlaceIKRelEnvCfg = OpenArmPickPlaceEnvCfg
OpenArmPickPlaceIKRelEnvCfg_PLAY = OpenArmPickPlaceEnvCfg_PLAY
