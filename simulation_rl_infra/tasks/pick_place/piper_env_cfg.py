"""松灵 Piper 双臂 Pick & Place。"""

from __future__ import annotations

from dataclasses import replace

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.reach.config.openarm.bimanual.joint_pos_env_cfg import (
    OpenArmReachEnvCfg,
)
from isaaclab_tasks.manager_based.manipulation.reach.config.openarm.bimanual.reach_openarm_bi_env_cfg import (
    ActionsCfg as ReachActionsCfg,
)

from simulation_rl_infra.assets.objects import (
    PICK_BIN_XY_PIPER,
    PICK_BIN_Z,
    PICK_SUGAR_XY_PIPER,
    SUGAR_BOX_SPEC,
    make_pick_object,
    make_place_bin,
)
from simulation_rl_infra.robots.piper_cfg import PIPER_BI_HIGH_PD_CFG
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_piper_bi_actions, disable_command_debug_vis


@configclass
class PiperBiPickActionsCfg(ReachActionsCfg):
    left_arm_action: ActionTerm = None  # type: ignore
    right_arm_action: ActionTerm = None  # type: ignore
    left_gripper_action: ActionTerm = None  # type: ignore
    right_gripper_action: ActionTerm = None  # type: ignore


@configclass
class PiperPickPlaceEnvCfg(OpenArmReachEnvCfg):
    task_name: str = "pick_place"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "Use dual Piper arms to pick the sugar box and place it into the bin."
    actions: PiperBiPickActionsCfg = PiperBiPickActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = PIPER_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 左臂开局即为顶抓：夹爪在糖盒（偏 +Y）上方朝下，开口沿贴台面的 5 cm 短边。
        # 复制 dict，避免写回共享的 PIPER_BI 默认姿态。
        jp = dict(self.scene.robot.init_state.joint_pos)
        jp.update(
            {
                # 开局顶抓：爪在糖盒(+Y)上方，joint4/6 锁朝下+短边开口
                "left_joint1": -0.12,
                "left_joint2": 1.00,
                "left_joint3": -1.10,
                "left_joint4": 1.40,
                "left_joint5": 0.15,
                "left_joint6": 1.57,
            }
        )
        self.scene.robot.init_state.joint_pos = jp
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.episode_length_s = 20.0
        apply_piper_bi_actions(self)
        disable_command_debug_vis(self)

        # 短臂可达：糖盒直接摆在左爪舒适区，不再依赖 scripted 特权拉近
        iz = float(SUGAR_BOX_SPEC.init_pos[2])
        pz = float(SUGAR_BOX_SPEC.place_pos[2])
        self.scene.object = make_pick_object(
            spec=replace(
                SUGAR_BOX_SPEC,
                init_pos=(PICK_SUGAR_XY_PIPER[0], PICK_SUGAR_XY_PIPER[1], iz),
                place_pos=(PICK_BIN_XY_PIPER[0], PICK_BIN_XY_PIPER[1], pz),
            )
        )
        self.scene.place_bin = make_place_bin(
            pos=(PICK_BIN_XY_PIPER[0], PICK_BIN_XY_PIPER[1], PICK_BIN_Z)
        )
        self.observations.policy.object_position = ObsTerm(func=l_mdp.object_position_in_robot_root_frame)
        # 竖放糖盒中心≈0.23；抬升判定略高于静置高度
        self.rewards.box_lift = RewTerm(func=l_mdp.object_is_lifted, params={"minimal_height": 0.30}, weight=10.0)
        self.terminations.success = DoneTerm(
            func=l_mdp.object_placed_absolute,
            params={
                "target_x": PICK_BIN_XY_PIPER[0],
                "target_y": PICK_BIN_XY_PIPER[1],
                "xy_threshold": 0.18,
                "height_max": 0.45,
            },
        )
        # 复位抖动收窄，避免短臂够不着
        self.events.reset_object_position = EventTerm(
            func=l_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )


@configclass
class PiperPickPlaceEnvCfg_PLAY(PiperPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
