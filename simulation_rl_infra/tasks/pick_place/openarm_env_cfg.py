"""OpenArm 双臂 Pick & Place（右手主抓，左手协同护持）。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.utils import configclass
from isaaclab_assets.robots.openarm import OPENARM_BI_HIGH_PD_CFG
from isaaclab_tasks.manager_based.manipulation.reach.config.openarm.bimanual.joint_pos_env_cfg import (
    OpenArmReachEnvCfg,
)
from isaaclab_tasks.manager_based.manipulation.reach.config.openarm.bimanual.reach_openarm_bi_env_cfg import (
    ActionsCfg as ReachActionsCfg,
)

from simulation_rl_infra.assets.objects import PICK_BIN_XY, make_pick_object, make_place_bin
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_openarm_bi_actions, disable_command_debug_vis


@configclass
class BiPickPlaceActionsCfg(ReachActionsCfg):
    left_arm_action: ActionTerm = None  # type: ignore
    right_arm_action: ActionTerm = None  # type: ignore
    left_gripper_action: ActionTerm = None  # type: ignore
    right_gripper_action: ActionTerm = None  # type: ignore


@configclass
class OpenArmPickPlaceEnvCfg(OpenArmReachEnvCfg):
    task_name: str = "pick_place"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = "Use the dual OpenArm to pick the sugar box and place it into the bin."
    actions: BiPickPlaceActionsCfg = BiPickPlaceActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPENARM_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 64
        self.scene.env_spacing = 2.5
        self.episode_length_s = 20.0
        apply_openarm_bi_actions(self)
        disable_command_debug_vis(self)

        # juyue 风格：黄糖盒 + 白色放置盒
        self.scene.object = make_pick_object()
        self.scene.place_bin = make_place_bin()
        self.observations.policy.object_position = ObsTerm(func=l_mdp.object_position_in_robot_root_frame)
        # 竖放糖盒中心≈0.23；抬升判定略高于静置高度
        self.rewards.box_lift = RewTerm(func=l_mdp.object_is_lifted, params={"minimal_height": 0.30}, weight=10.0)
        self.rewards.place_bonus = RewTerm(
            func=l_mdp.object_is_lifted, params={"minimal_height": 0.26}, weight=1.0
        )
        self.terminations.success = DoneTerm(
            func=l_mdp.object_placed_absolute,
            params={
                "target_x": PICK_BIN_XY[0],
                "target_y": PICK_BIN_XY[1],
                "xy_threshold": 0.16,
                "height_max": 0.45,
            },
        )
        self.events.reset_object_position = EventTerm(
            func=l_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.05, 0.05), "y": (-0.08, 0.08), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )


@configclass
class OpenArmPickPlaceEnvCfg_PLAY(OpenArmPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False


# 兼容旧 IK-Rel 入口名：指向双臂 PLAY 配置
OpenArmPickPlaceIKRelEnvCfg = OpenArmPickPlaceEnvCfg
OpenArmPickPlaceIKRelEnvCfg_PLAY = OpenArmPickPlaceEnvCfg_PLAY
