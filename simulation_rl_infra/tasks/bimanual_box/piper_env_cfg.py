"""双 Piper 搬物流箱。"""

from __future__ import annotations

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

from simulation_rl_infra.assets.objects import PIPER_LOGISTICS_BOX_SPEC, make_logistics_box
from simulation_rl_infra.robots.piper_cfg import PIPER_BI_HIGH_PD_CFG
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_piper_bi_actions, disable_command_debug_vis


@configclass
class PiperBiActionsCfg(ReachActionsCfg):
    left_arm_action: ActionTerm = None  # type: ignore
    right_arm_action: ActionTerm = None  # type: ignore
    left_gripper_action: ActionTerm = None  # type: ignore
    right_gripper_action: ActionTerm = None  # type: ignore


@configclass
class PiperBimanualBoxEnvCfg(OpenArmReachEnvCfg):
    task_name: str = "bimanual_box"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "Use both Piper arms to lift the logistics box and place it at the target."
    actions: PiperBiActionsCfg = PiperBiActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = PIPER_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 32
        self.scene.env_spacing = 3.0
        self.episode_length_s = 24.0
        apply_piper_bi_actions(self)
        disable_command_debug_vis(self)

        self.scene.object = make_logistics_box(spec=PIPER_LOGISTICS_BOX_SPEC)
        self.observations.policy.object_position = ObsTerm(func=l_mdp.object_position_in_robot_root_frame)
        self.rewards.dual_grasp = RewTerm(
            func=l_mdp.dual_grasp_proxy,
            params={"left_body": "left_link6", "right_body": "right_link6"},
            weight=8.0,
        )
        self.rewards.height_align = RewTerm(
            func=l_mdp.bimanual_height_alignment,
            params={"left_body": "left_link6", "right_body": "right_link6"},
            weight=2.0,
        )
        self.rewards.box_lift = RewTerm(func=l_mdp.object_is_lifted, params={"minimal_height": 0.42}, weight=12.0)
        self.rewards.tilt_penalty = RewTerm(func=l_mdp.box_tilt_penalty, weight=-2.0)
        self.terminations.success = DoneTerm(
            func=l_mdp.bimanual_box_success,
            params={
                "left_body": "left_link6",
                "right_body": "right_link6",
                "target_height": 0.42,
                "target_x": PIPER_LOGISTICS_BOX_SPEC.place_pos[0],
                "target_y": PIPER_LOGISTICS_BOX_SPEC.place_pos[1],
                "xy_threshold": 0.10,
                "reach_threshold": 0.16,
            },
        )
        self.events.reset_object_position = EventTerm(
            func=l_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                # 伸直腕的路点按箱子中心标定，复位不要再把它随机挪开。
                "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )


@configclass
class PiperBimanualBoxEnvCfg_PLAY(PiperBimanualBoxEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
