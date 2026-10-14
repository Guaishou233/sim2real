"""OpenArm 双臂软包装袋抬升（可变形软袋）。"""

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
import isaaclab.envs.mdp as base_mdp

from simulation_rl_infra.assets.objects import make_soft_bag
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_openarm_bi_actions, disable_command_debug_vis


@configclass
class SoftLiftActionsCfg(ReachActionsCfg):
    left_arm_action: ActionTerm = None  # type: ignore
    right_arm_action: ActionTerm = None  # type: ignore
    left_gripper_action: ActionTerm = None  # type: ignore
    right_gripper_action: ActionTerm = None  # type: ignore


@configclass
class OpenArmSoftLiftEnvCfg(OpenArmReachEnvCfg):
    """双臂协同抓取可变形软包装袋并抬升。"""

    task_name: str = "soft_lift"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = "Use both arms to grasp the soft packaging bag and lift it carefully."
    actions: SoftLiftActionsCfg = SoftLiftActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPENARM_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.episode_length_s = 18.0
        # deformable 不支持 replicate physics
        self.scene.replicate_physics = False
        apply_openarm_bi_actions(self)
        disable_command_debug_vis(self)

        self.scene.object = make_soft_bag()
        self.observations.policy.object_position = ObsTerm(func=l_mdp.object_position_in_robot_root_frame)
        self.rewards.dual_grasp = RewTerm(
            func=l_mdp.dual_grasp_proxy,
            params={"left_body": "openarm_left_hand", "right_body": "openarm_right_hand", "reach_threshold": 0.18},
            weight=6.0,
        )
        self.rewards.bag_lift = RewTerm(func=l_mdp.object_is_lifted, params={"minimal_height": 0.28}, weight=14.0)
        self.terminations.success = DoneTerm(func=l_mdp.object_lifted, params={"minimal_height": 0.30})
        self.events.reset_object_position = EventTerm(
            func=base_mdp.reset_nodal_state_uniform,
            mode="reset",
            params={
                "position_range": {"x": (-0.04, 0.04), "y": (-0.06, 0.06), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )


@configclass
class OpenArmSoftLiftEnvCfg_PLAY(OpenArmSoftLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2
        self.observations.policy.enable_corruption = False
