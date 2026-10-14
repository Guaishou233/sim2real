"""OpenArm 双臂精密对准（左臂固定/护持，右臂工具对准）。"""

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

from simulation_rl_infra.assets.objects import make_bolt_fixture, make_nut_target
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_openarm_bi_actions, disable_command_debug_vis


@configclass
class NutThreadActionsCfg(ReachActionsCfg):
    left_arm_action: ActionTerm = None  # type: ignore
    right_arm_action: ActionTerm = None  # type: ignore
    left_gripper_action: ActionTerm = None  # type: ignore
    right_gripper_action: ActionTerm = None  # type: ignore


@configclass
class OpenArmNutThreadEnvCfg(OpenArmReachEnvCfg):
    task_name: str = "nut_thread"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = (
        "Factory-style nut thread: hold the M16 nut in the right gripper, align to the bolt tip, "
        "then press and rotate to engage the first threads."
    )
    actions: NutThreadActionsCfg = NutThreadActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPENARM_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 64
        self.scene.env_spacing = 2.5
        self.episode_length_s = 18.0
        apply_openarm_bi_actions(self)
        disable_command_debug_vis(self)
        # 与 scripted `_nut_grip_width` 一致
        _nut_w = 0.013
        self.actions.left_gripper_action.close_command_expr = {"openarm_left_finger_joint.*": _nut_w}
        self.actions.right_gripper_action.close_command_expr = {"openarm_right_finger_joint.*": _nut_w}

        # 深色垫台：对齐 Franka 黑台对比度，突出黄螺母/螺栓
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg

        if getattr(self.scene, "stand", None) is not None and getattr(self.scene.stand, "spawn", None) is not None:
            self.scene.stand.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.10, 0.10, 0.11), roughness=0.55
            )
        # 与 Franka Factory NutThread 同款 M16 螺栓/螺母 USD
        self.scene.bolt = make_bolt_fixture()
        self.scene.object = make_nut_target()
        if hasattr(self.scene, "bolt_head"):
            self.scene.bolt_head = None  # type: ignore
        self.observations.policy.object_position = ObsTerm(func=l_mdp.object_position_in_robot_root_frame)
        self.rewards.align = RewTerm(
            func=l_mdp.ee_object_distance_reward,
            params={"std": 0.08, "ee_body": "openarm_right_hand"},
            weight=6.0,
        )
        self.terminations.success = DoneTerm(
            func=l_mdp.nut_align_success,
            params={"right_body": "openarm_right_hand", "distance_threshold": 0.05, "nut_to_bolt_threshold": 0.05},
        )
        # 螺母由脚本按 Factory held 逻辑放置，关闭随机重置以免打乱夹持
        if hasattr(self.events, "reset_object_position"):
            self.events.reset_object_position = None  # type: ignore


@configclass
class OpenArmNutThreadEnvCfg_PLAY(OpenArmNutThreadEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
