"""OpenArm 双臂搬物流箱。"""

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

from simulation_rl_infra.assets.objects import (
    OPENARM_BOX_STAND_TOP,
    OPENARM_LOGISTICS_BOX_SPEC,
    make_logistics_box,
)
from simulation_rl_infra.planning.openarm_box_arm import home_joint_pos
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_openarm_bi_actions, disable_command_debug_vis


@configclass
class BimanualBoxActionsCfg(ReachActionsCfg):
    left_arm_action: ActionTerm = None  # type: ignore
    right_arm_action: ActionTerm = None  # type: ignore
    left_gripper_action: ActionTerm = None  # type: ignore
    right_gripper_action: ActionTerm = None  # type: ignore


@configclass
class OpenArmBimanualBoxEnvCfg(OpenArmReachEnvCfg):
    task_name: str = "bimanual_box"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = "Use both OpenArm arms to lift the logistics box and place it at the target."
    actions: BimanualBoxActionsCfg = BimanualBoxActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPENARM_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 开局停在箱侧上方。零位手臂会落进加高垫台。复制 dict，避免写回共享默认姿态。
        jp = {
            k: v
            for k, v in self.scene.robot.init_state.joint_pos.items()
            if k not in ("openarm_left_joint.*", "openarm_right_joint.*")
        }
        jp.update(home_joint_pos())
        jp["openarm_left_finger_joint.*"] = 0.044
        jp["openarm_right_finger_joint.*"] = 0.044
        self.scene.robot.init_state.joint_pos = jp
        if hasattr(self.events, "reset_robot_joints"):
            self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.scene.num_envs = 64
        self.scene.env_spacing = 3.0
        self.episode_length_s = 28.0
        apply_openarm_bi_actions(self, stand_top_z=OPENARM_BOX_STAND_TOP)
        disable_command_debug_vis(self)

        self.scene.object = make_logistics_box(spec=OPENARM_LOGISTICS_BOX_SPEC)
        self.observations.policy.object_position = ObsTerm(func=l_mdp.object_position_in_robot_root_frame)
        self.rewards.dual_grasp = RewTerm(
            func=l_mdp.dual_grasp_proxy,
            params={"left_body": "openarm_left_hand", "right_body": "openarm_right_hand"},
            weight=8.0,
        )
        self.rewards.height_align = RewTerm(
            func=l_mdp.bimanual_height_alignment,
            params={"left_body": "openarm_left_hand", "right_body": "openarm_right_hand"},
            weight=2.0,
        )
        self.rewards.box_lift = RewTerm(func=l_mdp.object_is_lifted, params={"minimal_height": 0.46}, weight=12.0)
        self.rewards.tilt_penalty = RewTerm(func=l_mdp.box_tilt_penalty, weight=-2.0)
        self.terminations.success = DoneTerm(
            func=l_mdp.bimanual_box_success,
            params={
                "left_body": "openarm_left_hand",
                "right_body": "openarm_right_hand",
                "target_height": 0.46,
                "target_x": OPENARM_LOGISTICS_BOX_SPEC.place_pos[0],
                "target_y": OPENARM_LOGISTICS_BOX_SPEC.place_pos[1],
                "xy_threshold": 0.10,
                "reach_threshold": 0.16,
            },
        )
        self.events.reset_object_position = EventTerm(
            func=l_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                # 掌根路点按箱子中心标定，复位不要再把它随机挪开。
                "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )


@configclass
class OpenArmBimanualBoxEnvCfg_PLAY(OpenArmBimanualBoxEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
