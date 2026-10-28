"""OpenArm 双臂软包装袋抬升（可变形软袋）。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.openarm import OPENARM_BI_HIGH_PD_CFG
import isaaclab.envs.mdp as base_mdp

from simulation_rl_infra.assets.objects import make_soft_bag
from simulation_rl_infra.tasks.common.bimanual import apply_openarm_bi_actions
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


@configclass
class OpenArmSoftLiftEnvCfg(BimanualTabletopEnvCfg):
    """双臂协同抓取可变形软包装袋并抬升。"""

    task_name: str = "soft_lift"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = "Use both arms to grasp the soft packaging bag and lift it carefully."

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPENARM_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.episode_length_s = 18.0
        # deformable 不支持 replicate physics
        self.scene.replicate_physics = False
        apply_openarm_bi_actions(self)

        self.scene.object = make_soft_bag()
        self.events.reset_object_position = EventTerm(
            func=base_mdp.reset_nodal_state_uniform,
            mode="reset",
            params={
                "position_range": {"x": (-0.04, 0.04), "y": (-0.06, 0.06), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )
        apply_task_rl(self, task="soft_lift", robot="openarm")


@configclass
class OpenArmSoftLiftEnvCfg_PLAY(OpenArmSoftLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2
        self.observations.policy.enable_corruption = False
