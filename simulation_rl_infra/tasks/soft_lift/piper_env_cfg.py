"""松灵 Piper 双臂软包装袋抬升（可变形软袋）。"""

from __future__ import annotations

from dataclasses import replace

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as base_mdp

from simulation_rl_infra.assets.objects import SOFT_BAG_SPEC, make_soft_bag
from simulation_rl_infra.robots.piper_cfg import PIPER_BI_HIGH_PD_CFG
from simulation_rl_infra.tasks.common.bimanual import apply_piper_bi_actions
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


@configclass
class PiperSoftLiftEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "soft_lift"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "Use both Piper arms to grasp the soft packaging bag and lift it."

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = PIPER_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 8
        self.scene.env_spacing = 2.5
        self.episode_length_s = 18.0
        self.scene.replicate_physics = False
        apply_piper_bi_actions(self)

        # 短臂可达：软袋直接摆在中线近端，不再依赖 scripted 特权拉近
        iz = float(SOFT_BAG_SPEC.init_pos[2])
        self.scene.object = make_soft_bag(spec=replace(SOFT_BAG_SPEC, init_pos=(0.32, 0.0, iz)))
        # 短臂：复位抖动收窄，避免物体漂出舒适区
        self.events.reset_object_position = EventTerm(
            func=base_mdp.reset_nodal_state_uniform,
            mode="reset",
            params={
                "position_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )
        apply_task_rl(self, task="soft_lift", robot="piper")


@configclass
class PiperSoftLiftEnvCfg_PLAY(PiperSoftLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2
        self.observations.policy.enable_corruption = False
