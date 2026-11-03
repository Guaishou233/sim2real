"""双 Piper 搬物流箱。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from simulation_rl_infra.assets.objects import PIPER_LOGISTICS_BOX_SPEC, make_logistics_box
from simulation_rl_infra.robots import install_arm_control, spawn_robot
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


@configclass
class PiperBimanualBoxEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "bimanual_box"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "Use both Piper arms to lift the logistics box and place it at the target."

    def __post_init__(self):
        super().__post_init__()
        spawn_robot(self, self.robot_asset_id)
        self.scene.num_envs = 32
        self.scene.env_spacing = 3.0
        self.episode_length_s = 24.0
        install_arm_control(self, self.robot_asset_id)

        self.scene.object = make_logistics_box(spec=PIPER_LOGISTICS_BOX_SPEC)
        self.events.reset_object_position = EventTerm(
            func=l_mdp.reset_root_state_spread,
            mode="reset",
            params={
                # 抓取段腕位按复位后的箱心重算。前后最多 ±5 cm、左右 ±3 cm，
                # 抽样落在外侧，至少约 3 cm / 1.8 cm。放置段仍去中线前方。
                "pose_range": {"x": (-0.05, 0.05), "y": (-0.03, 0.03), "z": (0.0, 0.0)},
                "velocity_range": {},
                "min_fraction": 0.6,
                "asset_cfg": SceneEntityCfg("object"),
            },
        )
        apply_task_rl(self, task="bimanual_box", robot="piper")


@configclass
class PiperBimanualBoxEnvCfg_PLAY(PiperBimanualBoxEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
