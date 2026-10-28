"""双 Piper 搬物流箱。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from simulation_rl_infra.assets.objects import PIPER_LOGISTICS_BOX_SPEC, make_logistics_box
from simulation_rl_infra.robots.piper_cfg import PIPER_BI_HIGH_PD_CFG
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_piper_bi_actions
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


@configclass
class PiperBimanualBoxEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "bimanual_box"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "Use both Piper arms to lift the logistics box and place it at the target."

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = PIPER_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 32
        self.scene.env_spacing = 3.0
        self.episode_length_s = 24.0
        apply_piper_bi_actions(self)

        self.scene.object = make_logistics_box(spec=PIPER_LOGISTICS_BOX_SPEC)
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
        apply_task_rl(self, task="bimanual_box", robot="piper")


@configclass
class PiperBimanualBoxEnvCfg_PLAY(PiperBimanualBoxEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
