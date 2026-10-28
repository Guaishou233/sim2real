"""松灵 Piper 双臂 Pick & Place。"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from simulation_rl_infra.assets.objects import make_pick_object, make_place_bin
from simulation_rl_infra.robots.piper_cfg import PIPER_BI_HIGH_PD_CFG
from simulation_rl_infra.tasks import mdp as l_mdp
from simulation_rl_infra.tasks.common.bimanual import apply_piper_bi_actions
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


@configclass
class PiperPickPlaceEnvCfg(BimanualTabletopEnvCfg):
    task_name: str = "pick_place"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "Use dual Piper arms to pick the sugar box and place it into the bin."

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = PIPER_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 左臂开局即为顶抓：夹爪在糖盒（偏 +Y）上方朝下，开口沿贴台面的 5 cm 短边。
        # 求解过程中 joint4 可以动，这里只给开局姿态。
        # 复制 dict，避免写回共享的 PIPER_BI 默认姿态。
        jp = dict(self.scene.robot.init_state.joint_pos)
        jp.update(
            {
                # 开局顶抓：爪在糖盒(+Y)上方，尖轴朝下，开口沿短边
                "left_joint1": -0.12,
                "left_joint2": 1.00,
                "left_joint3": -1.10,
                "left_joint4": 1.40,
                "left_joint5": 0.15,
                "left_joint6": 1.57,
            }
        )
        self.scene.robot.init_state.joint_pos = jp
        # 脚本演示依赖这组开局角；继承的 reach 事件会把关节乘到 0.5–1.5 倍。
        if hasattr(self.events, "reset_robot_joints"):
            self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.episode_length_s = 20.0
        apply_piper_bi_actions(self)

        # 左臂抓取，糖盒在桌面中线左侧。
        self.scene.object = make_pick_object(side="left")
        self.scene.place_bin = make_place_bin()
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
        apply_task_rl(self, task="pick_place", robot="piper")


@configclass
class PiperPickPlaceEnvCfg_PLAY(PiperPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
