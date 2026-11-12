"""OpenArm 双臂软包装袋抬升（可变形软袋）。

抓取逻辑与 Piper soft_lift 对齐：中线近端摆袋、窄复位、双臂侧夹闩锁后抬升。
"""

from __future__ import annotations

from dataclasses import replace

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as base_mdp

from simulation_rl_infra.assets.objects import SOFT_BAG_SPEC, make_soft_bag
from simulation_rl_infra.robots import install_arm_control, spawn_robot
from simulation_rl_infra.tasks.common.tabletop_env_cfg import BimanualTabletopEnvCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_rl


def install_openarm_soft_lift_scene(cfg) -> None:
    """场景和复位。不安装奖励或成功终止。"""
    cfg.task_name = "soft_lift"
    cfg.robot_asset_id = "openarm_bi"
    cfg.default_instruction = "Use both arms to grasp the soft packaging bag and lift it carefully."
    spawn_robot(cfg, cfg.robot_asset_id)
    cfg.scene.env_spacing = 2.5
    # deformable 不支持 replicate physics
    cfg.scene.replicate_physics = False
    install_arm_control(cfg, cfg.robot_asset_id)

    # 与 Piper 相同：软袋摆在中线近端，scripted 双臂侧夹不再额外特权拉近
    iz = float(SOFT_BAG_SPEC.init_pos[2])
    cfg.scene.object = make_soft_bag(spec=replace(SOFT_BAG_SPEC, init_pos=(0.32, 0.0, iz)))
    cfg.events.reset_object_position = EventTerm(
        func=base_mdp.reset_nodal_state_uniform,
        mode="reset",
        params={
            "position_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class OpenArmSoftLiftEnvCfg(BimanualTabletopEnvCfg):
    """双臂协同抓取可变形软包装袋并抬升。"""

    task_name: str = "soft_lift"
    robot_asset_id: str = "openarm_bi"
    default_instruction: str = "Use both arms to grasp the soft packaging bag and lift it carefully."

    def __post_init__(self):
        super().__post_init__()
        install_openarm_soft_lift_scene(self)
        self.scene.num_envs = 16
        self.episode_length_s = 18.0
        apply_task_rl(self, task="soft_lift", robot="openarm")


@configclass
class OpenArmSoftLiftEnvCfg_PLAY(OpenArmSoftLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2
        self.observations.policy.enable_corruption = False
