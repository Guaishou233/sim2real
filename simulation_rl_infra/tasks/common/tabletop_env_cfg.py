"""双臂桌面环境基类。

只提供机器人槽位、左右臂关节位置动作、关节观测和仿真步长。
没有随机末端目标，也不引用 Isaac Lab Reach 的指令名或奖励项。
具体任务继承后设置机器人、物体、奖励和成功条件。
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from simulation_rl_infra.tasks import mdp as l_mdp

from .bimanual import openarm_bi_joint_lists

_LEFT_JOINTS, _RIGHT_JOINTS = openarm_bi_joint_lists()


@configclass
class BimanualTabletopSceneCfg(InteractiveSceneCfg):
    """机器人由 spawn_robot 填上。桌面、垫台和灯光由 install_arm_control 装入。"""

    robot: object = None


@configclass
class BimanualTabletopActionsCfg:
    """左右臂关节位置 + 双手夹爪。关节名由 install_arm_control 按机型填入。"""

    left_arm_action: object = None
    right_arm_action: object = None
    left_gripper_action: object = None
    right_gripper_action: object = None


@configclass
class BimanualTabletopObservationsCfg:
    """策略观测从关节状态开始。物体、末端和目标由任务追加。"""

    @configclass
    class PolicyCfg(ObsGroup):
        left_joint_pos = ObsTerm(
            func=l_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        right_joint_pos = ObsTerm(
            func=l_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_RIGHT_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        left_joint_vel = ObsTerm(
            func=l_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        right_joint_vel = ObsTerm(
            func=l_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_RIGHT_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        left_actions = ObsTerm(func=l_mdp.last_action, params={"action_name": "left_arm_action"})
        right_actions = ObsTerm(func=l_mdp.last_action, params={"action_name": "right_arm_action"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class BimanualTabletopEventCfg:
    """开局关节保持默认姿态。任务若依赖脚本演示的 home 角，不要再把关节随机放大。"""

    reset_robot_joints = EventTerm(
        func=l_mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class BimanualTabletopRewardsCfg:
    """只有动作平滑惩罚。任务奖励由 apply_task_rl 或任务自己加入。"""

    action_rate = RewTerm(func=l_mdp.action_rate_l2, weight=-1.0e-4)
    left_joint_vel = RewTerm(
        func=l_mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_JOINTS)},
    )
    right_joint_vel = RewTerm(
        func=l_mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_RIGHT_JOINTS)},
    )


@configclass
class BimanualTabletopTerminationsCfg:
    time_out = DoneTerm(func=l_mdp.time_out, time_out=True)


@configclass
class EmptyMdpCfg:
    """占位。CommandManager / CurriculumManager 不能接收 None。"""


@configclass
class BimanualTabletopEnvCfg(ManagerBasedRLEnvCfg):
    """新的桌面双臂任务继承这个类，而不是 Isaac Lab 的 Reach。"""

    scene: BimanualTabletopSceneCfg = BimanualTabletopSceneCfg(num_envs=64, env_spacing=2.5)
    observations: BimanualTabletopObservationsCfg = BimanualTabletopObservationsCfg()
    actions: BimanualTabletopActionsCfg = BimanualTabletopActionsCfg()
    events: BimanualTabletopEventCfg = BimanualTabletopEventCfg()
    rewards: BimanualTabletopRewardsCfg = BimanualTabletopRewardsCfg()
    terminations: BimanualTabletopTerminationsCfg = BimanualTabletopTerminationsCfg()
    commands: EmptyMdpCfg = EmptyMdpCfg()
    curriculum: EmptyMdpCfg = EmptyMdpCfg()

    episode_length_s = 20.0

    def __post_init__(self):
        self.decimation = 2
        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(3.5, 3.5, 3.5), lookat=(0.0, 0.0, 0.0))
