"""遥操和脚本演示共用的桌面配置骨架。

没有奖励、终止、课程或指令管理器。具体线路再标明自己的环境类。
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from simulation_rl_infra.tasks.common.tabletop_env_cfg import (
    BimanualTabletopActionsCfg,
    BimanualTabletopEventCfg,
    BimanualTabletopObservationsCfg,
    BimanualTabletopSceneCfg,
)


@configclass
class InteractionTabletopEnvCfg(ManagerBasedEnvCfg):
    """单环境桌面交互。子类决定实际构造的环境类。"""

    scene: BimanualTabletopSceneCfg = BimanualTabletopSceneCfg(num_envs=1, env_spacing=2.5)
    observations: BimanualTabletopObservationsCfg = BimanualTabletopObservationsCfg()
    actions: BimanualTabletopActionsCfg = BimanualTabletopActionsCfg()
    events: BimanualTabletopEventCfg = BimanualTabletopEventCfg()

    task_name: str = ""
    robot_asset_id: str = ""
    default_instruction: str = ""
    line: str = ""

    def __post_init__(self):
        self.decimation = 2
        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(3.5, 3.5, 3.5), lookat=(0.0, 0.0, 0.0))


@configclass
class TeleopTabletopEnvCfg(InteractionTabletopEnvCfg):
    """旧的桌面遥操配置。键盘遥操现在打开场景 USD，不再实例化这个配置。"""

    class_type: type | str = "simulation_rl_infra.envs.teleop_env:ManagerBasedTeleEnv"
    line: str = "teleop"


@configclass
class ScriptedTabletopEnvCfg(InteractionTabletopEnvCfg):
    """策略脚本演示。对应 ``ManagerBasedScriptedEnv``。"""

    class_type: type | str = "simulation_rl_infra.envs.scripted_env:ManagerBasedScriptedEnv"
    line: str = "scripted"
