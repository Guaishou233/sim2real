"""RL、脚本演示、遥操三条环境构建线路。

三条线路共用 ``envs.scene``：读任务 USD，用 ``SimulationContext`` +
``InteractiveScene`` 重建，物理场景按 USD 的 ``PhysicsScene`` 对齐。
"""

from simulation_rl_infra.envs.build import (
    build_scripted_cfg,
    build_teleop_cfg,
    load_rl_cfg,
    make_rl_env,
    make_scripted_env,
    make_teleop_env,
)
from simulation_rl_infra.envs.scene import SceneRuntime, open_scene, read_scene, resolve_scene_usd

__all__ = [
    "SceneRuntime",
    "build_scripted_cfg",
    "build_teleop_cfg",
    "load_rl_cfg",
    "make_rl_env",
    "make_scripted_env",
    "make_teleop_env",
    "open_scene",
    "read_scene",
    "resolve_scene_usd",
]
