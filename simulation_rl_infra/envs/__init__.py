"""RL、脚本演示、遥操三条环境构建线路。

加载已经写好的场景 USD 时使用 ``resolve_scenes``：先读文件，再按点击 Play 播放。
"""

from simulation_rl_infra.envs.build import (
    build_scripted_cfg,
    build_teleop_cfg,
    load_rl_cfg,
    make_rl_env,
    make_scripted_env,
    make_teleop_env,
)
from simulation_rl_infra.envs.resolve_scenes import ResolvedScene, open_scene, read_scene, resolve_scene_usd

__all__ = [
    "ResolvedScene",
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
