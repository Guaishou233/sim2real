"""读取场景 USD，并按 Isaac Sim 里点击 Play 的方式播放。

强化学习、策略脚本、遥操加载已经写好的场景时都走这里。
本模块不创建 Isaac Lab 的 SimulationContext，不按配置重搭场景，也不改 USD。

不启动 Kit 时只用 :func:`read_scene`。要播放时在 Kit 进程里调用 :func:`open_scene`。
"""

from simulation_rl_infra.envs.resolve_scenes.play import ResolvedScene, open_scene
from simulation_rl_infra.envs.resolve_scenes.read import (
    DriveJoint,
    PhysicsSceneFacts,
    SceneReadout,
    default_scene_usd,
    load_physics_scene,
    load_robot_drives,
    physics_scene_facts,
    read_scene,
    resolve_scene_usd,
    same_physics_scene,
    zero_mass_collision_bodies,
)

__all__ = [
    "DriveJoint",
    "PhysicsSceneFacts",
    "ResolvedScene",
    "SceneReadout",
    "default_scene_usd",
    "load_physics_scene",
    "load_robot_drives",
    "open_scene",
    "physics_scene_facts",
    "read_scene",
    "resolve_scene_usd",
    "same_physics_scene",
    "zero_mass_collision_bodies",
]
