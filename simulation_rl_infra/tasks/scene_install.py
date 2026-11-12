"""按任务和机型安装桌面场景。

RL 和脚本演示调用这里摆机器人和物体。
键盘遥操不走这里，而是直接打开场景 USD。
奖励、终止和并行环境数量由各自的环境构建线路另外加上。
"""

from __future__ import annotations

from simulation_rl_infra.tasks.bimanual_box.openarm_env_cfg import install_openarm_bimanual_box_scene
from simulation_rl_infra.tasks.bimanual_box.piper_env_cfg import install_piper_bimanual_box_scene
from simulation_rl_infra.tasks.nut_thread.openarm_env_cfg import install_openarm_nut_thread_scene
from simulation_rl_infra.tasks.nut_thread.piper_env_cfg import install_piper_nut_thread_scene
from simulation_rl_infra.tasks.pick_place.openarm_env_cfg import install_openarm_pick_place_scene
from simulation_rl_infra.tasks.pick_place.piper_env_cfg import install_piper_pick_place_scene
from simulation_rl_infra.tasks.soft_lift.openarm_env_cfg import install_openarm_soft_lift_scene
from simulation_rl_infra.tasks.soft_lift.piper_env_cfg import install_piper_soft_lift_scene

_INSTALLERS = {
    ("pick_place", "openarm"): install_openarm_pick_place_scene,
    ("pick_place", "piper"): install_piper_pick_place_scene,
    ("bimanual_box", "openarm"): install_openarm_bimanual_box_scene,
    ("bimanual_box", "piper"): install_piper_bimanual_box_scene,
    ("soft_lift", "openarm"): install_openarm_soft_lift_scene,
    ("soft_lift", "piper"): install_piper_soft_lift_scene,
    ("nut_thread", "openarm"): install_openarm_nut_thread_scene,
    ("nut_thread", "piper"): install_piper_nut_thread_scene,
}


def install_task_scene(cfg, task: str, robot: str) -> None:
    """把该任务的机器人、物体和复位装到配置上。"""
    key = (task, robot)
    try:
        install = _INSTALLERS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown task/robot pair {key}, expect one of {list(_INSTALLERS)}") from exc
    install(cfg)
