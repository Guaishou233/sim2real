"""任务 ID 表（无 Isaac / pxr 依赖）。"""

from __future__ import annotations

TASK_ENV_IDS = {
    "box_flip": "SimRL-Infra-BoxFlip-Piper-v0",
}

TASK_ROBOT_ENV_IDS = {
    ("box_flip", "piper"): "SimRL-Infra-BoxFlip-Piper-v0",
}

ROBOTS = ("piper",)
TASKS = ("box_flip",)
BOX_FLIP_ENV_ID = "SimRL-Infra-BoxFlip-Piper-v0"


def resolve_env_id(task: str, robot: str | None = None) -> str:
    """优先用任务配置里的 ``init_params.id``，旧任务回退到静态表。"""
    from simulation_rl_infra.envs.scene.catalog import load_task_config

    raw = load_task_config(task, robot)
    init = raw.get("init_params") or {}
    configured = init.get("id") or raw.get("id")
    if configured:
        return str(configured)
    key = (task, robot)
    if key not in TASK_ROBOT_ENV_IDS:
        raise KeyError(f"Unknown task/robot pair {key}, expect one of {list(TASK_ROBOT_ENV_IDS)}")
    return TASK_ROBOT_ENV_IDS[key]
