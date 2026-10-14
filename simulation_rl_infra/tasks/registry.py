"""任务 ID 表（无 Isaac / pxr 依赖）。"""

from __future__ import annotations

# 兼容旧键：默认指向 OpenArm 双臂
TASK_ENV_IDS = {
    "pick_place": "SimRL-Infra-PickPlace-OpenArm-v0",
    "pick_place_ik": "SimRL-Infra-PickPlace-OpenArm-v0",
    "bimanual_box": "SimRL-Infra-BimanualBox-OpenArm-v0",
    "soft_lift": "SimRL-Infra-SoftLift-OpenArm-v0",
    "nut_thread": "SimRL-Infra-NutThread-OpenArm-v0",
}

# robot × task → gym id（全部双臂）
TASK_ROBOT_ENV_IDS = {
    ("pick_place", "openarm"): "SimRL-Infra-PickPlace-OpenArm-v0",
    ("pick_place", "piper"): "SimRL-Infra-PickPlace-Piper-v0",
    ("bimanual_box", "openarm"): "SimRL-Infra-BimanualBox-OpenArm-v0",
    ("bimanual_box", "piper"): "SimRL-Infra-BimanualBox-Piper-v0",
    ("soft_lift", "openarm"): "SimRL-Infra-SoftLift-OpenArm-v0",
    ("soft_lift", "piper"): "SimRL-Infra-SoftLift-Piper-v0",
    ("nut_thread", "openarm"): "SimRL-Infra-NutThread-OpenArm-v0",
    ("nut_thread", "piper"): "SimRL-Infra-NutThread-Piper-v0",
}

ROBOTS = ("openarm", "piper")
TASKS = ("pick_place", "bimanual_box", "soft_lift", "nut_thread")

BUSINESS_NUT_THREAD_ENV_ID = "SimRL-Infra-NutThread-OpenArm-v0"
FORGE_NUT_THREAD_ENV_ID = "Isaac-Forge-NutThread-Direct-v0"


def resolve_env_id(task: str, robot: str = "openarm") -> str:
    key = (task, robot)
    if key not in TASK_ROBOT_ENV_IDS:
        raise KeyError(f"Unknown task/robot pair {key}, expect one of {list(TASK_ROBOT_ENV_IDS)}")
    return TASK_ROBOT_ENV_IDS[key]
