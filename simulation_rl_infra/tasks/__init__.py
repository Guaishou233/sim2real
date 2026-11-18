"""注册传送带翻快递盒 Gym 环境。"""

from __future__ import annotations

import gymnasium as gym

from simulation_rl_infra.tasks.registry import (
    BOX_FLIP_ENV_ID,
    TASK_ENV_IDS,
    TASK_ROBOT_ENV_IDS,
    resolve_env_id,
)

gym.register(
    id="SimRL-Infra-BoxFlip-Piper-v0",
    entry_point="simulation_rl_infra.envs.usd_task_env:UsdTaskEnv",
    kwargs={
        "env_cfg_entry_point": "simulation_rl_infra.tasks.box_flip.env_cfg:PiperBoxFlipEnvCfg",
    },
    disable_env_checker=True,
)

__all__ = [
    "BOX_FLIP_ENV_ID",
    "TASK_ENV_IDS",
    "TASK_ROBOT_ENV_IDS",
    "resolve_env_id",
]
