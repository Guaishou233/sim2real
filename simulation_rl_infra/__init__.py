"""传送带翻箱仿真：USD 场景、机器人关节控制与 RLinf Online PPO 接入。"""

from __future__ import annotations

from .version import __version__

__all__ = ["__version__", "register_tasks"]


def register_tasks() -> None:
    """显式注册 Gym 任务（需要 gymnasium / isaaclab 环境）。"""
    from . import tasks as _tasks  # noqa: F401
