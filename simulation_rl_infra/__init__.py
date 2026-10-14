"""一期仿真基建扩展包：任务场景 / 机型适配 / RLinf / Policy 接口预留。"""

from __future__ import annotations

from .version import __version__

__all__ = ["__version__", "register_tasks"]


def register_tasks() -> None:
    """显式注册 Gym 任务（需要 gymnasium / isaaclab 环境）。"""
    from . import tasks as _tasks  # noqa: F401
