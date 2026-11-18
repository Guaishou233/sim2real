"""传送带翻箱仿真：USD 场景、机器人关节控制与 RLinf Online PPO 接入。"""

from __future__ import annotations

import argparse
import warnings

from .version import __version__

__all__ = ["__version__", "parse_launcher_args", "register_tasks"]


def parse_launcher_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """用 Isaac Lab 注册启动参数，将弃用写法作为命令行错误报告。"""
    from isaaclab.app import add_launcher_args

    add_launcher_args(parser)
    # Lab 3.0 的上游帮助示例仍含已弃用的视口名。
    parser._option_string_actions["--viz"].help = "选择可视化后端，例如 --viz kit、--viz none 或 --viz kit,newton_gl。"
    parser.allow_abbrev = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        try:
            return parser.parse_args()
        except DeprecationWarning as exc:
            parser.error(str(exc))


def register_tasks() -> None:
    """显式注册 Gym 任务（需要 gymnasium / isaaclab 环境）。"""
    from . import tasks as _tasks  # noqa: F401
