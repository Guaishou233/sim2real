"""Isaac Lab 3 启动辅助。

脚本用 ``isaaclab.app.launch_simulation``，不用已弃用的 ``AppLauncher``。
Lab 3 去掉了 ``--headless``、``--enable_cameras`` 和 ``isaaclab.sh``。
无界面是默认行为；要开视口传 ``--viz kit``。相机渲染在解析参数后写
``args.enable_cameras = True``。
"""

from __future__ import annotations

import sys

_DROPPED = {"--headless", "--enable_cameras"}


def install_lab3_cli(argv: list[str] | None = None) -> bool:
    """从命令行去掉 Lab 2 已删除的启动参数。

    返回值表示调用方是否写了 ``--enable_cameras``。``--cpu`` 改成 ``--device cpu``。
    """
    source = list(sys.argv[1:] if argv is None else argv)
    enable_cameras = False
    cleaned: list[str] = []
    index = 0
    while index < len(source):
        token = source[index]
        if token == "--enable_cameras":
            enable_cameras = True
        elif token == "--cpu":
            cleaned.extend(["--device", "cpu"])
        elif token not in _DROPPED:
            cleaned.append(token)
        index += 1
    if argv is None:
        sys.argv = [sys.argv[0], *cleaned]
    return enable_cameras


def register_external_tasks() -> list[str]:
    """RSL-RL ``--external_callback``：在解析 Gym 任务前注册本仓库环境。"""
    from simulation_rl_infra import register_tasks

    register_tasks()
    return []
