#!/usr/bin/env python3
"""在 Isaac Lab 的 RSL-RL 脚本里注册本仓库任务，再训练或回放。

必须用 Isaac Lab 的 Python 启动（``isaaclab.sh -p``）。仿真 App 起来之后才注册 Gym，
避免在 Kit 启动前导入 isaaclab。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REGISTER_NEEDLE = "import isaaclab_tasks  # noqa: F401"
_REGISTER_BLOCK = (
    "import isaaclab_tasks  # noqa: F401\n"
    "import simulation_rl_infra\n"
    "simulation_rl_infra.register_tasks()\n"
)
# 训练脚本先建好运行目录并把 stdout 记到 train.log。这里让 checkpoint 写进同一个目录。
_LOG_DIR_NEEDLE = "    log_dir = os.path.join(log_root_path, log_dir)\n"
_LOG_DIR_BLOCK = (
    "    log_dir = os.path.join(log_root_path, log_dir)\n"
    "    _simrl_log_dir = os.environ.get(\"SIMRL_RSL_LOG_DIR\")\n"
    "    if _simrl_log_dir:\n"
    "        log_dir = os.path.abspath(_simrl_log_dir)\n"
    "        print(f\"[INFO] SimRL log directory: {log_dir}\")\n"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _isaaclab_root(repo: Path) -> Path:
    env = os.environ.get("ISAACLAB_PATH")
    if env:
        return Path(env).expanduser().resolve()
    parent = repo.parent
    if (parent / "isaaclab.sh").is_file():
        return parent
    raise SystemExit("未找到 Isaac Lab。请设置 ISAACLAB_PATH，或把本仓库放在 IsaacLab/simulation_rl_infra。")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"train", "play"}:
        raise SystemExit("用法: launch_rsl_rl.py {train|play} [Isaac Lab train.py/play.py 的参数]")
    mode = sys.argv.pop(1)
    repo = _repo_root()
    isaac = _isaaclab_root(repo)
    script = isaac / "scripts" / "reinforcement_learning" / "rsl_rl" / f"{mode}.py"
    if not script.is_file():
        raise SystemExit(f"找不到 Isaac Lab 脚本: {script}")

    os.environ.setdefault("SIMRL_ROOT", str(repo))
    os.chdir(repo)
    sys.path.insert(0, str(script.parent))
    sys.path.insert(0, str(repo))

    text = script.read_text(encoding="utf-8")
    if _REGISTER_NEEDLE not in text:
        raise SystemExit(f"{script} 里没有预期的 isaaclab_tasks 导入，无法注册 SimRL 任务。")
    text = text.replace(_REGISTER_NEEDLE, _REGISTER_BLOCK, 1)
    if _LOG_DIR_NEEDLE in text:
        text = text.replace(_LOG_DIR_NEEDLE, _LOG_DIR_BLOCK, 1)
    exec(compile(text, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


if __name__ == "__main__":
    main()
