#!/usr/bin/env python3
"""注册本仓任务后转调 Isaac Lab robomimic/train.py。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    isaac = Path(os.environ.get("ISAACLAB_PATH", repo.parent)).expanduser().resolve()
    script = isaac / "scripts" / "imitation_learning" / "robomimic" / "train.py"
    if not script.is_file():
        raise SystemExit(f"找不到 {script}")

    os.environ.setdefault("SIMRL_ROOT", str(repo))
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(script.parent))

    # 非交互：自动确认 robomimic「overwrite? (y/n)」
    import builtins

    _orig_input = builtins.input

    def _auto_input(prompt: str = "") -> str:
        text = str(prompt)
        if "overwrite" in text.lower() or "(y/n)" in text.lower():
            print(f"{text}y  # simrl auto")
            return "y"
        return _orig_input(prompt)

    builtins.input = _auto_input  # type: ignore[assignment]

    # AppLauncher 在 train.py 顶部；必须在其 import isaaclab_tasks 处注入注册
    text = script.read_text(encoding="utf-8")
    needle = "import isaaclab_tasks  # noqa: F401"
    if needle not in text:
        raise SystemExit(f"{script} 缺少预期 isaaclab_tasks 导入")
    block = (
        "import isaaclab_tasks  # noqa: F401\n"
        "import simulation_rl_infra\n"
        "simulation_rl_infra.register_tasks()\n"
    )
    text = text.replace(needle, block, 1)
    # 保留 CLI argv（去掉本包装脚本名）
    sys.argv = [str(script), *sys.argv[1:]]
    os.chdir(repo)
    try:
        exec(compile(text, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        raise SystemExit(code) from None


if __name__ == "__main__":
    main()
