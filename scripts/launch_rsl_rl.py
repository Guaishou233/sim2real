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
# BC actor-only 热启动：在 runner 创建后、learn 前注入 MLP 权重
_BC_NEEDLE = "    runner.add_git_repo_to_log(__file__)\n"
_BC_BLOCK = '''    runner.add_git_repo_to_log(__file__)
    _simrl_bc = os.environ.get("SIMRL_BC_INIT")
    if _simrl_bc:
        import torch as _torch
        _pack = _torch.load(_simrl_bc, map_location=agent_cfg.device, weights_only=False)
        if not _pack.get("simrl_bc_init"):
            raise RuntimeError(f"SIMRL_BC_INIT 不是本仓 export 产物: {_simrl_bc}")
        _mlp_sd = _pack["mlp_state_dict"]
        _actor = runner.alg.actor
        if not hasattr(_actor, "mlp"):
            raise RuntimeError("runner.alg.actor 无 mlp 属性，无法注入 BC")
        _missing, _unexpected = _actor.mlp.load_state_dict(_mlp_sd, strict=False)
        # scalar std 在 BC 均值偏移下易被 PPO 推成负值；钳制并挂钩 update
        _dist = getattr(_actor, "distribution", None)
        if _dist is not None and hasattr(_dist, "std_param"):
            with _torch.no_grad():
                _dist.std_param.clamp_(min=1.0e-3)
            _orig_update = _dist.update

            def _safe_update(mlp_output, *_a, _d=_dist, _u=_orig_update, **_k):
                with _torch.no_grad():
                    _d.std_param.clamp_(min=1.0e-3)
                return _u(mlp_output, *_a, **_k)

            _dist.update = _safe_update
        print(
            f"[INFO] SimRL BC init from {_simrl_bc} source={_pack.get('source')} "
            f"missing={list(_missing)} unexpected={list(_unexpected)}"
        )
'''
# play.py 默认 while is_running() 无限循环；SIMRL_PLAY_STEPS 有限步退出
_PLAY_LOOP_NEEDLE = "    while simulation_app.is_running():\n"
_PLAY_LOOP_BLOCK = '''    _simrl_play_steps = int(os.environ.get("SIMRL_PLAY_STEPS", "0") or "0")
    _simrl_play_i = 0
    while simulation_app.is_running():
        if _simrl_play_steps > 0 and _simrl_play_i >= _simrl_play_steps:
            print(f"[INFO] SimRL play reached SIMRL_PLAY_STEPS={_simrl_play_steps}")
            break
        _simrl_play_i += 1
'''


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
    if mode == "train":
        if _BC_NEEDLE not in text:
            raise SystemExit(f"{script} 缺少 runner.add_git_repo_to_log，无法注入 BC_INIT")
        text = text.replace(_BC_NEEDLE, _BC_BLOCK, 1)
    if mode == "play":
        if _PLAY_LOOP_NEEDLE not in text:
            raise SystemExit(f"{script} 缺少 while simulation_app.is_running()，无法注入 SIMRL_PLAY_STEPS")
        text = text.replace(_PLAY_LOOP_NEEDLE, _PLAY_LOOP_BLOCK, 1)
    exec(compile(text, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


if __name__ == "__main__":
    main()
