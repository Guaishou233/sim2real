#!/usr/bin/env python3
"""在 Isaac Lab 3 的 RSL-RL 入口里注册本仓库任务，再训练或回放。

用 lab3 的 Python 启动，不要再用 ``isaaclab.sh``。
"""

from __future__ import annotations

import inspect
import os
import sys
import textwrap
from pathlib import Path

_EXTERNAL = "simulation_rl_infra.lab3.register_external_tasks"

_LOG_OLD = "            log_dir = os.path.join(log_root_path, run_name)\n"
_LOG_NEW = (
    "            log_dir = os.path.join(log_root_path, run_name)\n"
    "            _simrl_log_dir = os.environ.get(\"SIMRL_RSL_LOG_DIR\")\n"
    "            if _simrl_log_dir:\n"
    "                log_dir = os.path.abspath(_simrl_log_dir)\n"
    "                print(f\"[INFO] SimRL log directory: {log_dir}\")\n"
)
_BC_OLD = "            runner.add_git_repo_to_log(__file__)\n"
_BC_NEW = '''            runner.add_git_repo_to_log(__file__)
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
_PHYS_OLD_TRAIN = (
    "        env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)\n"
    "        pre_launch_video_config(env_cfg, args_cli)\n"
)
_PHYS_NEW_TRAIN = (
    "        env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)\n"
    "        _apply_simrl_physics(env_cfg)\n"
    "        pre_launch_video_config(env_cfg, args_cli)\n"
)
_PHYS_OLD_PLAY = (
    "        env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=not args_cli.train_env_cfg)\n"
    "        pre_launch_video_config(env_cfg, args_cli)\n"
)
_PHYS_NEW_PLAY = (
    "        env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=not args_cli.train_env_cfg)\n"
    "        _apply_simrl_physics(env_cfg)\n"
    "        pre_launch_video_config(env_cfg, args_cli)\n"
)
_PLAY_OLD = "            run_playback(step, dt=env.unwrapped.step_dt, args_cli=args_cli, env_cfg=env_cfg)\n"
_PLAY_NEW = '''            _simrl_play_steps = int(os.environ.get("SIMRL_PLAY_STEPS", "0") or "0")
            if _simrl_play_steps > 0 and not getattr(args_cli, "video", False):
                import torch as _torch
                print(f"[INFO] SimRL play reached budget SIMRL_PLAY_STEPS={_simrl_play_steps}")
                for _simrl_i in range(_simrl_play_steps):
                    with _torch.inference_mode():
                        step()
            else:
                run_playback(step, dt=env.unwrapped.step_dt, args_cli=args_cli, env_cfg=env_cfg)
'''


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _apply_simrl_physics(env_cfg) -> None:
    """在 Kit / Newton 启动前换成所选物理。启动之后再改配置不会换求解器。"""
    from simulation_rl_infra.physics_select import apply_physics_from_environ

    apply_physics_from_environ(env_cfg)


def _patch(module, fn_name: str, replacements: list[tuple[str, str]]) -> None:
    src = textwrap.dedent(inspect.getsource(getattr(module, fn_name)))
    for old, new in replacements:
        if old not in src:
            raise SystemExit(f"{module.__file__}::{fn_name} 缺少预期片段，无法接到 Lab 3：\n{old}")
        src = src.replace(old, new, 1)
    exec(compile(src, module.__file__, "exec"), module.__dict__)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"train", "play"}:
        raise SystemExit("用法: launch_rsl_rl.py {train|play} [isaaclab train/play 的参数]")
    mode = sys.argv.pop(1)
    repo = _repo_root()
    os.environ.setdefault("SIMRL_ROOT", str(repo))
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    argv = sys.argv[1:]
    if "--external_callback" not in argv:
        argv = [*argv, "--external_callback", _EXTERNAL]
    sys.argv = [sys.argv[0], *argv]

    if mode == "train":
        from isaaclab_rl.entrypoints.backends import train_rsl_rl as backend

        backend._apply_simrl_physics = _apply_simrl_physics
        _patch(backend, "_run", [(_PHYS_OLD_TRAIN, _PHYS_NEW_TRAIN), (_LOG_OLD, _LOG_NEW), (_BC_OLD, _BC_NEW)])
    else:
        from isaaclab_rl.entrypoints.backends import play_rsl_rl as backend

        backend._apply_simrl_physics = _apply_simrl_physics
        _patch(backend, "run", [(_PHYS_OLD_PLAY, _PHYS_NEW_PLAY), (_PLAY_OLD, _PLAY_NEW)])
    backend.run(argv)


if __name__ == "__main__":
    main()
