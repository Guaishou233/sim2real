#!/usr/bin/env python3
"""在本仓 env 上评测 Robomimic BC（关节动作；obs 为拼接 policy 向量）。"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

# 任务默认 horizon（≥ 典型 scripted 轨长）
_DEFAULT_HORIZON = {
    "PickPlace": 700,
    "BimanualBox": 450,
    "SoftLift": 400,
    "NutThread": 500,
}

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True, help="Gym id，如 SimRL-Infra-PickPlace-OpenArm-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--horizon", type=int, default=0, help="0=按任务默认")
parser.add_argument("--num_rollouts", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="")
parser.add_argument(
    "--strict_success_term",
    action="store_true",
    help="success_term 异常时直接失败（full 验证）",
)
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import numpy as np
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import torch

import simulation_rl_infra

simulation_rl_infra.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg


def _horizon_for_task(task: str, override: int) -> int:
    if override > 0:
        return override
    for key, hz in _DEFAULT_HORIZON.items():
        if key in task:
            return hz
    return 500


def _as_policy_dict(obs_policy) -> dict:
    """Robomimic 配置 low_dim=['policy']，推理时喂 {'policy': flat}。"""
    if isinstance(obs_policy, dict) or (hasattr(obs_policy, "keys") and not torch.is_tensor(obs_policy)):
        parts = []
        for k in obs_policy.keys():
            v = obs_policy[k]
            t = torch.as_tensor(v).float().reshape(-1)
            parts.append(t)
        flat = torch.cat(parts, dim=0)
    else:
        flat = torch.as_tensor(obs_policy).float().reshape(-1)
    return {"policy": flat}


def rollout(policy, env, success_term, horizon: int, device, *, strict: bool) -> bool:
    policy.start_episode()
    obs_dict, _ = env.reset()
    action_dim = env.action_space.shape[-1]
    for _ in range(horizon):
        obs = _as_policy_dict(obs_dict["policy"])
        for k, v in obs.items():
            obs[k] = v.to(device=device)
        actions = policy(obs)
        actions = torch.as_tensor(actions, device=device, dtype=torch.float32).view(1, -1)
        if actions.shape[-1] != action_dim:
            raise RuntimeError(f"BC action dim {actions.shape[-1]} != env {action_dim}")
        if not torch.isfinite(actions).all():
            raise RuntimeError("BC action contains NaN/Inf")
        obs_dict, _, terminated, truncated, _ = env.step(actions)
        ok = False
        if success_term is not None:
            try:
                ok = bool(success_term.func(env, **success_term.params)[0])
            except Exception as exc:
                print(f"[play_bc] success_term error: {exc}\n{traceback.format_exc()}")
                if strict:
                    raise
                ok = False
        if ok:
            return True
        if bool(terminated.reshape(-1)[0].item()) or bool(truncated.reshape(-1)[0].item()):
            return False
    return False


def main() -> None:
    horizon = _horizon_for_task(args.task, args.horizon)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    if hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.concatenate_terms = True
    if hasattr(env_cfg, "terminations") and hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    success_term = getattr(getattr(env_cfg, "terminations", None), "success", None)
    if hasattr(env_cfg, "terminations"):
        env_cfg.terminations.success = None
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    action_dim = int(env.action_space.shape[-1])

    results: list[bool] = []
    for trial in range(args.num_rollouts):
        policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=args.checkpoint, device=device)
        ok = rollout(
            policy, env, success_term, horizon, device, strict=bool(args.strict_success_term)
        )
        results.append(ok)
        print(f"[play_bc] trial={trial} success={ok} horizon={horizon}")

    rate = float(sum(results)) / max(len(results), 1)
    report = {
        "task": args.task,
        "checkpoint": args.checkpoint,
        "num_rollouts": len(results),
        "successes": int(sum(results)),
        "success_rate": rate,
        "results": results,
        "horizon": horizon,
        "action_dim": action_dim,
    }
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "outputs" / "eval_bc_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[play_bc] success_rate={rate:.3f} -> {out}")
    env.close()


if __name__ == "__main__":
    with launch_simulation(None, args):
        main()
