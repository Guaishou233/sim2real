#!/usr/bin/env python3
"""在本仓 env 上评测 Robomimic BC（关节动作；obs 为拼接 policy 向量）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True, help="Gym id，如 SimRL-Infra-PickPlace-OpenArm-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--horizon", type=int, default=400)
parser.add_argument("--num_rollouts", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import torch

import simulation_rl_infra

simulation_rl_infra.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg


def _as_policy_dict(obs_policy) -> dict:
    """Robomimic 配置 low_dim=['policy']，推理时喂 {'policy': flat}。"""
    if isinstance(obs_policy, dict) or (hasattr(obs_policy, "keys") and not torch.is_tensor(obs_policy)):
        # concatenate_terms=False：拼成单一 policy 向量
        parts = []
        for k in obs_policy.keys():
            v = obs_policy[k]
            t = torch.as_tensor(v).float().reshape(-1)
            parts.append(t)
        flat = torch.cat(parts, dim=0)
    else:
        flat = torch.as_tensor(obs_policy).float().reshape(-1)
    return {"policy": flat}


def rollout(policy, env, success_term, horizon: int, device) -> bool:
    policy.start_episode()
    obs_dict, _ = env.reset()
    for _ in range(horizon):
        obs = _as_policy_dict(obs_dict["policy"])
        for k, v in obs.items():
            obs[k] = v.to(device=device)
        actions = policy(obs)
        actions = torch.as_tensor(actions, device=device, dtype=torch.float32).view(1, -1)
        dim = env.action_space.shape[-1]
        if actions.shape[-1] != dim:
            raise RuntimeError(f"BC action dim {actions.shape[-1]} != env {dim}")
        obs_dict, _, terminated, truncated, _ = env.step(actions)
        ok = False
        if success_term is not None:
            try:
                ok = bool(success_term.func(env, **success_term.params)[0])
            except Exception:
                ok = False
        if ok:
            return True
        if bool(terminated.reshape(-1)[0].item()) or bool(truncated.reshape(-1)[0].item()):
            return False
    return False


def main() -> None:
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    # 保持与训练/RSL 一致的拼接 policy 向量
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

    results: list[bool] = []
    for trial in range(args.num_rollouts):
        policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=args.checkpoint, device=device)
        ok = rollout(policy, env, success_term, args.horizon, device)
        results.append(ok)
        print(f"[play_bc] trial={trial} success={ok}")

    rate = float(sum(results)) / max(len(results), 1)
    report = {
        "task": args.task,
        "checkpoint": args.checkpoint,
        "num_rollouts": len(results),
        "successes": int(sum(results)),
        "success_rate": rate,
        "results": results,
    }
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "outputs" / "eval_bc_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[play_bc] success_rate={rate:.3f} -> {out}")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
