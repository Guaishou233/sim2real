#!/usr/bin/env python3
"""对指定业务任务做短 Rollout（DummyPolicy），并落盘轨迹。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="box_flip", choices=["box_flip"])
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="simulation_rl_infra/outputs/trajectories")
parser.add_argument("--realtime", action="store_true", help="按 60 Hz 实时播，方便看视口")
parser.add_argument("--hold", action="store_true", help="跑完后保留窗口，按 Ctrl+C 结束")
parser.add_argument("--env_spacing", type=float, default=None, help="环境间距，默认按场景足迹自动给")
add_launcher_args(parser)
args = parser.parse_args()

import os

if getattr(args, "visualizer", None) is None and os.environ.get("DISPLAY"):
    # Lab 3 默认无界面；本机有图形桌面时默认开 Kit 视口，方便看多环境。
    args.visualizer = ["kit"]
    print("[rollout] 已请求 Kit 视口（--viz kit）。", flush=True)

import torch
import numpy as np

import simulation_rl_infra

simulation_rl_infra.register_tasks()
from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
from simulation_rl_infra.envs import load_rl_cfg, make_rl_env
from simulation_rl_infra.policy import DummyPolicy
from simulation_rl_infra.tasks import TASK_ENV_IDS


def main() -> None:
    env_id = TASK_ENV_IDS[args.task]
    cfg = load_rl_cfg(env_id, num_envs=args.num_envs)
    if getattr(args, "env_spacing", None) is not None:
        cfg.env_spacing = float(args.env_spacing)
    env = make_rl_env(env_id, cfg)
    policy = DummyPolicy(action_dim=env.action_spec.action_dim, chunk_size=1, noise=0.05, seed=args.seed)

    obs, _ = env.reset(seed=args.seed)
    robot_asset_id = getattr(cfg, "robot_asset_id", "unknown")
    instruction = getattr(cfg, "default_instruction", args.task)
    episode = EpisodeRecord(
        task_name=args.task,
        env_id=env_id,
        robot_asset_id=robot_asset_id,
        instruction=instruction,
        seed=args.seed,
        action_config=env.action_spec.to_config(),
    )

    loop_t0 = time.perf_counter()
    for t in range(args.steps):
        rows = [policy.predict(images={}, proprioception=row, instruction=instruction)[0]
                for row in obs["policy"]["joint_state"]]
        act = torch.as_tensor(np.stack(rows), device=env.device)
        flat = act[0]
        obs, reward, terminated, truncated, info = env.step(act)
        success = False
        if isinstance(info, dict) and "success" in info:
            flag = info["success"]
            if hasattr(flag, "detach"):
                flag = flag.detach().cpu().reshape(-1)[0]
            if isinstance(flag, (list, tuple)):
                flag = flag[0]
            success = bool(flag.item() if hasattr(flag, "item") else flag)
        episode.append(
            TrajectoryStep(
                observation={"step": t},
                action=flat.detach().cpu().tolist(),
                reward=float(reward[0].item()) if hasattr(reward, "__getitem__") else float(reward),
                done=bool(terminated[0] or truncated[0]),
                success=success,
            )
        )
        if bool(terminated[0] or truncated[0]):
            break
        if args.realtime:
            budget = (t + 1) / 60.0 - (time.perf_counter() - loop_t0)
            if budget > 0.0:
                time.sleep(budget)

    episode.metrics = {
        "length": episode.length,
        "return_sum": episode.return_sum,
        "success": episode.steps[-1].success if episode.steps else False,
    }
    path = TrajectoryWriter(args.out).write(episode)
    print(f"saved trajectory: {path}")
    if args.hold:
        print("[rollout] 窗口保留中，按 Ctrl+C 结束。", flush=True)
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
    env.close()


if __name__ == "__main__":
    with launch_simulation(None, args):
        main()
