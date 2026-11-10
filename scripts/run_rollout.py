#!/usr/bin/env python3
"""对指定业务任务做短 Rollout（DummyPolicy），并落盘轨迹。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="pick_place", choices=["pick_place", "bimanual_box", "soft_lift", "nut_thread", "pick_place_ik"])
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="simulation_rl_infra/outputs/trajectories")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

import simulation_rl_infra

simulation_rl_infra.register_tasks()
from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
from simulation_rl_infra.policy import DummyPolicy
from simulation_rl_infra.tasks import TASK_ENV_IDS
from isaaclab_tasks.utils import load_cfg_from_registry


def main() -> None:
    env_id = TASK_ENV_IDS[args.task]
    cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    env = gym.make(env_id, cfg=cfg).unwrapped
    policy = DummyPolicy(chunk_size=1, noise=0.05, seed=args.seed)

    obs, _ = env.reset(seed=args.seed)
    robot_asset_id = getattr(cfg, "robot_asset_id", "unknown")
    instruction = getattr(cfg, "default_instruction", args.task)
    episode = EpisodeRecord(
        task_name=args.task,
        env_id=env_id,
        robot_asset_id=robot_asset_id,
        instruction=instruction,
        seed=args.seed,
    )

    for t in range(args.steps):
        action_chunk = policy.predict(images={}, proprioception={}, instruction=instruction)
        # 环境动作维度可能 >7（双臂）；不足则 pad / 截断到 action space
        act = torch.zeros(env.num_envs, env.action_space.shape[-1], device=env.device)
        flat = torch.as_tensor(action_chunk.actions[0], device=env.device)
        n = min(act.shape[-1], flat.numel())
        act[:, :n] = flat[:n]
        obs, reward, terminated, truncated, info = env.step(act)
        success = False
        if isinstance(info, dict):
            success = bool(info.get("success", torch.zeros(1))[0].item()) if "success" in info else False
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

    episode.metrics = {
        "length": episode.length,
        "return_sum": episode.return_sum,
        "success": episode.steps[-1].success if episode.steps else False,
    }
    path = TrajectoryWriter(args.out).write(episode)
    print(f"saved trajectory: {path}")
    env.close()


if __name__ == "__main__":
    with launch_simulation(None, args):
        main()
