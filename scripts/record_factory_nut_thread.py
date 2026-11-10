#!/usr/bin/env python3
"""录制官方 Isaac Factory Franka NutThread 参考视频（脚本示教，无需 RL checkpoint）。

目标对齐官方文档：单臂 Franka 夹持螺母，旋拧到螺栓前两牙螺纹。
输出：simulation_rl_infra/outputs/videos/nut_thread_franka_factory.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Factory-NutThread-Direct-v0")
_REPO_ROOT = Path(__file__).resolve().parents[1]
parser.add_argument("--out_dir", type=str, default=str(_REPO_ROOT / "outputs" / "videos"))
parser.add_argument("--steps", type=int, default=280)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--num_envs", type=int, default=1)
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry


def _scripted_action(obs: torch.Tensor, step: int) -> torch.Tensor:
    """基于 fingertip_pos_rel_fixed 的拧螺母示教：纠偏 XY → 下压 → 单向旋拧。"""
    # obs = [fingertip_pos_rel_fixed(3), fingertip_quat(4), ee_linvel(3), ee_angvel(3), prev_actions(6)]
    if isinstance(obs, dict):
        x = obs.get("policy", obs.get("obs", next(iter(obs.values()))))
    else:
        x = obs
    if x.ndim == 1:
        x = x.unsqueeze(0)
    rel = x[:, 0:3]
    act = torch.zeros((x.shape[0], 6), device=x.device, dtype=x.dtype)
    # XY 纠偏：朝固定螺栓尖方向
    act[:, 0] = torch.clamp(-rel[:, 0] / 0.02, -1.0, 1.0)
    act[:, 1] = torch.clamp(-rel[:, 1] / 0.02, -1.0, 1.0)
    # 前期略抬/对准，后期持续下压
    if step < 40:
        act[:, 2] = torch.clamp(-rel[:, 2] / 0.02, -0.4, 0.4)
    else:
        act[:, 2] = -0.85
        # 单向旋拧（Factory unidirectional_rot 会把 +Z 旋映射为拧紧方向）
        act[:, 5] = 1.0
    # 中期加强 XY 收敛
    if 40 <= step < 120:
        act[:, 0] *= 1.2
        act[:, 1] *= 1.2
        act[:, 0] = torch.clamp(act[:, 0], -1.0, 1.0)
        act[:, 1] = torch.clamp(act[:, 1], -1.0, 1.0)
    return act


def _grab_frame(env) -> np.ndarray | None:
    try:
        frame = env.render()
        if frame is None:
            return None
        if isinstance(frame, dict):
            frame = next(iter(frame.values()))
        arr = np.asarray(frame)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    except Exception:
        return None


def main() -> None:
    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    if hasattr(cfg, "sim"):
        from isaaclab.visualizers import VisualizerCfg

        cfg.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(0.95, -0.55, 0.75),
            lookat=(0.55, 0.0, 0.12),
        )

    env = gym.make(args.task, cfg=cfg, render_mode="rgb_array").unwrapped
    obs, _ = env.reset(seed=args.seed)
    frames: list[np.ndarray] = []
    success = False

    for step in range(args.steps):
        act = _scripted_action(obs["policy"] if isinstance(obs, dict) else obs, step)
        obs, rew, terminated, truncated, extras = env.step(act)
        frame = _grab_frame(env)
        if frame is not None:
            frames.append(frame.copy())
        # Factory extras 可能带 successes
        if isinstance(extras, dict):
            s = extras.get("successes", extras.get("success", None))
            if s is not None:
                try:
                    success = bool(torch.as_tensor(s).reshape(-1)[0].item() > 0.5) or success
                except Exception:
                    pass
        if bool(torch.as_tensor(terminated).reshape(-1)[0].item()) or bool(
            torch.as_tensor(truncated).reshape(-1)[0].item()
        ):
            break

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nut_thread_franka_factory.mp4"
    if not frames:
        # 回退：用零画布占位并提示
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(12)]
        print("[warn] no frames from render(); wrote placeholder")
    imageio.mimsave(out_path, frames, fps=args.fps, macro_block_size=1)
    print(f"[ok] {out_path} frames={len(frames)} success_hint={success}")
    env.close()


if __name__ == "__main__":
    import os as _os

    with launch_simulation(None, args):
        try:
            main()
        except Exception as _exc:
            import traceback

            traceback.print_exc()
            print(f"[err] {_exc}")
            _os._exit(1)
