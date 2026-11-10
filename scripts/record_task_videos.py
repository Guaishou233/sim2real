#!/usr/bin/env python3
"""为 OpenArm / Piper × 四类任务各录制一段视频（共 8 个 mp4）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--out_dir", type=str, default="simulation_rl_infra/outputs/videos")
parser.add_argument("--steps", type=int, default=80)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--fps", type=int, default=20)
parser.add_argument(
    "--only",
    type=str,
    default="",
    help="可选：task:robot，如 pick_place:piper；逗号分隔多个",
)
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

import isaaclab.sim as sim_utils
import simulation_rl_infra

simulation_rl_infra.register_tasks()
from isaaclab.sensors import CameraCfg
from simulation_rl_infra.policy import DummyPolicy
from simulation_rl_infra.tasks.registry import ROBOTS, TASKS, resolve_env_id
from isaaclab_tasks.utils import load_cfg_from_registry


def _attach_front_camera(cfg) -> None:
    """为无相机环境挂载第三人称相机，供录制使用。"""
    if hasattr(cfg.scene, "front_camera") and getattr(cfg.scene, "front_camera") is not None:
        return
    # Direct Forge 环境无 scene.front_camera 字段时跳过，改用 render()
    if not hasattr(cfg, "scene"):
        return
    try:
        cfg.scene.front_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/front_camera",
            update_period=0.0,
            height=256,
            width=384,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 4.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(1.2, 0.5, 0.7),
                rot=(-0.61237, -0.61237, 0.35355, 0.35355),
                convention="ros",
            ),
        )
    except Exception:
        pass


def _grab_frame(env) -> np.ndarray | None:
    try:
        if hasattr(env, "scene") and "front_camera" in env.scene.sensors:
            cam = env.scene["front_camera"]
            rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            return rgb
    except Exception:
        pass
    try:
        frame = env.render()
        if frame is None:
            return None
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()
        if frame.ndim == 4:
            frame = frame[0]
        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = frame * 255.0
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame[..., :3]
    except Exception:
        return None


def _pairs_from_args() -> list[tuple[str, str]]:
    if args.only.strip():
        pairs = []
        for item in args.only.split(","):
            task, robot = item.strip().split(":")
            pairs.append((task, robot))
        return pairs
    return [(t, r) for t in TASKS for r in ROBOTS]


def record_one(task: str, robot: str, out_dir: Path) -> Path:
    env_id = resolve_env_id(task, robot)
    cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
    if hasattr(cfg, "scene"):
        cfg.scene.num_envs = 1
        _attach_front_camera(cfg)
    env = gym.make(env_id, cfg=cfg, render_mode="rgb_array").unwrapped
    policy = DummyPolicy(chunk_size=1, noise=0.08, seed=args.seed)

    obs, _ = env.reset(seed=args.seed)
    frames: list[np.ndarray] = []
    for _ in range(args.steps):
        act = torch.zeros(env.num_envs, env.action_space.shape[-1], device=env.device)
        chunk = policy.predict({}, {}, instruction=getattr(cfg, "default_instruction", task))
        flat = torch.as_tensor(chunk.actions[0], device=env.device)
        n = min(act.shape[-1], flat.numel())
        act[:, :n] = flat[:n]
        obs, _, terminated, truncated, _ = env.step(act)
        frame = _grab_frame(env)
        if frame is not None:
            frames.append(frame)
        if bool(terminated[0] or truncated[0]):
            obs, _ = env.reset()

    env.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task}_{robot}.mp4"
    if not frames:
        # 写占位黑帧，避免中断整批
        frames = [np.zeros((256, 384, 3), dtype=np.uint8) for _ in range(max(10, args.steps // 4))]
        print(f"[warn] no frames for {task}/{robot}, wrote placeholder")
    imageio.mimsave(out_path, frames, fps=args.fps, macro_block_size=1)
    print(f"[ok] {out_path} ({len(frames)} frames)")
    return out_path


def main() -> None:
    out_dir = Path(args.out_dir)
    results = []
    for task, robot in _pairs_from_args():
        print(f"=== recording {task} / {robot} ===")
        results.append(str(record_one(task, robot, out_dir)))
    print("=== done ===")
    for p in results:
        print(p)


if __name__ == "__main__":
    with launch_simulation(None, args):
        main()
