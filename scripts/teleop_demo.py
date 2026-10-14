#!/usr/bin/env python3
"""遥操 / 演示采集入口。

- `--policy keyboard`：Se3Keyboard → 与 scripted 相同的双臂 JointPositionAction
- `--policy scripted`：无头无键盘时用脚本策略落完整轨（joint / gripper / 7D / success）

控制（keyboard）：WASD/QE/ZX… 移 EE；K 开合夹爪。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SimRL-Infra teleop / demo recorder")
parser.add_argument("--task", default="pick_place", choices=["pick_place", "bimanual_box", "soft_lift", "nut_thread"])
parser.add_argument("--robot", default="openarm", choices=["openarm", "piper"])
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--side", default="left", choices=["left", "right"], help="主控臂（keyboard）")
parser.add_argument("--out_dir", type=str, default="simulation_rl_infra/outputs/demos")
parser.add_argument("--pos_sensitivity", type=float, default=0.04)
parser.add_argument("--rot_sensitivity", type=float, default=0.08)
parser.add_argument("--policy", default="keyboard", choices=["keyboard", "scripted"])
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import simulation_rl_infra

simulation_rl_infra.register_tasks()
from isaaclab_tasks.utils import load_cfg_from_registry
from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
from simulation_rl_infra.policy import ActionChunkBridge, build_scripted_demo
from simulation_rl_infra.protocol.action import ActionChunk
from simulation_rl_infra.tasks.registry import resolve_env_id


def main() -> int:
    env_id = resolve_env_id(args.task, args.robot)
    cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
    if hasattr(cfg, "terminations") and hasattr(cfg.terminations, "success"):
        cfg.terminations.success = None
    if hasattr(cfg, "scene"):
        cfg.scene.num_envs = 1
    env = gym.make(env_id, cfg=cfg).unwrapped
    env.reset(seed=args.seed)

    bridge = ActionChunkBridge(primary_side=args.side)
    keyboard = None
    demo = None
    if args.policy == "keyboard":
        from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg

        keyboard = Se3Keyboard(
            Se3KeyboardCfg(
                pos_sensitivity=args.pos_sensitivity,
                rot_sensitivity=args.rot_sensitivity,
                gripper_term=True,
            )
        )
        keyboard.reset()
        print(f"[teleop] keyboard env={env_id} side={args.side}")
    else:
        demo = build_scripted_demo(env, args.task, args.robot)
        demo.reset()
        print(f"[teleop] scripted full-trajectory export env={env_id}")

    episode = EpisodeRecord(
        task_name=args.task,
        env_id=env_id,
        robot_asset_id=f"{args.robot}_bi",
        instruction=getattr(cfg, "default_instruction", args.task),
        seed=args.seed,
        source="teleop" if args.policy == "keyboard" else "scripted",
    )

    success = False
    for step_i in range(args.steps):
        if demo is not None:
            act = demo.act()
            flat = act[0].detach().cpu().numpy() if act.ndim == 2 else act.detach().cpu().numpy()
            chunk7 = bridge.from_joint_position_action(flat).actions[0]
            joint_act = flat
        else:
            cmd = np.asarray(keyboard.advance(), dtype=np.float32).reshape(-1)
            if cmd.shape[0] < 7:
                pad = np.zeros(7, dtype=np.float32)
                pad[: cmd.shape[0]] = cmd
                cmd = pad
            chunk7 = cmd[:7]
            joint_act = bridge.to_joint_position_action(ActionChunk(actions=chunk7))
            act = torch.as_tensor(joint_act, device=env.device, dtype=torch.float32).unsqueeze(0)
            dim = env.action_space.shape[-1]
            if act.shape[-1] < dim:
                full = torch.zeros(1, dim, device=env.device)
                full[:, : act.shape[-1]] = act
                act = full
            elif act.shape[-1] > dim:
                act = act[:, :dim]

        obs, reward, terminated, truncated, info = env.step(act)
        if demo is not None:
            demo.post_step()
        done = bool(terminated[0] or truncated[0])
        if isinstance(info, dict) and "success" in info:
            try:
                success = bool(info["success"][0].item()) if hasattr(info["success"], "__getitem__") else bool(info["success"])
            except Exception:
                pass

        robot = env.scene["robot"]
        jp = robot.data.joint_pos[0].detach().cpu().numpy().tolist()
        g = [float(joint_act[-2]), float(joint_act[-1])] if len(joint_act) >= 2 else [1.0, 1.0]
        episode.append(
            TrajectoryStep(
                observation={"step": step_i},
                action=np.asarray(joint_act, dtype=np.float32).reshape(-1).tolist(),
                reward=float(reward[0].item()) if hasattr(reward, "__getitem__") else float(reward),
                done=done,
                success=success,
                joint_pos=jp,
                gripper=g,
                action_chunk_7d=np.asarray(chunk7, dtype=np.float32).reshape(-1).tolist(),
                camera_keys=["front_camera", "wrist_camera"],
                info={"policy": args.policy, "side": args.side},
            )
        )
        if demo is not None and demo.phase == "done" and step_i - demo._phase_t0 > 12:
            break
        if done:
            break

    if demo is not None:
        result = demo.result()
        success = bool(result.success or success)
        episode.metrics.update(
            {
                "success": success,
                "physics_ok": result.physics_ok,
                "precontact_moves": result.precontact_moves,
                "airborne_frames": result.airborne_frames,
                "max_obj_step": result.max_obj_step,
            }
        )
    else:
        episode.metrics["success"] = success

    episode.metrics["steps"] = episode.length
    out = TrajectoryWriter(args.out_dir).write(
        episode, name=f"{args.policy}_{args.task}_{args.robot}_{int(episode.created_at)}.json"
    )
    env.close()
    print(f"[ok] demo -> {out} steps={episode.length} success={success}")
    return 0


if __name__ == "__main__":
    _code = 0
    try:
        _code = main()
    except Exception as _exc:
        print(f"[err] {_exc}")
        _code = 1
    finally:
        simulation_app.close()
    raise SystemExit(_code)
