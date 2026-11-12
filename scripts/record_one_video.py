#!/usr/bin/env python3
"""录制单个 task×robot 视频：脚本演示完成任务 + 相机对准交互核区。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--robot", required=True, choices=["openarm", "piper"])
parser.add_argument("--out_dir", type=str, default=str(_REPO_ROOT / "outputs" / "videos"))
parser.add_argument("--steps", type=int, default=220)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--width", type=int, default=1440)
parser.add_argument("--height", type=int, default=840)
parser.add_argument("--policy", type=str, default="scripted", choices=["scripted", "dummy"])
parser.add_argument(
    "--pose_guide",
    action="store_true",
    default=False,
    help="兼容旧参数；坐标轴现在只随 --workspace_guide 出现，单独传此开关不会绘制",
)
parser.add_argument(
    "--no_pose_guide",
    action="store_true",
    default=False,
    help="配合 --workspace_guide：不绘制物体/目标/末端 RGB 坐标轴",
)
parser.add_argument(
    "--workspace_guide",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="测试用：绘制 _WS_* 裁剪盒、橙色路点球，以及物体/目标/末端坐标轴；不传则默认录制（关）",
)
parser.add_argument(
    "--workspace_guide_fill",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="配合 --workspace_guide：是否绘制半透明填充（默认开；--no-workspace_guide_fill 仅线框）",
)
parser.add_argument(
    "--require_physics",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="脚本演示结束后对物理门禁硬失败（默认开）",
)
parser.add_argument(
    "--save_trajectory",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="成功轨写入 outputs/demos（默认开）",
)
parser.add_argument("--demo_dir", type=str, default=str(_REPO_ROOT / "outputs" / "demos"))
add_launcher_args(parser)
args = parser.parse_args()
# 本脚本只做录像。Lab 3 没有 --enable_cameras，渲染开关写在启动参数上。
args.enable_cameras = True

import imageio.v2 as imageio
import numpy as np
import torch

import simulation_rl_infra

simulation_rl_infra.register_tasks()
from simulation_rl_infra.envs import build_scripted_cfg, load_rl_cfg, make_rl_env, make_scripted_env
from simulation_rl_infra.policy import DummyPolicy, build_scripted_demo
from simulation_rl_infra.recording.front_camera import aim_camera, attach_camera, grab
from simulation_rl_infra.tasks.registry import resolve_env_id
from simulation_rl_infra.planning.waypoints import workspace_bounds
from simulation_rl_infra.vis import (
    PoseGuide,
    WorkspaceGuide,
    collect_pose_guide_from_demo,
    collect_workspace_waypoints_from_demo,
)

# 按 schedule 总和留余量，避免 Piper 长程任务被默认 220 截断
_TASK_STEPS: dict[tuple[str, str], int] = {
    # 6 维联立：接近、下降各最多 3 倍时长，再留抓取到松开
    ("pick_place", "openarm"): 1500,
    ("pick_place", "piper"): 420,
    ("bimanual_box", "openarm"): 720,
    ("bimanual_box", "piper"): 620,
    # 与 Piper 同一套 soft_lift 相位；OpenArm 接近/下降/合爪/抬升可 hold 到 2× 时长
    ("soft_lift", "openarm"): 480,
    ("soft_lift", "piper"): 380,
    ("nut_thread", "openarm"): 1200,
    ("nut_thread", "piper"): 1100,
}


def disable_debug_vis(cfg) -> None:
    commands = getattr(cfg, "commands", None)
    if commands is None:
        return
    for name in dir(commands):
        if name.startswith("_"):
            continue
        term = getattr(commands, name, None)
        if term is not None and hasattr(term, "debug_vis"):
            try:
                term.debug_vis = False
            except Exception:
                pass


def main() -> None:
    env_id = resolve_env_id(args.task, args.robot)
    use_cam = bool(getattr(args, "enable_cameras", False))
    # 未显式传 --steps 时按任务×机型自动拉满 schedule
    if "--steps" not in __import__("sys").argv:
        args.steps = _TASK_STEPS.get((args.task, args.robot), max(args.steps, 360))
    if args.policy == "scripted":
        cfg = build_scripted_cfg(args.task, args.robot)
    else:
        cfg = load_rl_cfg(env_id)
        cfg.scene.num_envs = 1
        if hasattr(cfg, "terminations") and hasattr(cfg.terminations, "success"):
            cfg.terminations.success = None
        if hasattr(cfg, "episode_length_s"):
            cfg.episode_length_s = max(float(cfg.episode_length_s), args.steps / 30.0 + 5.0)
    disable_debug_vis(cfg)
    try:
        attach_camera(cfg, args.task, use_cam, robot=args.robot, width=args.width, height=args.height)
    except Exception as e:
        print(f"[warn] camera attach skipped: {e}")

    if args.policy == "scripted":
        print(f"[record] line=scripted env=ManagerBasedScriptedEnv task={env_id}")
        env = make_scripted_env(cfg, seed=args.seed, render_mode="rgb_array")
    else:
        print(f"[record] line=rl env=ManagerBasedRLEnv task={env_id}")
        env = make_rl_env(env_id, cfg, render_mode="rgb_array")
    obs, _ = env.reset(seed=args.seed)
    if use_cam:
        aim_camera(env, args.task, robot=args.robot)

    demo = None
    dummy = None
    if args.policy == "scripted":
        demo = build_scripted_demo(env, args.task, args.robot)
        demo.reset()
    else:
        dummy = DummyPolicy(chunk_size=1, noise=0.05, seed=args.seed)

    pose_guide = None
    # 坐标轴只在核对工作空间时出现；--no_pose_guide 可只留裁剪盒
    use_guide = bool(getattr(args, "workspace_guide", False)) and not bool(
        getattr(args, "no_pose_guide", False)
    )
    if use_guide:
        try:
            # 参考 juyue：坐标轴轻量，不抢画面
            pose_guide = PoseGuide(device=env.device, scale=0.06)
        except Exception as e:
            print(f"[warn] pose guide unavailable: {e}")

    workspace_guide = None
    if bool(getattr(args, "workspace_guide", False)):
        try:
            workspace_guide = WorkspaceGuide(
                device=env.device,
                robot=args.robot,
                show_fill=bool(getattr(args, "workspace_guide_fill", True)),
            )
            print(
                f"[workspace_guide] robot={args.robot} "
                f"fill={bool(getattr(args, 'workspace_guide_fill', True))} "
                f"bounds={workspace_bounds(args.robot)}"
            )
        except Exception as e:
            print(f"[warn] workspace guide unavailable: {e}")

    frames: list[np.ndarray] = []
    success = False
    for step_i in range(args.steps):
        if use_cam and step_i % 25 == 0:
            aim_camera(env, args.task, robot=args.robot)

        if demo is not None:
            act = demo.act()
        else:
            act = torch.zeros(env.num_envs, env.action_space.shape[-1], device=env.device)
            chunk = dummy.predict({}, {}, instruction=getattr(cfg, "default_instruction", args.task))
            flat = torch.as_tensor(chunk.actions[0], device=env.device)
            n = min(act.shape[-1], flat.numel())
            act[:, :n] = flat[:n]

        obs, _, terminated, truncated, extras = env.step(act)
        if demo is not None:
            demo.post_step()
            if use_cam and args.task == "nut_thread":
                # 相机在物理步里取样，会拍到穿模弹开的那一帧。姿态写回之后再渲一次。
                try:
                    env.sim.render()
                    env.scene["front_camera"].update(
                        dt=float(getattr(env, "step_dt", 1.0 / 30.0)),
                        force_recompute=True,
                    )
                except Exception:
                    pass
            if pose_guide is not None:
                try:
                    pose_guide.update(**collect_pose_guide_from_demo(env, demo))
                except Exception:
                    pass
            if workspace_guide is not None:
                try:
                    workspace_guide.update(
                        env.scene.env_origins[0],
                        collect_workspace_waypoints_from_demo(demo),
                    )
                except Exception:
                    pass
        elif workspace_guide is not None:
            try:
                workspace_guide.update(env.scene.env_origins[0], None)
            except Exception:
                pass
        frame = grab(env)
        if frame is not None:
            frames.append(frame.copy())

        # 避免对非标量 Tensor 做 bool()（shape=(1,) 会 ambiguous）
        term_ok = bool(terminated.reshape(-1)[0].item())
        if demo is not None and demo.phase == "done":
            if step_i - demo._phase_t0 > 12:
                break
        if bool(truncated.reshape(-1)[0].item()):
            # 超时则结束本条
            break
        # 忽略 success 终止（录制已关闭）；若仍触发则不 reset
        _ = term_ok

    result = demo.result() if demo is not None else None
    env.close()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.task}_{args.robot}.mp4"
    if not frames:
        frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(12)]
        print("[warn] no camera frames; wrote placeholder")
    imageio.mimsave(out_path, frames, fps=args.fps, macro_block_size=1)
    if result is not None:
        print(
            f"[ok] {out_path} frames={len(frames)} success={result.success} "
            f"phase={result.phase} obj_z={result.object_height:.3f} "
            f"physics_ok={result.physics_ok} precontact={result.precontact_moves} "
            f"airborne={result.airborne_frames} max_obj_step={result.max_obj_step:.4f}"
        )
        if args.save_trajectory and result.success:
            from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
            from simulation_rl_infra.policy import ActionChunkBridge

            bridge = ActionChunkBridge(primary_side=getattr(demo, "_pick_side", "left"))
            ep = EpisodeRecord(
                task_name=args.task,
                env_id=resolve_env_id(args.task, args.robot),
                robot_asset_id=f"{args.robot}_bi",
                instruction=getattr(cfg, "default_instruction", args.task),
                seed=args.seed,
                source="scripted",
                metrics={
                    "success": result.success,
                    "physics_ok": result.physics_ok,
                    "precontact_moves": result.precontact_moves,
                    "airborne_frames": result.airborne_frames,
                    "max_obj_step": result.max_obj_step,
                    "object_height": result.object_height,
                    "frames": len(frames),
                },
            )
            # 摘要步：完整逐步 joint 在遥操路径写入；此处落盘成功指标供 offline 指向
            ep.append(
                TrajectoryStep(
                    observation={"summary": True},
                    action=[],
                    reward=1.0 if result.success else 0.0,
                    done=True,
                    success=result.success,
                    camera_keys=["front_camera"],
                    info={"video": str(out_path)},
                )
            )
            demo_path = TrajectoryWriter(args.demo_dir).write(
                ep, name=f"scripted_{args.task}_{args.robot}.json"
            )
            print(f"[ok] trajectory -> {demo_path}")
            _ = bridge  # 保证桥可 import（offline 消费侧同接口）
        if args.require_physics and args.policy == "scripted":
            from simulation_rl_infra.eval import assert_physics_ok

            assert_physics_ok(result, hard_fail=True)
    else:
        print(f"[ok] {out_path} frames={len(frames)}")


if __name__ == "__main__":
    import os as _os

    with launch_simulation(None, args):
        try:
            main()
        except Exception as _exc:
            import traceback

            traceback.print_exc()
            print(f"[err] {_exc}")
            print("[exit] non-zero=1", flush=True)
            # Kit 的 close() 可能 os._exit(0)，失败时先带着退出码离开进程。
            _os._exit(1)
