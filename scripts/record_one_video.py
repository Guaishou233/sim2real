#!/usr/bin/env python3
"""录制单个 task×robot 视频：脚本演示完成任务 + 相机对准交互核区。"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--robot", required=True, choices=["openarm", "piper"])
parser.add_argument("--out_dir", type=str, default="simulation_rl_infra/outputs/videos")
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
parser.add_argument("--demo_dir", type=str, default="simulation_rl_infra/outputs/demos")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not getattr(args, "enable_cameras", False) and "--enable_cameras" in __import__("sys").argv:
    args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

import isaaclab.sim as sim_utils
import simulation_rl_infra

simulation_rl_infra.register_tasks()
from isaaclab.sensors import CameraCfg
from simulation_rl_infra.policy import DummyPolicy, build_scripted_demo
from simulation_rl_infra.tasks.registry import resolve_env_id
from simulation_rl_infra.planning.waypoints import workspace_bounds
from simulation_rl_infra.vis import (
    PoseGuide,
    WorkspaceGuide,
    collect_pose_guide_from_demo,
    collect_workspace_waypoints_from_demo,
)
from isaaclab_tasks.utils import load_cfg_from_registry

_CAMERA_VIEWS: dict[str, dict[str, tuple[float, float, float]]] = {
    # juyue pick&place：高位俯视、略偏前；双臂侧抓：略低、更正对垫台
    "pick_place": {"eye": (0.95, -0.55, 1.25), "lookat": (0.28, 0.0, 0.22)},
    "bimanual_box": {"eye": (0.85, -0.75, 0.72), "lookat": (0.22, 0.0, 0.26)},
    "soft_lift": {"eye": (0.90, -0.65, 0.95), "lookat": (0.20, 0.0, 0.22)},
    # 对齐 Franka Factory：中近景同时框住持螺母爪与螺栓
    "nut_thread": {"eye": (0.70, -0.48, 0.52), "lookat": (0.20, -0.04, 0.23)},
}

# Piper 螺栓抬高，相机跟尖端
_CAMERA_VIEWS_PIPER: dict[str, dict[str, tuple[float, float, float]]] = {
    "pick_place": {"eye": (1.05, -0.55, 1.12), "lookat": (0.36, 0.06, 0.22)},
    "bimanual_box": {"eye": (1.25, -1.10, 1.00), "lookat": (0.58, 0.04, 0.38)},
    "soft_lift": {"eye": (1.00, -0.62, 0.95), "lookat": (0.34, 0.0, 0.22)},
    "nut_thread": {"eye": (0.78, -0.42, 0.62), "lookat": (0.28, 0.11, 0.30)},
}

# 按 schedule 总和留余量，避免 Piper 长程任务被默认 220 截断
_TASK_STEPS: dict[tuple[str, str], int] = {
    # 6 维联立：接近、下降各最多 3 倍时长，再留抓取到松开
    ("pick_place", "openarm"): 1500,
    ("pick_place", "piper"): 420,
    ("bimanual_box", "openarm"): 720,
    ("bimanual_box", "piper"): 620,
    ("soft_lift", "openarm"): 300,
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


def _camera_view(task: str, robot: str) -> dict[str, tuple[float, float, float]]:
    if robot == "openarm" and task == "nut_thread":
        # 螺母在右前方，螺栓再往右前。镜头从前方偏下看指缝。
        return {"eye": (0.92, -0.78, 0.72), "lookat": (0.32, -0.20, 0.27)}
    if robot == "openarm" and task == "bimanual_box":
        # 垫台抬高后，箱子和抬升都在更高的位置。
        return {"eye": (1.15, -1.05, 1.05), "lookat": (0.42, 0.0, 0.45)}
    if robot == "piper" and task in _CAMERA_VIEWS_PIPER:
        return _CAMERA_VIEWS_PIPER[task]
    return _CAMERA_VIEWS.get(task, _CAMERA_VIEWS["pick_place"])


def attach_camera(cfg, task: str, enabled: bool, robot: str = "openarm") -> None:
    if not enabled or not hasattr(cfg, "scene"):
        return
    view = _camera_view(task, robot)
    eye, lookat = view["eye"], view["lookat"]
    if hasattr(cfg, "viewer"):
        cfg.viewer.eye = eye
        cfg.viewer.lookat = lookat
    cfg.scene.front_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/front_camera",
        update_period=0.0,
        height=int(getattr(args, "height", 840)),
        width=int(getattr(args, "width", 1440)),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 12.0),
        ),
        offset=CameraCfg.OffsetCfg(pos=eye, rot=(0.5, 0.5, -0.5, -0.5), convention="ros"),
    )


def aim_camera(env, task: str, robot: str = "openarm") -> None:
    view = _camera_view(task, robot)
    try:
        cam = env.scene["front_camera"]
    except Exception:
        return
    origin = env.scene.env_origins[0].detach()
    eyes = origin + torch.tensor(view["eye"], device=origin.device, dtype=origin.dtype)
    targets = origin + torch.tensor(view["lookat"], device=origin.device, dtype=origin.dtype)
    cam.set_world_poses_from_view(eyes.unsqueeze(0), targets.unsqueeze(0))
    for _ in range(3):
        env.sim.render()


def grab(env) -> np.ndarray | None:
    try:
        if "front_camera" in env.scene.sensors:
            rgb = env.scene["front_camera"].data.output["rgb"][0, ..., :3].detach().cpu().numpy()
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
            if float(np.max(frame)) <= 1.0:
                frame = frame * 255.0
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame[..., :3]
    except Exception:
        return None


def main() -> None:
    env_id = resolve_env_id(args.task, args.robot)
    cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
    use_cam = bool(getattr(args, "enable_cameras", False))
    # 未显式传 --steps 时按任务×机型自动拉满 schedule
    if "--steps" not in __import__("sys").argv:
        args.steps = _TASK_STEPS.get((args.task, args.robot), max(args.steps, 360))
    disable_debug_vis(cfg)
    if hasattr(cfg, "scene"):
        cfg.scene.num_envs = 1
        try:
            attach_camera(cfg, args.task, use_cam, robot=args.robot)
        except Exception as e:
            print(f"[warn] camera attach skipped: {e}")
    # 录制关闭成功终止，避免抬升途中打断脚本相位
    if hasattr(cfg, "terminations") and hasattr(cfg.terminations, "success"):
        cfg.terminations.success = None
    # 脚本相位可能长于默认 20 s（约 30 Hz），避免录到一半被 episode 截断
    if hasattr(cfg, "episode_length_s"):
        cfg.episode_length_s = max(float(cfg.episode_length_s), args.steps / 30.0 + 5.0)

    env = gym.make(env_id, cfg=cfg, render_mode="rgb_array").unwrapped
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
    imageio.mimsave(out_path, frames, fps=args.fps)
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

    _code = 0
    try:
        main()
    except Exception as _exc:
        print(f"[err] {_exc}")
        _code = 1
    # 切勿在失败路径调用 simulation_app.close()：Kit 内可能 os._exit(0) 掩盖红灯
    if _code != 0:
        print(f"[exit] non-zero={_code}", flush=True)
        _os._exit(_code)
    try:
        simulation_app.close()
    except Exception:
        pass
    _os._exit(0)
