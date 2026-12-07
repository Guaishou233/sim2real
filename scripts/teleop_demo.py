#!/usr/bin/env python3
"""传送带翻箱遥操、场景播放和单臂 Piper 开环抓放。

根据任务 YAML 读取场景 USD、物理和机器人，再用 Isaac Lab 重建场景并挂载资产。
翻箱默认使用 ConveyorBelt.usd；单臂抓放使用 PickPlace.usda。

- 默认 ``--policy teleop``：``UsdTeleopEnv``，任务 YAML 的 ``teleop.mode`` 默认为键盘逐关节控制。
- ``--teleop-mode`` 可覆盖输入模式；真机反馈需显式选择 ``real_robot``。按 P 或关闭窗口后落盘。
- ``--policy scripted``：``UsdTaskEnv``。翻箱保持关节姿态，抓放执行开环关节序列。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import launch_simulation
from simulation_rl_infra import parse_launcher_args

parser = argparse.ArgumentParser(description="USD task teleoperation / scripted playback")
parser.add_argument("--task", default="box_flip", choices=["box_flip", "pick_place"])
parser.add_argument("--robot", default=None, help="可选：资产 ID 或机型名（如 lemo）；省略时使用任务 YAML")
parser.add_argument("--steps", type=int, help="脚本步数上限，默认翻箱 240 步，抓放执行完整计划")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--episodes", type=int, default=1, help="抓放采集回合数，依次使用 seed、seed+1 等")
parser.add_argument("--alignment-radius-m", type=float, help="抓取中心 XY 随机圆盘半径（米），默认 0.06，0 表示对正")
parser.add_argument("--fixed-box", action="store_true", help="抓放使用原场景的固定盒子，仍可随机采样抓点")
parser.add_argument("--rgbd", action=argparse.BooleanOptionalAction, default=None,
                    help="录制基座和腕部视频、深度和实例分割；新采集默认开启，动作回放可显式开启")
parser.add_argument("--camera-stride", type=int, metavar="STEPS", help="两路相机每隔几个物理步采样一次，默认 3")
parser.add_argument("--replay", type=Path, help="在同一抓放场景重发已记录的动作")
parser.add_argument("--pairs", choices=["pilot", "production", "rotation"],
                    help="成对样本：pilot 为前5场景A+B共165条，production为剩余A，rotation为可选C")
parser.add_argument("--pair-scene-start", type=int, help="成对采样起始场景编号")
parser.add_argument("--pair-scene-count", type=int, help="成对采样场景数")
parser.add_argument("--pair-margin-center-mm", type=int, default=0, help="A/B密集扫描中心平移，整数mm，范围-5至5")
parser.add_argument("--pair-physics-jitter", action="store_true", help="A组质量和摩擦乘U(0.9,1.1)，记录物理种子")
parser.add_argument("--pair-max-runs", type=int, help="限制新生成的完整回合数，用于验证和断点续跑")
parser.add_argument("--pair-report", type=Path, help="量产/C组使用已通过验收的pilot_report.json")
_REPO_ROOT = Path(__file__).resolve().parents[1]
parser.add_argument("--out_dir", type=Path, help="数据输出目录；抓放按标签存入子目录")
parser.add_argument("--failed_dir", type=Path, help="翻箱脚本失败回合目录")
parser.add_argument("--policy", default="teleop", choices=["teleop", "scripted"])
parser.add_argument("--teleop-mode", choices=["real_robot", "keyboard"], default=None,
                    help="覆盖任务配置 teleop.mode；默认 keyboard 键盘关节控制，real_robot 为真机 ROS 2 反馈")
parser.add_argument("--teleop-station", metavar="NAME", help="real_robot 模式按机型选择主臂；local 使用当前 ROS 环境")
parser.add_argument("--check", action="store_true", help="真实主臂短时验证，读取反馈并步进仿真后自动断开")
parser.add_argument("--log-joints", action="store_true", help="每两秒输出一次遥操目标和仿真实测关节值")
parser.add_argument("--show-deformable-collision", action="store_true",
                    help="在遥操主视口叠加 PhysX 软体碰撞表面的实时线框")
parser.add_argument(
    "--scene_usd",
    default="",
    help="覆盖所选任务 YAML 里的场景 USD",
)
args = parse_launcher_args(parser)
# Camera sensors are installed inside the env after Kit starts.
args.enable_cameras = True
if args.task == "pick_place":
    if args.rgbd is None:
        args.rgbd = args.replay is None
    args.enable_cameras = args.rgbd
    if args.camera_stride is not None and (args.camera_stride < 1 or not args.rgbd):
        parser.error("--camera-stride 需要录制相机，且必须为正整数")
    if args.policy != "scripted":
        parser.error("pick_place 使用 --policy scripted")
    if args.seed < 0 or args.episodes < 1 or (args.steps is not None and args.steps < 1):
        parser.error("抓放需要非负种子、正数回合数和正数步数")
    if args.alignment_radius_m is not None and (not math.isfinite(args.alignment_radius_m) or args.alignment_radius_m < 0):
        parser.error("--alignment-radius-m 必须是非负有限值")
    if args.replay is not None and (args.alignment_radius_m is not None or args.episodes != 1 or args.fixed_box):
        parser.error("--replay 使用该回合记录的场景、盒子及抓取点")
    if args.failed_dir is not None:
        parser.error("抓放使用 --out_dir，其下按 success / failed / incomplete 分类")
    if args.pairs:
        if (args.replay or args.fixed_box or args.alignment_radius_m is not None or args.steps is not None
                or args.episodes != 1 or not args.rgbd or args.camera_stride not in (None, 3)):
            parser.error("--pairs 固定场景、完整519步和相机stride=3，不能搭配回放/固定盒子/随机半径/截步/回合数/关闭RGBD")
        if args.pair_scene_start is not None and args.pair_scene_start < 0:
            parser.error("--pair-scene-start 必须非负")
        if not -5 <= args.pair_margin_center_mm <= 5:
            parser.error("--pair-margin-center-mm 必须在-5到5之间")
        if any(value is not None and value < 1 for value in (args.pair_scene_count, args.pair_max_runs)):
            parser.error("成对场景数和回合上限必须为正整数")
        if args.pairs == "pilot" and args.pair_physics_jitter:
            parser.error("试点A/B不加扰动；先检查B组确定性")
elif (args.episodes != 1 or args.alignment_radius_m is not None or args.replay is not None or args.fixed_box
      or args.rgbd is not None or args.camera_stride is not None or args.pairs):
    parser.error("抓放采集参数仅适用于 pick_place")
if not args.pairs and (args.pair_scene_start is not None or args.pair_scene_count is not None
                       or args.pair_physics_jitter or args.pair_max_runs is not None or args.pair_report is not None
                       or args.pair_margin_center_mm != 0):
    parser.error("--pair-* 参数需要 --pairs")
if args.policy == "scripted" and args.teleop_mode is not None:
    parser.error("--teleop-mode 只用于遥操，不能与 --policy scripted 一起使用")
teleop_settings = {}
if args.teleop_station and args.policy != "teleop":
    parser.error("--teleop-station 只适用于遥操工作站")
if args.policy != "scripted":
    from simulation_rl_infra.teleop import load_teleop_settings

    teleop_settings = load_teleop_settings(
        args.task, args.robot, mode=args.teleop_mode, station_name=args.teleop_station,
    )
    args.robot = teleop_settings["robot_asset_id"]
    if not args.check and getattr(args, "visualizer", None) is None:
        args.visualizer = ["kit"]
    if not args.check and os.environ.get("HEADLESS") == "1":
        os.environ["HEADLESS"] = "0"
        print("[teleop] 已忽略 HEADLESS=1，否则 Kit 窗口不会出现。", flush=True)
    station = teleop_settings.get("real_robot", {}).get("station", {})
    print(f"[teleop] 机型={args.robot} 输入={teleop_settings['mode']} "
          f"来源={station.get('ssh_host', 'local')}", flush=True)
if args.check and teleop_settings.get("mode") != "real_robot":
    parser.error("--check 只适用于真实主臂遥操")
if args.show_deformable_collision and (args.policy != "teleop" or args.check or "kit" not in (args.visualizer or [])):
    parser.error("--show-deformable-collision 需要遥操模式和 --viz kit")
if args.check:
    os.environ["HEADLESS"] = "1"


def _subscribe_stop(stop_flag: list[bool]):
    import carb
    import omni

    appwindow = omni.appwindow.get_default_app_window()
    keyboard = appwindow.get_keyboard()
    input_iface = carb.input.acquire_input_interface()

    def _on_event(event, *_args, **_kwargs):
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return True
        if str(event.input.name).upper() == "P":
            stop_flag[0] = True
        return True

    sub = input_iface.subscribe_to_keyboard_events(keyboard, lambda event, *a, fn=_on_event: fn(event, *a))
    return input_iface, keyboard, sub


def _as_float(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)[0]
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _flag(info: dict, name: str) -> bool:
    value = info.get(name, False)
    if isinstance(value, (list, tuple)):
        value = value[0] if value else False
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1)[0]
    if hasattr(value, "item"):
        return bool(value.item())
    return bool(value)


def _pose_text(values) -> str:
    return "(" + ", ".join(f"{float(value):.4f}" for value in values) + ")"


def _log_robot_spawn(cfg) -> None:
    spawns = tuple(getattr(cfg, "robot_spawns", ()) or ())
    if not spawns:
        spawn = getattr(cfg, "robot_spawn", None)
        if spawn is None:
            print("[robot] 未配置 robot.spawn_points，使用 USD 自带机器人或静态位置", flush=True)
            return
        spawns = (spawn,)
    for spawn in spawns:
        print(
            f"[robot] {spawn.name} prim={spawn.prim_path} "
            f"pos={_pose_text(spawn.base_pos)} rot(wxyz)={_pose_text(spawn.base_rot)} "
            f"USD={spawn.side or '-'}",
            flush=True,
        )


def _log_robot_root(env) -> None:
    from simulation_rl_infra.sim_tensors import as_torch

    runtime = getattr(env, "runtime", None)
    if runtime is None:
        return
    robots = getattr(runtime, "robots", None) or {}
    if not robots:
        robot = getattr(runtime, "robot", None)
        robots = {"robot": robot} if robot is not None else {}
    for name, robot in robots.items():
        root = as_torch(robot.data.root_link_pos_w)[0]
        print(f"[robot] {name} 物理根位姿 pos={_pose_text(root)}", flush=True)
        names = list(robot.body_names)
        positions = as_torch(robot.data.body_link_pos_w)[0]
        for body in ("base_link", "left_base_link", "right_base_link"):
            if body in names:
                print(f"[robot] {name}/{body} pos={_pose_text(positions[names.index(body)])}", flush=True)


def _run_pick_place(env, kit_app) -> int:
    from collections import Counter
    from simulation_rl_infra.tasks.pick_place.replay import read_replay

    if args.pairs:
        from simulation_rl_infra.tasks.pick_place.pairs import run_pairs

        return run_pairs(env, kit_app, root=args.out_dir or _REPO_ROOT / "outputs/pick_place/run_pairs_v1",
                         mode=args.pairs, scene_start=args.pair_scene_start, scene_count=args.pair_scene_count,
                         seed=args.seed, physics_jitter=args.pair_physics_jitter,
                         max_runs=args.pair_max_runs, pilot_report=args.pair_report,
                         margin_center_mm=args.pair_margin_center_mm)

    root = args.out_dir or _REPO_ROOT / "outputs" / "pick_place"
    options = {"fixed_box": args.fixed_box, "rgbd": args.rgbd, "camera_stride": args.camera_stride or 3}
    if args.replay:
        options.update(replay=read_replay(args.replay), replay_path=args.replay)
    elif args.alignment_radius_m is not None:
        options["alignment_radius_m"] = args.alignment_radius_m
    counts = Counter()
    manifest = root / f"episodes_{time.time_ns()}.jsonl"
    for index in range(args.episodes):
        env.reset(seed=args.seed + index, options=options)
        for action in env.actions[:args.steps]:
            if not kit_app.is_running():
                break
            env.step(action)
        complete = env.tick == len(env.actions)
        path = env.record.write(root, completed=complete)
        metrics = env.record.episode.metrics
        meta = env.record.metadata
        item = {"file": str(path.relative_to(root)), "seed": env.record.episode.seed, "metrics": metrics,
                "box": meta["object_variant"], "alignment_radius_m": meta["alignment_radius_m"],
                "alignment_offset_xy_m": meta["offset_xy_m"], "rgbd": args.rgbd}
        if env.vision is not None:
            archive = path.with_suffix(".rgbd.zip")
            item["rgbd_archive"] = str(archive.relative_to(root))
            item["videos"] = {name: str(video.relative_to(root))
                              for name, video in env.vision.media_paths(archive).items()}
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        counts[metrics["reason"]] += 1
        print(f"[pick_place] seed={env.record.episode.seed} offset_xy_m={_pose_text(env.record.metadata['offset_xy_m'])} "
              f"result={metrics['reason']} steps={env.tick} -> {path}", flush=True)
        if not kit_app.is_running():
            break
    print(f"[pick_place] {dict(counts)} -> {manifest}", flush=True)
    return int("incomplete" in counts)


def main() -> int:
    import omni.kit.app

    from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
    from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg, make_scripted_env, make_teleop_env
    from simulation_rl_infra.tasks.registry import resolve_env_id

    teleop = args.policy != "scripted"
    with ExitStack() as cleanup:
        if teleop:
            cfg = build_teleop_cfg(args.task, args.robot, usd_path=args.scene_usd or None)
            cfg.show_deformable_collision = args.show_deformable_collision
            env = make_teleop_env(cfg, seed=args.seed)
            env_id = env.usd_path
        else:
            cfg = build_scripted_cfg(args.task, args.robot, usd_path=args.scene_usd or None)
            if args.device:
                cfg.device = args.device
            env = make_scripted_env(cfg, seed=args.seed)
            env_id = resolve_env_id(args.task, args.robot) if args.task == "box_flip" else args.task
        cleanup.callback(env.close)
        print(f"[{args.policy}] 打开 {cfg.usd_path}", flush=True)
        _log_robot_spawn(cfg)
        if args.task == "pick_place":
            return _run_pick_place(env, omni.kit.app.get_app())
        action_dim = env.action_spec.action_dim
        obs, _ = env.reset(seed=args.seed)
        if cfg.cameras:
            print(f"[camera] RGB={', '.join(cfg.cameras)}", flush=True)
        _log_robot_root(env)
        episode = EpisodeRecord(
            task_name=args.task, env_id=str(env_id), robot_asset_id=cfg.robot_asset_id,
            instruction=getattr(cfg, "default_instruction", ""), seed=args.seed,
            action_config=env.action_spec.to_config(), source="teleop" if teleop else "scripted",
            metrics={"env_line": "teleop" if teleop else "scripted",
                     "input_mode": teleop_settings.get("mode", "scripted")},
        )
        stop = [False]
        keyboard = real_input = None
        if teleop and teleop_settings["mode"] == "keyboard":
            from simulation_rl_infra.teleop import JointKeyboardController

            keyboard = JointKeyboardController(env.action_adapter, **teleop_settings.get("keyboard", {}))
            cleanup.callback(keyboard.close)
            keyboard.subscribe()
            print(keyboard, flush=True)
        elif teleop:
            from simulation_rl_infra.teleop import Ros2JointInput

            if not args.check:
                input_iface, device, sub = _subscribe_stop(stop)
                cleanup.callback(input_iface.unsubscribe_to_keyboard_events, device, sub)
            real_input = Ros2JointInput(env.action_spec, teleop_settings.get("real_robot", {}))
            cleanup.callback(real_input.close)
            real_input.start()
        dt = 1.0 / cfg.control_hz if cfg.control_hz else env.runtime.sim.get_physics_dt()
        last_action = obs["policy"]["joint_state"][0].detach().cpu().numpy().copy()
        was_ready = False
        next_joint_log = 0.0
        kit_app = omni.kit.app.get_app()
        success = False
        step_i = 0
        check_deadline = time.monotonic() + 12
        check_steps = 0
        while kit_app.is_running():
            frame_start = time.monotonic()
            if stop[0] or (keyboard is not None and keyboard.stop_requested):
                break
            if not teleop and step_i >= (240 if args.steps is None else args.steps):
                break
            ready = True
            if keyboard is not None:
                action = keyboard.advance(dt)
            elif real_input is not None:
                sample = real_input.read_action()
                ready = sample is not None
                if ready:
                    last_action = sample
                elif was_ready:
                    # Stop following on stale feedback; do not keep approaching
                    # a distant old goal, and do not replace missing input by zero.
                    last_action = obs["policy"]["joint_state"][0].detach().cpu().numpy().copy()
                action = last_action.copy()
            else:
                action = obs["policy"]["joint_state"][0].detach().cpu().numpy().copy()
            obs, reward, terminated, truncated, info = env.step(action)
            if args.check:
                check_steps = check_steps + 1 if ready else 0
                if check_steps == 20:
                    measured = obs["policy"]["joint_state"][0].detach().cpu().tolist()
                    print(f"[check] {cfg.robot_asset_id} {check_steps} steps, "
                          f"target={_pose_text(action)} measured={_pose_text(measured)}", flush=True)
                    return 0
                if time.monotonic() > check_deadline:
                    raise TimeoutError("短时验证未连续收到新鲜的主臂反馈")
            if args.log_joints and teleop and ready and frame_start >= next_joint_log:
                measured = obs["policy"]["joint_state"][0].detach().cpu().tolist()
                print(f"[teleop/joints] target={_pose_text(action)} measured={_pose_text(measured)}", flush=True)
                next_joint_log = frame_start + 2.0
            info = info if isinstance(info, dict) else {}
            done = _flag({"done": terminated}, "done") or _flag({"done": truncated}, "done")
            success = _flag(info, "success") or success
            if ready:
                episode.append(
                    TrajectoryStep(observation={"step": step_i}, action=action.tolist(),
                                   reward=_as_float(reward), done=done, success=_flag(info, "success"))
                )
            was_ready = ready
            step_i += 1
            if done and not teleop:
                break
            if teleop:
                time.sleep(max(0.0, dt - (time.monotonic() - frame_start)))
        if args.check:
            return 1
        episode.metrics.update({"length": episode.length, "success": success, "return_sum": episode.return_sum})
        demo_root = _REPO_ROOT / "outputs" / "demos"
        out_root = (args.out_dir or demo_root / "full") if success or teleop else (args.failed_dir or demo_root / "failed")
        out_root.mkdir(parents=True, exist_ok=True)
        label = teleop_settings.get("mode", args.policy)
        out = TrajectoryWriter(out_root).write(
            episode, name=f"{label}_{args.task}_{cfg.robot}_{args.seed}_{time.time_ns()}.json"
        )
        print(f"[ok] demo -> {out} steps={episode.length} success={success} action_dim={action_dim}")
        return 0 if success or teleop else 1


if __name__ == "__main__":
    with launch_simulation(None, args):
        try:
            raise SystemExit(main())
        except SystemExit:
            raise
        except Exception as exc:
            print(f"[err] {exc}")
            raise SystemExit(1) from exc
