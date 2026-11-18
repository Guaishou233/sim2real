#!/usr/bin/env python3
"""传送带翻快递盒的遥操和策略脚本。

两条线都先读取任务配置 ``simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml``
里的场景 USD、物理和机器人，再用 Isaac Lab 标准链路（``SimulationContext`` +
``InteractiveScene``）重建。场景 USD 里没有机械臂，配置里的 ``robot`` 段会把
对应机型挂到 USD 中配置的生成点。传送带速度以 USD 为准。

- 默认 ``--policy teleop``：``UsdTeleopEnv``，从任务 YAML 的 ``teleop.mode`` 选择真机或键盘。
- ``--teleop-mode keyboard``：键盘逐关节控制；兼容旧 ``--policy keyboard``。按 P 或关闭窗口后落盘。
- ``--policy scripted``：``UsdTaskEnv``。按步播放，并记录快递盒是否翻面。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="ConveyorBelt.usd teleop / scripted playback")
parser.add_argument("--task", default="box_flip", choices=["box_flip"])
parser.add_argument("--robot", default=None, help="可选：资产 ID 或机型名（如 lemo）；省略时使用任务 YAML")
parser.add_argument("--steps", type=int, default=240, help="策略脚本的步数上限，遥操不使用这个上限")
parser.add_argument("--seed", type=int, default=0)
_REPO_ROOT = Path(__file__).resolve().parents[1]
parser.add_argument("--out_dir", type=str, default=str(_REPO_ROOT / "outputs" / "demos" / "full"))
parser.add_argument("--failed_dir", type=str, default=str(_REPO_ROOT / "outputs" / "demos" / "failed"))
parser.add_argument("--policy", default="teleop", choices=["teleop", "keyboard", "scripted"])
parser.add_argument("--teleop-mode", choices=["real_robot", "keyboard"], default=None,
                    help="覆盖任务配置 teleop.mode；默认真机 ROS 2 反馈，keyboard 为键盘关节控制")
parser.add_argument("--teleop-station", metavar="NAME", help="默认按机型选择主臂；local 使用当前 ROS 环境")
parser.add_argument("--check", action="store_true", help="真实主臂短时验证，读取反馈并步进仿真后自动断开")
parser.add_argument("--log-joints", action="store_true", help="每两秒输出一次遥操目标和仿真实测关节值")
parser.add_argument(
    "--scene_usd",
    default="",
    help="覆盖任务表里的场景 USD。默认 assets/Sences/ConveyorBelt.usd",
)
add_launcher_args(parser)
args = parser.parse_args()
# Camera sensors are installed inside the env after Kit starts.
args.enable_cameras = True
if args.policy == "scripted" and args.teleop_mode is not None:
    parser.error("--teleop-mode 只用于遥操，不能与 --policy scripted 一起使用")
if args.policy == "keyboard" and args.teleop_mode == "real_robot":
    parser.error("--policy keyboard 与 --teleop-mode real_robot 冲突")
teleop_settings = {}
if args.teleop_station and args.policy != "teleop":
    parser.error("--teleop-station 只适用于遥操工作站")
if args.policy != "scripted":
    from simulation_rl_infra.teleop import load_teleop_settings

    teleop_settings = load_teleop_settings(
        args.task, args.robot, mode="keyboard" if args.policy == "keyboard" else args.teleop_mode,
        station_name=args.teleop_station,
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
    runtime = getattr(env, "runtime", None)
    if runtime is None:
        return
    robots = getattr(runtime, "robots", None) or {}
    if not robots:
        robot = getattr(runtime, "robot", None)
        robots = {"robot": robot} if robot is not None else {}
    for name, robot in robots.items():
        root = robot.data.root_link_pos_w[0]
        print(f"[robot] {name} 物理根位姿 pos={_pose_text(root)}", flush=True)
        names = list(robot.body_names)
        positions = robot.data.body_link_pos_w[0]
        for body in ("base_link", "left_base_link", "right_base_link"):
            if body in names:
                print(f"[robot] {name}/{body} pos={_pose_text(positions[names.index(body)])}", flush=True)


def main() -> int:
    import omni.kit.app

    from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
    from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg, make_scripted_env, make_teleop_env
    from simulation_rl_infra.tasks.registry import resolve_env_id

    teleop = args.policy != "scripted"
    with ExitStack() as cleanup:
        if teleop:
            cfg = build_teleop_cfg(args.task, args.robot, usd_path=args.scene_usd or None)
            env = make_teleop_env(cfg, seed=args.seed)
            env_id = cfg.usd_path
        else:
            cfg = build_scripted_cfg(args.task, args.robot)
            env = make_scripted_env(cfg, seed=args.seed)
            env_id = resolve_env_id(args.task, args.robot)
        cleanup.callback(env.close)
        print(f"[{args.policy}] 打开 {cfg.usd_path}", flush=True)
        _log_robot_spawn(cfg)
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
        dt = env.runtime.sim.get_physics_dt()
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
            if not teleop and step_i >= args.steps:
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
        out_root = Path(args.out_dir if success or teleop else args.failed_dir)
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
