#!/usr/bin/env python3
"""遥操 / 演示采集入口。

键盘遥操直接打开场景 USD（默认 ``assets/Sences/ConveyorBeltdemo.usd``），
播放方式与在 Isaac Sim 里打开该文件后点 Play 相同，不再按任务配置重搭场景。
脚本策略走 ``ManagerBasedScriptedEnv``。两条线都不实例化 RL 的 ``ManagerBasedRLEnv``。

- `--policy keyboard`：双手关节键盘，按住持续转动，松开停住
- `--policy scripted`：无头无键盘时用脚本策略落完整轨（joint / gripper / 7D / success）

Piper 左臂：J1 W/S，J2 A/D，J3 Y/H，J4 U/J，J5 Q/E，J6 I/K，夹爪 L。
Piper 右臂：J1 ↑/↓，J2 ←/→，J3 PageUp/PageDown，J4 8/2，J5 4/6，J6 7/9，夹爪 0。
OpenArm 肩关节左右镜像：J1 的 W/↑ 向前、S/↓ 向后，J2 的 A/→ 向外、D/← 向内。
另加第 7 关节：左臂 J7 O/L、夹爪 ;，右臂 J7 1/3、夹爪 0。
每组前一个键正向。夹爪键切换开合。软体袋子在合爪后的指缝中心进入袋内时闩住，夹爪打开后松开。
键盘遥操默认打开 Kit 视口，没有步数上限。先点击仿真窗口再按键，按 P 或关闭窗口后写出轨迹。
录像默认开启，`--no-record` 关闭 mp4。`--steps` 只限制脚本策略。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="SimRL-Infra teleop / demo recorder")
parser.add_argument("--task", default="pick_place", choices=["pick_place", "bimanual_box", "soft_lift", "nut_thread"])
parser.add_argument("--robot", default="openarm", choices=["openarm", "piper"])
parser.add_argument("--steps", type=int, default=400, help="脚本策略的步数上限。键盘遥操不使用这个上限")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--side", default="left", choices=["left", "right"], help="脚本策略记录 7D 时的主臂；键盘遥操始终双手")
_REPO_ROOT = Path(__file__).resolve().parents[1]
parser.add_argument("--out_dir", type=str, default=str(_REPO_ROOT / "outputs" / "demos" / "full"))
parser.add_argument("--failed_dir", type=str, default=str(_REPO_ROOT / "outputs" / "demos" / "failed"))
parser.add_argument("--pos_sensitivity", type=float, default=0.04)
parser.add_argument("--rot_sensitivity", type=float, default=0.08)
parser.add_argument("--policy", default="keyboard", choices=["keyboard", "scripted"])
parser.add_argument(
    "--scene_usd",
    default="",
    help="键盘遥操直接打开的场景 USD。默认 assets/Sences/ConveyorBeltdemo.usd",
)
# 未显式传 --steps 时，scripted 按任务×机型拉满（与 record_one_video 对齐）
_TASK_STEPS: dict[tuple[str, str], int] = {
    ("pick_place", "openarm"): 1500,
    ("pick_place", "piper"): 420,
    ("bimanual_box", "openarm"): 720,
    ("bimanual_box", "piper"): 620,
    # 与 record_one_video._TASK_STEPS 对齐，避免 hold 未到 done 就被截断
    ("soft_lift", "openarm"): 480,
    ("soft_lift", "piper"): 380,
    ("nut_thread", "openarm"): 1200,
    ("nut_thread", "piper"): 1100,
}
parser.add_argument(
    "--no_time_limit",
    action="store_true",
    help="兼容旧命令。键盘遥操现在本来就没有步数上限",
)
parser.add_argument(
    "--record",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="是否用前方相机写 mp4（默认开；--no-record 关闭）",
)
add_launcher_args(parser)
args = parser.parse_args()
if args.record:
    args.enable_cameras = True
if args.policy == "keyboard":
    # Lab 3 不传 --viz 就是无界面。遥操必须能看见并点击仿真窗口。
    if getattr(args, "visualizer", None) is None:
        args.visualizer = ["kit"]
    if os.environ.get("HEADLESS") == "1":
        os.environ["HEADLESS"] = "0"
        print("[teleop] 已忽略 HEADLESS=1，否则 Kit 窗口不会出现。", flush=True)
    if "kit" in (args.visualizer or []):
        print(
            "[teleop] 正在打开 Kit 视口。窗口出现后先点击它，再按键。"
            "按 P 或关闭窗口保存，没有步数上限。",
            flush=True,
        )

import time

import imageio.v2 as imageio
import numpy as np
import torch

from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg, make_scripted_env, make_teleop_env
from simulation_rl_infra.policy import ActionChunkBridge, HoldJointTeleop, build_scripted_demo
from simulation_rl_infra.policy.dual_arm_keyboard import DualArmKeyboard, control_help
from simulation_rl_infra.policy.grasp_latch import DeformableGraspLatch, finger_gap
from simulation_rl_infra.recording.front_camera import aim_camera, attach_camera, camera_view, grab
from simulation_rl_infra.tasks.common.bimanual import openarm_bi_joint_lists, piper_bi_joint_lists
from simulation_rl_infra.tasks.registry import resolve_env_id


def _joint_ids(robot, names: list[str]) -> list[int]:
    ids, _ = robot.find_joints(names, preserve_order=True)
    return list(ids)


def _arm_state(robot, ids: list[int]) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    q = robot.data.joint_pos[0, ids].detach().cpu().numpy().astype(np.float32)
    default = robot.data.default_joint_pos[0, ids].detach().cpu().numpy().astype(np.float32)
    limits = None
    if hasattr(robot.data, "soft_joint_pos_limits"):
        lim = robot.data.soft_joint_pos_limits[0, ids].detach().cpu().numpy().astype(np.float32)
        limits = (lim[:, 0], lim[:, 1])
    return q, default, limits


def _policy_vec(obs) -> list[float]:
    """展平 env 的 policy 观测，与 RSL / Robomimic BC 同源。"""
    if isinstance(obs, dict) or hasattr(obs, "keys"):
        pol = obs["policy"] if "policy" in obs else obs
    else:
        pol = obs
    arr = np.asarray(pol.detach().cpu().numpy() if hasattr(pol, "detach") else pol, dtype=np.float32)
    return arr.reshape(-1).tolist()


def main() -> int:
    if args.no_time_limit and args.policy != "keyboard":
        raise ValueError("--no_time_limit 只用于 --policy keyboard")
    if args.policy == "scripted" and "--steps" not in __import__("sys").argv:
        args.steps = _TASK_STEPS.get((args.task, args.robot), max(args.steps, 360))
    if args.policy == "keyboard":
        cfg = build_teleop_cfg(args.task, args.robot, usd_path=args.scene_usd or None)
        env_id = cfg.usd_path
        print(f"[teleop] 直接打开场景 USD，不按 --task/--robot 重搭: {cfg.usd_path}", flush=True)
    else:
        env_id = resolve_env_id(args.task, args.robot)
        cfg = build_scripted_cfg(args.task, args.robot)
    view = camera_view(args.task, args.robot)
    if hasattr(cfg, "sim"):
        from isaaclab.visualizers import VisualizerCfg

        cfg.sim.default_visualizer_cfg = VisualizerCfg(eye=view["eye"], lookat=view["lookat"])
    if args.record and args.policy != "keyboard":
        try:
            attach_camera(cfg, args.task, True, robot=args.robot)
        except Exception as exc:
            print(f"[warn] camera attach skipped: {exc}")
    if args.policy == "keyboard":
        env = make_teleop_env(cfg, seed=args.seed)
    else:
        env = make_scripted_env(cfg, seed=args.seed)
    obs, _ = env.reset(seed=args.seed)
    expected_act = int(env.action_space.shape[-1])
    robot_kind = getattr(env, "robot_kind", args.robot)
    if robot_kind == "openarm" and expected_act != 16:
        print(f"[warn] OpenArm action dim={expected_act}, expected 16")
    if robot_kind == "piper" and expected_act != 14:
        print(f"[warn] Piper action dim={expected_act}, expected 14")
    video_writer = None
    video_frames = 0
    video_path = None
    if args.record and args.policy != "keyboard":
        aim_camera(env, args.task, robot=args.robot)
        video_dir = Path("simulation_rl_infra/outputs/videos")
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"teleop_{args.task}_{args.robot}_{int(time.time())}.mp4"
        video_writer = imageio.get_writer(str(video_path), fps=30, macro_block_size=1)
        view = camera_view(args.task, args.robot)
        print(f"[teleop] recording camera eye={view['eye']} lookat={view['lookat']} -> {video_path}")
    elif args.policy == "keyboard":
        print("[teleop] 不往 USD 里加相机。请看 Kit 视口，画面与打开该 USD 后点 Play 相同。")
    else:
        print("[teleop] video recording off")

    bridge = ActionChunkBridge(primary_side=args.side)
    keyboard = None
    hold = None
    hold_limits: tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None] = (None, None)
    demo = None
    if args.policy == "keyboard":
        robot0 = env.scene["robot"]
        robot_kind = getattr(env, "robot_kind", args.robot)
        if robot_kind != args.robot:
            print(f"[teleop] --robot {args.robot} 不参与搭场景。USD 里的机器人是 {robot_kind}。", flush=True)
        left_names, right_names = openarm_bi_joint_lists() if robot_kind == "openarm" else piper_bi_joint_lists()
        left_ids = _joint_ids(robot0, left_names)
        right_ids = _joint_ids(robot0, right_names)
        q_l, d_l, lim_l = _arm_state(robot0, left_ids)
        q_r, d_r, lim_r = _arm_state(robot0, right_ids)
        hold = HoldJointTeleop(arm_dof=len(left_ids), primary_side=args.side)
        hold.reset(q_l, q_r, d_l, d_r)
        hold_limits = (lim_l, lim_r)
        keyboard = DualArmKeyboard(sensitivity=args.pos_sensitivity, arm_dof=hold.arm_dof)
        keyboard.reset()
        print(f"[teleop] line=teleop env={type(env).__name__} task={env_id} arm_dof={hold.arm_dof}")
        print(control_help(hold.arm_dof), end="")
        saved = "trajectory and video" if args.record else "trajectory"
        print(f"[teleop] 视口已打开，没有步数上限。先点击仿真窗口。按 P 或关闭窗口后保存{saved}。")
    else:
        demo = build_scripted_demo(env, args.task, args.robot)
        demo.reset()
        print(f"[teleop] line=scripted env={type(env).__name__} task={env_id}")

    episode = EpisodeRecord(
        task_name=getattr(cfg, "task_name", "") or args.task,
        env_id=env_id,
        robot_asset_id=getattr(cfg, "robot_asset_id", "") or f"{args.robot}_bi",
        instruction=getattr(cfg, "default_instruction", args.task),
        seed=args.seed,
        source="teleop" if args.policy == "keyboard" else "scripted",
        metrics={"env_line": "teleop" if args.policy == "keyboard" else "scripted"},
    )

    success = False
    stop_requested = False
    grip_l = 1.0
    grip_r = 1.0
    bag_latch = None
    if keyboard is not None:
        try:
            bag = env.scene["object"]
        except KeyError:
            bag = None
        # DeformableObjectData 也提供 root_pos_w（节点平均值），不能拿它来排除软体。
        deformable = bag is not None and hasattr(bag.data, "nodal_pos_w")
        if deformable:
            bag_latch = DeformableGraspLatch()
            print(
                "[teleop] a closed gripper pins nearby bag nodes when its finger-gap center is inside. "
                "Each hand carries its own pinched nodes, so the bag stretches instead of floating between the hands."
            )

    def _request_stop() -> None:
        nonlocal stop_requested
        stop_requested = True

    if keyboard is not None:
        keyboard.add_callback("P", _request_stop)

    import omni.kit.app

    kit_app = omni.kit.app.get_app()
    step_i = 0
    while kit_app.is_running():
        if stop_requested:
            break
        # 键盘遥操只在按 P 或关闭窗口时结束。--steps 只截断脚本策略。
        if args.policy != "keyboard" and step_i >= args.steps:
            break
        if args.record and step_i % 25 == 0:
            aim_camera(env, args.task, robot=args.robot)
        # BC/RSL 标签用步进前的 policy 观测 (s_t, a_t)
        policy_list = _policy_vec(obs)
        if demo is not None:
            act = demo.act()
            flat = act[0].detach().cpu().numpy() if act.ndim == 2 else act.detach().cpu().numpy()
            flat = np.asarray(flat, dtype=np.float32).reshape(-1)
            if flat.size != expected_act:
                raise RuntimeError(
                    f"scripted action dim {flat.size} != env action dim {expected_act}"
                )
            try:
                chunk7 = bridge.from_joint_position_action(flat).actions[0]
            except Exception:
                chunk7 = np.zeros(7, dtype=np.float32)
            joint_act = flat
            act = torch.as_tensor(joint_act, device=env.device, dtype=torch.float32).unsqueeze(0)
        else:
            left_rates, right_rates, grip_l, grip_r = keyboard.advance()
            # 7D 协议仍是主臂前 6 个关节速度加夹爪。OpenArm 第 7 关节在完整 joint action 里。
            rates6 = np.asarray(left_rates, dtype=np.float32).reshape(-1)[:6]
            chunk7 = np.concatenate([rates6, np.array([grip_l], dtype=np.float32)])
            joint_act = hold.step_bimanual(
                left_rates,
                right_rates,
                grip_l,
                grip_r,
                limits_left=hold_limits[0],
                limits_right=hold_limits[1],
            )
            act = torch.as_tensor(joint_act, device=env.device, dtype=torch.float32).unsqueeze(0)
            dim = env.action_space.shape[-1]
            if act.shape[-1] != dim:
                raise RuntimeError(
                    f"teleop action dim {act.shape[-1]} != env action dim {dim}; "
                    "refusing to pad because that mis-assigns the gripper"
                )

        obs, reward, terminated, truncated, info = env.step(act)
        if demo is not None:
            demo.post_step()
        elif bag_latch is not None:
            bag = env.scene["object"]
            nodes_now = bag.data.nodal_pos_w[0]
            center = nodes_now.mean(dim=0)
            left_gap = finger_gap(env.scene["robot"], args.robot, "left")
            right_gap = finger_gap(env.scene["robot"], args.robot, "right")
            if left_gap is not None and right_gap is not None:
                was_latched = bag_latch.latched
                before_sides = set(bag_latch.sides)
                # 软体表面有接触间隙，指腹贴在袋面上时中心会略超出节点包围盒。
                margin = 0.02 if args.robot == "openarm" else 0.0
                updated = bag_latch.update_nodes(
                    nodes_now.detach().cpu().numpy(),
                    left_gap[1],
                    right_gap[1],
                    float(grip_l) < 0.0,
                    float(grip_r) < 0.0,
                    nodes_now.amin(dim=0).detach().cpu().numpy(),
                    nodes_now.amax(dim=0).detach().cpu().numpy(),
                    margin=margin,
                    left_base=left_gap[0],
                    right_base=right_gap[0],
                )
                if bag_latch.latched and not was_latched:
                    print("[teleop] bag latched")
                elif bag_latch.sides > before_sides:
                    print("[teleop] both hands are pinching the bag")
                elif was_latched and not bag_latch.latched:
                    print("[teleop] bag released")
                if updated is not None:
                    nodes = bag.data.nodal_pos_w.clone()
                    nodes[0] = torch.as_tensor(updated, device=nodes.device, dtype=nodes.dtype)
                    bag.write_nodal_pos_to_sim_index(nodes)
                    if hasattr(bag, "write_nodal_velocity_to_sim_index") and hasattr(bag.data, "nodal_vel_w"):
                        vel = bag.data.nodal_vel_w.clone()
                        pinned = bag_latch.gripped_indices
                        vel[0, pinned] = 0.0
                        bag.write_nodal_velocity_to_sim_index(vel)
                    if float(updated[:, 2].mean()) > 0.30:
                        success = True
        try:
            env.sim.render()
            if args.record and "front_camera" in env.scene.sensors:
                env.scene["front_camera"].update(
                    dt=float(getattr(env, "step_dt", 1.0 / 30.0)),
                    force_recompute=True,
                )
        except Exception:
            pass
        if args.record and video_writer is not None:
            frame = grab(env)
            if frame is not None:
                video_writer.append_data(frame)
                video_frames += 1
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
                observation={"policy": policy_list, "step": step_i},
                action=np.asarray(joint_act, dtype=np.float32).reshape(-1).tolist(),
                reward=float(reward[0].item()) if hasattr(reward, "__getitem__") else float(reward),
                done=done,
                success=success,
                joint_pos=jp,
                gripper=g,
                action_chunk_7d=np.asarray(chunk7, dtype=np.float32).reshape(-1).tolist(),
                camera_keys=["front_camera", "wrist_camera"] if args.record else [],
                info={
                    "policy": args.policy,
                    "side": args.side,
                    "bag_latched": bool(bag_latch.latched) if bag_latch is not None else False,
                    "action_dim": int(np.asarray(joint_act).reshape(-1).size),
                    "policy_dim": len(policy_list),
                },
            )
        )
        step_i += 1
        if demo is not None and demo.phase == "done" and step_i - demo._phase_t0 > 12:
            break
        if done and args.policy != "keyboard":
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
    episode.metrics["video_frames"] = video_frames
    episode.metrics["action_dim"] = expected_act
    if episode.length > 0 and isinstance(episode.steps[0].observation, dict):
        episode.metrics["policy_dim"] = len(episode.steps[0].observation.get("policy") or [])
    if video_writer is not None:
        video_writer.close()
        video_writer = None
        print(f"[ok] video -> {video_path} frames={video_frames}")
    physics_ok = bool(episode.metrics.get("physics_ok", True))
    keep = bool(success) and (args.policy != "scripted" or physics_ok)
    out_root = Path(args.out_dir if keep else args.failed_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out = TrajectoryWriter(out_root).write(
        episode, name=f"{args.policy}_{args.task}_{args.robot}_{args.seed}_{int(episode.created_at)}.json"
    )
    env.close()
    print(
        f"[ok] demo -> {out} steps={episode.length} success={success} "
        f"physics_ok={physics_ok} kept={keep} action_dim={expected_act}"
    )
    return 0 if keep or args.policy == "keyboard" else 1


if __name__ == "__main__":
    with launch_simulation(None, args):
        try:
            raise SystemExit(main())
        except SystemExit:
            raise
        except Exception as _exc:
            print(f"[err] {_exc}")
            raise SystemExit(1) from _exc
