#!/usr/bin/env python3
"""遥操 / 演示采集入口。

- `--policy keyboard`：双手关节键盘，按住持续转动，松开停住
- `--policy scripted`：无头无键盘时用脚本策略落完整轨（joint / gripper / 7D / success）

Piper 左臂：J1 W/S，J2 A/D，J3 Y/H，J4 U/J，J5 Q/E，J6 I/K，夹爪 L。
Piper 右臂：J1 ↑/↓，J2 ←/→，J3 PageUp/PageDown，J4 8/2，J5 4/6，J6 7/9，夹爪 0。
OpenArm 肩关节左右镜像：J1 的 W/↑ 向前、S/↓ 向后，J2 的 A/→ 向外、D/← 向内。
另加第 7 关节：左臂 J7 O/L、夹爪 ;，右臂 J7 1/3、夹爪 0。
每组前一个键正向。夹爪键切换开合。软体袋子在合爪后的指缝中心进入袋内时闩住，夹爪打开后松开。
功能测试加 `--no_time_limit`。录像默认开启，`--no-record` 关闭 mp4。按 P 或关闭窗口后写出轨迹。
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
parser.add_argument("--side", default="left", choices=["left", "right"], help="脚本策略记录 7D 时的主臂；键盘遥操始终双手")
parser.add_argument("--out_dir", type=str, default="simulation_rl_infra/outputs/demos")
parser.add_argument("--pos_sensitivity", type=float, default=0.04)
parser.add_argument("--rot_sensitivity", type=float, default=0.08)
parser.add_argument("--policy", default="keyboard", choices=["keyboard", "scripted"])
parser.add_argument(
    "--no_time_limit",
    action="store_true",
    help="键盘功能测试：关闭环境超时和 --steps 上限，按 P 或关闭仿真窗口后保存轨迹；开启录像时同时保存视频",
)
parser.add_argument(
    "--record",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="是否用前方相机写 mp4（默认开；--no-record 关闭）",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.record and not getattr(args, "enable_cameras", False):
    args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import time

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

import simulation_rl_infra

simulation_rl_infra.register_tasks()
from isaaclab_tasks.utils import load_cfg_from_registry
from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep, TrajectoryWriter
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


def main() -> int:
    env_id = resolve_env_id(args.task, args.robot)
    cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
    if args.no_time_limit and args.policy != "keyboard":
        raise ValueError("--no_time_limit 只用于 --policy keyboard")
    if hasattr(cfg, "terminations") and hasattr(cfg.terminations, "success"):
        cfg.terminations.success = None
    if args.no_time_limit and hasattr(cfg, "terminations") and hasattr(cfg.terminations, "time_out"):
        cfg.terminations.time_out = None
    if hasattr(cfg, "scene"):
        cfg.scene.num_envs = 1
        view = camera_view(args.task, args.robot)
        if hasattr(cfg, "viewer"):
            cfg.viewer.eye = view["eye"]
            cfg.viewer.lookat = view["lookat"]
        if args.record:
            try:
                attach_camera(cfg, args.task, True, robot=args.robot)
            except Exception as exc:
                print(f"[warn] camera attach skipped: {exc}")
    env = gym.make(env_id, cfg=cfg).unwrapped
    env.reset(seed=args.seed)
    video_writer = None
    video_frames = 0
    video_path = None
    if args.record:
        aim_camera(env, args.task, robot=args.robot)
        video_dir = Path("simulation_rl_infra/outputs/videos")
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"teleop_{args.task}_{args.robot}_{int(time.time())}.mp4"
        video_writer = imageio.get_writer(str(video_path), fps=30)
        view = camera_view(args.task, args.robot)
        print(f"[teleop] recording camera eye={view['eye']} lookat={view['lookat']} -> {video_path}")
    else:
        print("[teleop] video recording off")

    bridge = ActionChunkBridge(primary_side=args.side)
    keyboard = None
    hold = None
    hold_limits: tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None] = (None, None)
    demo = None
    if args.policy == "keyboard":
        robot0 = env.scene["robot"]
        left_names, right_names = openarm_bi_joint_lists() if args.robot == "openarm" else piper_bi_joint_lists()
        left_ids = _joint_ids(robot0, left_names)
        right_ids = _joint_ids(robot0, right_names)
        q_l, d_l, lim_l = _arm_state(robot0, left_ids)
        q_r, d_r, lim_r = _arm_state(robot0, right_ids)
        hold = HoldJointTeleop(arm_dof=len(left_ids), primary_side=args.side)
        hold.reset(q_l, q_r, d_l, d_r)
        hold_limits = (lim_l, lim_r)
        keyboard = DualArmKeyboard(sensitivity=args.pos_sensitivity, arm_dof=hold.arm_dof)
        keyboard.reset()
        print(f"[teleop] keyboard env={env_id} arm_dof={hold.arm_dof}")
        print(control_help(hold.arm_dof), end="")
        if args.no_time_limit:
            saved = "trajectory and video" if args.record else "trajectory"
            print(f"[teleop] no time limit. Press P or close the window to save the {saved} and exit.")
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

    step_i = 0
    while simulation_app.is_running():
        if stop_requested:
            break
        if not args.no_time_limit and step_i >= args.steps:
            break
        if args.record and step_i % 25 == 0:
            aim_camera(env, args.task, robot=args.robot)
        if demo is not None:
            act = demo.act()
            flat = act[0].detach().cpu().numpy() if act.ndim == 2 else act.detach().cpu().numpy()
            chunk7 = bridge.from_joint_position_action(flat).actions[0]
            joint_act = flat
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
                    bag.write_nodal_pos_to_sim(nodes)
                    if hasattr(bag, "write_nodal_velocity_to_sim") and hasattr(bag.data, "nodal_vel_w"):
                        vel = bag.data.nodal_vel_w.clone()
                        pinned = bag_latch.gripped_indices
                        vel[0, pinned] = 0.0
                        bag.write_nodal_velocity_to_sim(vel)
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
                observation={"step": step_i},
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
                },
            )
        )
        step_i += 1
        if demo is not None and demo.phase == "done" and step_i - demo._phase_t0 > 12:
            break
        if done and not args.no_time_limit:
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
    if video_writer is not None:
        video_writer.close()
        video_writer = None
        print(f"[ok] video -> {video_path} frames={video_frames}")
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
