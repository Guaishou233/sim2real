"""Run the frozen production AZ1 Duo and Speed SimBoard in the configured box-flip scene."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")
CONTROL_HZ = 30
DEFAULT_CKPT = (ROOT / "assets/data/model/AZ1_1114g_scratch_gc14_onconv_nostill_1113jrecipe_big768x12"
                / "step_017000.pt")


class BoardClock:
    """Pace control ticks against a monotonic clock and report actual throughput."""

    def __init__(self, env):
        self.sim = env.runtime.sim
        self.start = self.deadline = time.perf_counter()
        self.last_tick_end = self.start
        self.last_display = self.start
        self.display_cost = 1 / 60

    def rgb(self, env, obs):
        policy = obs["policy"]
        if CAMERAS[0] not in policy:
            policy.update(env.capture_rgb())
            self.last_display = time.perf_counter()
        return policy

    def finish_tick(self):
        now = time.perf_counter()
        deadline = self.deadline + 1 / CONTROL_HZ
        since_display = now - self.last_display
        if self.sim.has_gui and (since_display >= 0.1 or
                                 (since_display >= 1 / CONTROL_HZ and now + self.display_cost <= deadline)):
            self.sim.render()
            self.last_display = time.perf_counter()
            self.display_cost = self.last_display - now
        now = time.perf_counter()
        # Resync after a single long pause. Ordinary overruns keep the original deadlines.
        self.deadline = now if now - self.last_tick_end > 0.5 else deadline
        if self.deadline > now:
            time.sleep(self.deadline - now)
        self.last_tick_end = time.perf_counter()

    def timing(self, steps):
        wall = time.perf_counter() - self.start
        return dict(wall_seconds=wall, realtime_factor=(steps / CONTROL_HZ) / wall)


@contextmanager
def policy_worker(args, worker_env):
    parent, child = socket.socketpair()
    with parent, child, Connection(os.dup(parent.fileno())) as pipe:
        cmd = [args.policy_python, str(ROOT / "scripts/az1_frozen_worker.py"), str(child.fileno()),
               str(args.checkpoint), str(args.variant), args.device]
        if args.rl_token:
            cmd.extend(["--rl-token", str(args.rl_token), "--dinov2", str(args.dinov2)])
        proc = subprocess.Popen(cmd, pass_fds=(child.fileno(),), env=worker_env)
        child.close()
        try:
            metadata = pipe.recv()
            yield pipe, metadata
            pipe.send(("finish", None))
            metadata["final_parameter_sha256"] = pipe.recv()
            if proc.wait() or metadata["final_parameter_sha256"] != metadata["parameter_sha256"]:
                raise RuntimeError("frozen weight verification failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def arm_target_step_radians(layout_step, speed_deg_s):
    """Combine the joint layout's radian step limit with the AZ1 simulation speed limit."""
    if speed_deg_s is None:
        return layout_step
    if (isinstance(speed_deg_s, bool) or not isinstance(speed_deg_s, (int, float)) or
            not math.isfinite(speed_deg_s) or speed_deg_s <= 0):
        raise ValueError("az1_sim_control.arm_target_speed_deg_s must be a finite positive number or null")
    step = math.radians(speed_deg_s) / CONTROL_HZ
    return step if layout_step is None else min(layout_step, step)


def arm_target_speed_limit_deg_s(env):
    step = env.action_spec.max_step
    return None if step is None else math.degrees(step) * env.cfg.control_hz


def make_env(args, *, label_face_trials=False, training=False):
    import yaml
    from pxr import Usd
    from simulation_rl_infra.envs.scene.catalog import load_task_config
    from simulation_rl_infra.envs.usd_task_env import UsdTaskEnv
    from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg

    configs = ROOT / "simulation_rl_infra/rlinf/configs"
    cameras = yaml.safe_load((configs / "cameras/speed_three_rgb.yaml").read_text())
    # Send the original board resolution. The variant performs the training-time resize.
    for camera in cameras.values():
        camera.update(height=400, width=640)
    action = yaml.safe_load((configs / "action/dual_joint.yaml").read_text())
    # 手动打开 Isaac Sim GUI 的终端命令：
    # cd /home/ubuntu/Desktop/simplatform_lab3.0/simulation_rl_infra
    # source ~/.venvs/lab3/bin/activate
    # source scripts/env_paths.sh
    # export OMNI_KIT_ACCEPT_EULA=yes
    # isaacsim
    task = load_task_config("box_flip")
    sim_control = task.get("az1_sim_control", {})
    speed = sim_control.get("arm_target_speed_deg_s")
    action["max_step_radians"] = arm_target_step_radians(action.get("max_step_radians"), speed)
    reward = yaml.safe_load((configs / "task_reward/box_flip_sim.yaml").read_text())
    reward.update(task["az1_baseline"])
    if label_face_trials:
        from simulation_rl_infra.tasks.box_flip.label_trial import LABEL_UP_MIN_Z
        reward["label_up_min_z"] = LABEL_UP_MIN_Z
        reward["target_belt_paths"] = tuple(sim_control["label_trial_target_belts"])
    reward["max_episode_steps"] = None if getattr(args, "continuous", False) else args.steps
    scene_usd = getattr(args, "scene_usd", None)
    scene_key = "training_scene_usd" if training else "scene_usd"
    if scene_usd is None and sim_control.get(scene_key):
        scene_usd = ROOT / sim_control[scene_key]
    cfg = BoxFlipEnvCfg(action_adapter=action, cameras=cameras, reward_config=reward,
                        scene_usd=str(scene_usd or ""),
                        device=args.device, num_envs=1, control_hz=CONTROL_HZ)
    if cfg.robot_asset_id != "lemo_bi" or cfg.physics_backend != "physx":
        raise ValueError("AZ1 baseline requires the LEMO joint calibration and PhysX landing checks")
    # A generated trial inherits its source scene's world-height datum through USD composition.
    stage = Usd.Stage.Open(str(cfg.usd_path), load=Usd.Stage.LoadNone)
    fallen_z = stage.GetDefaultPrim().GetAttribute("simrl:fallenZ").Get()
    if fallen_z is not None:
        cfg.reward_config["fallen_z"] = float(fallen_z)
    return UsdTaskEnv(cfg)


@contextmanager
def video_writer(path):
    """One row of head, left wrist and right wrist frames at the control rate."""
    import cv2

    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", "960x200", "-framerate", "30", "-i", "-", "-an", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True) as encoder:
        def write(cameras):
            frame = np.concatenate([cv2.resize(cameras[key], (320, 200), interpolation=cv2.INTER_AREA)
                                    for key in CAMERAS], axis=1)
            encoder.stdin.write(frame.tobytes())

        try:
            yield write
        finally:
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"failed to write {path}")


def run_episode(args, env, pipe, seed, directory):
    from PIL import Image
    from speed_rltoken.simboard import SimBoard, jpeg, state_message, unpackb
    from simulation_rl_infra.robots import get_robot_asset
    from simulation_rl_infra.sim_tensors import as_torch

    directory.mkdir()
    obs, _ = env.reset(seed=seed)
    pipe.send(("reset", seed))
    pipe.recv()
    robot = env.runtime.robot
    asset = get_robot_asset(env.cfg.robot_asset_id)
    wrist_ids = [robot.body_names.index(asset.ee_body(side)) for side in ("left", "right")]
    records, refs, request_ticks, latents = [], [], [], []
    reason = None
    clock = BoardClock(env)

    def state():
        return obs["policy"]["joint_state"][0].cpu().numpy().copy()

    def images():
        policy = clock.rgb(env, obs)
        return {key: policy[key][0].cpu().numpy() for key in CAMERAS}

    def apply(action):
        nonlocal obs, reason
        obs, reward, done, timeout, info = env.step_board(action)
        next_state = state()
        poses = np.stack([env.runtime.bodies.pose(s)[0].cpu().numpy()
                          for s in env.box_suffixes])
        wrists = as_torch(robot.data.body_link_pose_w)[0, wrist_ids, :3].cpu().numpy()
        wrist_dist = np.linalg.norm(wrists[:, None] - poses[None, :, :3], axis=-1)
        success, fall = info["success"][0], info["fallen"][0]
        if done.item() or timeout.item():
            reason = "success" if success else "fall" if fall else "timeout"
        x, y, z, w = poses[:, 3:].T
        records.append(dict(tick=len(records) + 1, reward=reward.item(), box_pose=poses.tolist(),
                            up_z=(w*w - x*x - y*y + z*z).tolist(), next_state=next_state.tolist(),
                            executed_target=env.action_adapter.commanded()[0].cpu().tolist(),
                            wrist_distance_m=wrist_dist.tolist(), robot_contact=info["robot_contact"][0],
                            belt_contact=info["belt_contact"][0], worktop_contact=info["worktop_contact"][0],
                            contact_estimated=info["contact_estimated"][0], worktop_support=info["worktop_support"][0],
                            success=success, fallen=fall, terminated=done.item(), truncated=timeout.item()))

    board = SimBoard(state, images, apply, hz=CONTROL_HZ, latency_ms=args.latency_ms, task="box_flip")
    def send_request(tick, msg, final_queue=None):
        for key in CAMERAS:
            (directory / f"{tick:05d}_{key}.jpg").write_bytes(msg["images"][key]["data"])
        # The two interpreters can run different NumPy major versions.
        queue_rows = final_queue.tolist() if final_queue is not None else None
        pipe.send(("predict", (msg, args.latency_ms, queue_rows)))
        request_ticks.append(tick)

    def receive():
        reference, info, z = unpackb(pipe.recv_bytes())
        refs.append(reference.astype(np.float32))
        if z is not None:
            latents.append(z)
        return reference, info

    def receive_board_reply():
        reference, info = receive()
        board.reply(reference, args.latency_ms)
        board.requests[-1]["rtc"] = info["rtc"]
        if "lag_fallback" in info:
            board.requests[-1].update(lag_ms=info["lag_ms"], lag_fallback=info["lag_fallback"])

    reply_tick = None
    delay = math.ceil((args.latency_ms + board.net_ms) / 1000 * board.hz)
    writer = video_writer(directory / "cameras.mp4") if args.video else nullcontext()
    with writer as write_frame:
        while reason is None:
            if reply_tick is not None and board.k >= reply_tick:
                receive_board_reply()
                reply_tick = None
            msg = board.tick()
            if msg is not None:
                # SimBoard samples the request before applying this tick's command.
                send_request(board.k - 1, msg)
                reply_tick = board.k - 1 + delay
            if write_frame:
                write_frame(images())
            clock.finish_tick()
    timing = clock.timing(board.k)
    # Bootstrap a timeout from the final observed state, before either queue or scene is reset.
    if reply_tick is not None:
        receive_board_reply()
    final_msg = {"state": state_message(state()), "sim_time": board.k / board.hz,
                 "images": {k: {"__jpeg__": True, "data": jpeg(rgb)} for k, rgb in images().items()}}
    final_queue = deepcopy(board.queue)
    if board._reply is not None and board._since >= board._due:
        final_queue.splice(board._reply, board._q0)
    send_request(board.k, final_msg, np.asarray(final_queue.queue).reshape(-1, 14))
    _, final_info = receive()
    board.save(directory / "board", label="frozen_az1")
    states, sent = board.arrays()
    executed = np.array([r["executed_target"] for r in records], dtype=np.float32)
    rewards = np.array([r["reward"] for r in records], dtype=np.float32)
    decision_ticks = np.array(request_ticks)
    durations = np.diff(decision_ticks)
    terminated = np.asarray([r["terminated"] for r in records])[decision_ticks[1:] - 1]
    truncated = np.asarray([r["truncated"] for r in records])[decision_ticks[1:] - 1]
    # Rows i and i+1 are the current and next decision. Only this episode's final row can bootstrap.
    data = dict(tick=decision_ticks, steps=durations, reference=refs,
                proprio=np.vstack((states, state()))[decision_ticks],
                offset=np.zeros((len(refs), 12), np.float32), executed_target=executed,
                reward_per_tick=rewards, terminated=terminated, truncated=truncated,
                reward=[np.dot(args.gamma ** np.arange(n), rewards[t:t+n])
                        for t, n in zip(decision_ticks, durations)],
                discount=(~terminated) * args.gamma ** durations, gamma_per_tick=args.gamma,
                final_queue=np.asarray(final_queue.queue, dtype=np.float32).reshape(-1, 14),
                final_rtc_guided=final_info["rtc"]["guided"], end_reason=reason)
    if latents:
        data["z_rl"] = np.stack(latents)
    np.savez_compressed(directory / "replay.npz", **data)
    (directory / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    joints = [i for i in range(14) if i not in (6, 13)]
    for key in CAMERAS:
        with Image.open(directory / f"00000_{key}.jpg") as img:
            if img.size != (640, 400) or np.asarray(img).std() < 1:
                raise RuntimeError(f"{key} returned invalid RGB")
    return dict(seed=seed, steps=board.k, seconds=board.k / CONTROL_HZ, reason=reason,
                success=records[-1]["success"], reward_sum=sum(r["reward"] for r in records),
                contact_estimated=records[-1]["contact_estimated"],
                min_up_z=float(np.min([r["up_z"] for r in records])),
                min_wrist_to_box_origin_m=float(np.min([r["wrist_distance_m"] for r in records])),
                robot_contact_ticks=sum(any(r["robot_contact"]) for r in records),
                belt_contact_ticks=sum(any(r["belt_contact"]) for r in records),
                worktop_contact_ticks=sum(any(r["worktop_contact"]) for r in records),
                joint_target_clipped_fraction=float((np.abs(executed[:, joints]-sent[:, joints]) > 1e-3).mean()),
                requests=len(durations), **timing)


def main():
    from isaaclab.app import launch_simulation
    from simulation_rl_infra import parse_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--policy-python", default=sys.executable)
    parser.add_argument("--rl-token", type=Path, help="Optional trained Speed RL token for replay z_rl")
    parser.add_argument("--dinov2", type=Path, default=ROOT / "assets/data/model/speed_rlt/dinov2-base")
    parser.add_argument("--gamma", type=float, default=0.96, help="discount per 30 Hz control tick")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--scene_usd", type=Path, help="Override the task scene USD")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--latency-ms", type=float, default=65., help="Inference latency in simulated ms; the board adds 40 ms of network time")
    parser.add_argument("--video", action="store_true", help="Save synchronized head and wrist views at 30 Hz")
    parser.add_argument("--out", type=Path)
    args = parse_launcher_args(parser)
    args.variant = args.variant or args.checkpoint.with_name("az1_variant.json")
    args.device = args.device or "cuda:0"
    if not 0 < args.gamma <= 1:
        parser.error("gamma must be in (0, 1]")
    if args.steps <= 0 or args.latency_ms < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("steps must be positive, latency nonnegative and seeds distinct")
    args.enable_cameras = True
    parent = ROOT / "outputs/az1_baseline"
    parent.mkdir(parents=True, exist_ok=True)
    out = args.out
    if out is None:
        out = Path(tempfile.mkdtemp(dir=parent))
    else:
        out.mkdir(parents=True, exist_ok=False)
    results = []
    worker_env = os.environ.copy()
    with launch_simulation(None, args):
        with policy_worker(args, worker_env) as (pipe, metadata):
            env = make_env(args)
            try:
                for seed in args.seeds:
                    result = run_episode(args, env, pipe, seed, out / f"seed_{seed}")
                    results.append(result)
                    print("[frozen baseline]", json.dumps(result), flush=True)
            finally:
                env.close()
        summary = dict(frozen=metadata, checkpoint=str(args.checkpoint.resolve()), variant=str(args.variant.resolve()),
                       scene=env.cfg.usd_path, robot=env.cfg.robot_asset_id, control_hz=CONTROL_HZ,
                       arm_target_speed_limit_deg_s=arm_target_speed_limit_deg_s(env),
                       latency_ms=args.latency_ms, episodes=results)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
