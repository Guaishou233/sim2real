"""Evaluate a frozen native DIT_Yuqi Duo with the repository's AZ1 board model."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from az1_frozen_worker import parameter_hash
from eval_az1_box_flip import (
    BoardClock, CAMERAS, CONTROL_HZ as HZ, ROOT, arm_target_speed_limit_deg_s, make_env, video_writer,
)

SOURCE = ROOT / "third_party/DIT_Yuqi_az1_1117"
DEFAULT_MODEL = (ROOT / "assets/data/model/AZ1_1117Li_ft1114g_lag31_d1116" / "step_008000.pt")
INFERENCE_MS = 65.0
EPISODE_SECONDS = 30
HEADLESS_BATCH_SIZE = 8


def load_policy(checkpoint, variant, device):
    from dit_yuqi.serve_lemo import LemoPolicy

    model = LemoPolicy(str(checkpoint), str(variant), device=device, gripper="continuous",
                       client_hz=HZ, speed=1.0, rtc_horizon=20, smooth=7)
    model.policy.eval().requires_grad_(False)
    return model


def predict(model, obs, measured, tick, *, t_obs=None):
    import cv2

    images = {}
    for name in CAMERAS:
        rgb = obs[name][0].cpu().numpy()
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError(f"JPEG encoding failed for {name}")
        images[name] = {"__jpeg__": True, "data": jpg.tobytes()}
    state = dict(left_arm=np.deg2rad(measured[:6]), left_gripper=measured[6:7],
                 right_arm=np.deg2rad(measured[7:13]), right_gripper=measured[13:14])
    actions, info = model.act({"state": state, "images": images}, t_obs=tick / HZ if t_obs is None else t_obs)
    chunk = np.concatenate([np.rad2deg(actions["left_arm"].astype(np.float64)), actions["left_gripper"],
                            np.rad2deg(actions["right_arm"].astype(np.float64)), actions["right_gripper"]], axis=1)
    if chunk.shape != (50, 14) or not np.isfinite(chunk).all():
        raise ValueError("Invalid Duo action chunk")
    model.note_latency(INFERENCE_MS)
    return chunk, info


class DuoController:
    """One uninterrupted stream of camera observations and board targets at 30 Hz."""

    def __init__(self, model, seed, obs, *, camera_policy=None, executor=None, wall_clock_log=None):
        from dit_yuqi.serve_lemo import BoardMirror, NET_MS

        self.model = model
        model.reset()
        model.lat_ms = None
        model.seed = seed
        settings = model.mirror
        self.board = BoardMirror(HZ, settings.prefetch, settings.div_max, step_deg=settings.step_deg,
                                 div_slack_s=settings.div_slack_s, div_cap=settings.div_cap, record=True)
        self.delay = int(np.ceil((INFERENCE_MS + NET_MS) * HZ / 1000))
        self.pending = None
        self.camera_policy = camera_policy
        self.executor = executor
        self.wall_clock_log = wall_clock_log
        self.due = self.queue_at_request = 0
        self.hold = obs["policy"]["joint_state"][0].cpu().numpy().astype(np.float64)
        self.requests = self.guided = self.lag_hits = 0
        self.splices = Counter()

    def action(self, obs, tick):
        board = self.board
        measured = obs["policy"]["joint_state"][0].cpu().numpy().astype(np.float64)
        if self.pending is not None and tick == self.due:
            self.splices[board.splice(self.receive(), self.queue_at_request)] += 1
        if self.pending is None and len(board.queue) <= board.prefetch:
            self.queue_at_request = len(board.queue)
            policy = self.camera_policy(obs) if self.camera_policy else obs["policy"]
            args = (self.model, policy, measured, tick)
            kwargs = {}
            if self.wall_clock_log is not None:
                self.request_tick = tick
                self.observed_at = time.monotonic()
                kwargs["t_obs"] = self.observed_at
            self.pending = self.executor.submit(predict, *args, **kwargs) if self.executor else predict(*args, **kwargs)
            self.due = tick + self.delay
            self.requests += 1
        if board.queue:
            if board.last_pub is None:
                board.last_pub = measured.copy()
            board._pop(1, t0=tick / HZ)
            self.hold = board.last_pub
            # _pop uses record=True to apply the board clamp. The published target is consumed now.
            board._ticks.clear()
        return self.hold

    def receive(self):
        """Finish a request even when the episode ends before its simulated arrival."""
        chunk, info = self.pending.result() if self.executor else self.pending
        self.pending = None
        self.guided += int(info["rtc"]["guided"])
        self.lag_hits += int(info.get("lag_fallback") is False)
        if self.wall_clock_log is not None:
            keys = ("lag_fallback", "lag_ms", "lag_ms_all", "state_lag_ms", "infer_ms")
            row = {key: info[key] for key in keys if key in info}
            row.update(tick=self.request_tick, sim_s=self.request_tick / HZ, obs_monotonic_s=self.observed_at)
            print(json.dumps(row, allow_nan=False), file=self.wall_clock_log, flush=True)
        return chunk


def save_camera_images(policy, folder, prefix):
    import cv2

    paths = {}
    for name in CAMERAS:
        path = folder / f"{prefix}_{name}.png"
        rgb = policy[name][0].cpu().numpy()
        if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Failed to save camera image {path}")
        paths[name] = path.name
    return paths


def record_runtime_worktop(env, path, spawn_point):
    """Read top-face vertices from the cloned collision mesh in simulation world coordinates."""
    from pxr import UsdGeom

    root, = env.runtime.env_roots
    robot_root, = env.runtime.robot_roots
    relative_path, = env.reward_tracker.cfg.landing_surface_paths
    stage = env.runtime.sim.stage
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"{root}/{relative_path}"))
    transform = np.asarray(mesh.ComputeLocalToWorldTransform(0))
    points = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError(f"Expected a triangulated worktop at {mesh.GetPath()}")
    triangles = points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    top_z = float(points[:, 2].max())
    top = triangles[np.all(np.abs(triangles[:, :, 2] - top_z) < 1e-5, axis=1)]
    if not len(top):
        raise ValueError(f"Missing worktop triangles at {mesh.GetPath()}")
    paths = (root, spawn_point, robot_root, robot_root.rsplit("/", 1)[0],
             str(mesh.GetPath().GetParentPath()), str(mesh.GetPath()))
    xforms = UsdGeom.XformCache()
    geometry = dict(env_root=root, collision_prim=str(mesh.GetPath()), top_z_m=top_z,
                    top_triangles_world_xyz_m=top.tolist(),
                    collision_local_to_world_matrix_row_vectors=transform.tolist(),
                    local_to_world_matrices_row_vectors={
                        key: np.asarray(xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(key))).tolist()
                        for key in paths})
    path.write_text(json.dumps(geometry, indent=2, allow_nan=False) + "\n")


def run_episode(env, model, seed, limit, video_path=None, trace_path=None, *, line_trial=None, wall_clock_log=None):
    from simulation_rl_infra.robots import get_robot_asset
    from simulation_rl_infra.sim_tensors import as_torch

    options = {"box_line_trial": line_trial} if line_trial is not None else None
    obs, reset_info = env.reset(seed=seed, options=options)
    if line_trial is not None:
        geometry_path = trace_path.parent.parent / "runtime_worktop.json"
        if not geometry_path.exists():
            record_runtime_worktop(env, geometry_path, reset_info["placement"]["spawn_point"])
    robot = env.runtime.robot
    asset = get_robot_asset(env.cfg.robot_asset_id)
    wrists = [robot.body_names.index(asset.ee_body(side)) for side in ("left", "right")]
    if len(env.box_suffixes) != 1:
        raise ValueError("This experiment scores a single box")
    if trace_path is not None:
        link_names = [path.rsplit("/", 1)[-1] for articulation in env.runtime.robots.values()
                      for path in articulation.root_view.link_paths[0]]
        save_camera_images(obs["policy"], trace_path.parent, "initial")
    trace = []
    contacts = 0
    nearest_on_table = np.inf
    tilt_at_contact = peak_tilt = task_return = 0.
    success = fallen = False
    writer = video_writer(video_path) if video_path else nullcontext()
    with writer as write_frame, ThreadPoolExecutor(max_workers=1) as executor:
        clock = BoardClock(env)
        controller = DuoController(model, seed, obs, camera_policy=partial(clock.rgb, env), executor=executor,
                                   wall_clock_log=wall_clock_log)
        for k in range(limit):
            hold = controller.action(obs, k)
            obs, reward, done, timeout, info = env.step_board(hold)
            if write_frame:
                policy = clock.rgb(env, obs)
                write_frame({key: policy[key][0].cpu().numpy() for key in CAMERAS})
            task_return += reward.item()
            hit = info["robot_contact"][0][0]
            if "box_center_pose_xyz_xyzw" in info:
                pose = np.asarray(info["box_center_pose_xyz_xyzw"][0][0])
            else:
                pose = env.runtime.bodies.pose(env.box_suffixes[0])[0].cpu().numpy()
            x, y, z, w = pose[3:]
            tilt = float(np.arccos(np.clip(w*w - x*x - y*y + z*z, -1, 1)))
            peak_tilt = max(peak_tilt, tilt)
            if hit:
                contacts += 1
                tilt_at_contact = max(tilt_at_contact, tilt)
            if info["worktop_contact"][0][0]:
                xyz = as_torch(robot.data.body_link_pose_w)[0, wrists, :3].cpu().numpy()
                nearest_on_table = min(nearest_on_table, float(np.linalg.norm(xyz - pose[:3], axis=1).min()))
            success, fallen = info["success"][0], info["fallen"][0]
            if trace_path is not None:
                forces = env.contacts.link_normal_forces(0)
                contacts_by_link = None if forces is None else {
                    name: value for name, value in zip(link_names, forces.cpu().tolist(), strict=True)
                    if value > 1e-4
                }
                backing_forces = env.contacts.backing_link_normal_forces(0)
                backing_trace = {} if backing_forces is None else {
                    "backing_link_normal_force_N": {
                        name: value for name, value in zip(link_names, backing_forces.cpu().tolist(), strict=True)
                        if value > 1e-4
                    }
                }
                trace.append(dict(tick=k + 1, box_link_normal_force_N=contacts_by_link,
                                  contact_estimated=info["contact_estimated"][0][0],
                                  worktop_support=info["worktop_support"][0][0],
                                  box_position_m=pose[:3].tolist(), tilt_deg=float(np.degrees(tilt)), robot_contact=hit,
                                  worktop_contact=info["worktop_contact"][0][0],
                                  belt_contact=info["belt_contact"][0][0], reward=reward.item(),
                                  board_target=hold.tolist(),
                                  executed_target=env.action_adapter.commanded()[0].cpu().tolist(),
                                  state_after=obs["policy"]["joint_state"][0].cpu().tolist(),
                                  success=success, fallen=fallen, timeout=timeout.item(), **backing_trace))
                if "label_up_z" in info:
                    trace[-1].update(box_quat_xyzw=pose[3:].tolist(), label_up_z=info["label_up_z"][0][0])
                    for key in ("target_belt_center_over", "target_belt_support", "target_belt_up_force_N",
                                "target_belt_bottom_gap_m", "worktop_up_force_N"):
                        if key in info:
                            trace[-1][key] = info[key][0][0]
            clock.finish_tick()
            if done.item() or timeout.item():
                break
        timing = clock.timing(k + 1)
        if controller.pending is not None:
            controller.receive()
    if trace_path is not None:
        with trace_path.open("x") as stream:
            for row in trace:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    extra = {}
    if line_trial is not None:
        terminal = dict(center_pose_xyz_xyzw=pose.tolist())
        for key in ("worktop_contact", "worktop_support", "worktop_up_force_N", "robot_contact",
                    "belt_contact", "label_up_z", "target_belt_support", "target_belt_up_force_N"):
            terminal[key] = info[key][0][0]
        extra["terminal"] = terminal
        extra["final_images"] = ({} if success else
                                 save_camera_images(clock.rgb(env, obs), trace_path.parent, "final"))
    return dict(seed=seed, steps=k+1, sim_seconds=(k + 1) / HZ, success=success, fallen=fallen,
                reason="success" if success else "fall" if fallen else "time_limit",
                task_return=task_return, contact_estimated=info["contact_estimated"][0][0],
                contact_ticks=contacts, max_tilt_deg=float(np.degrees(peak_tilt)),
                max_tilt_in_contact_deg=float(np.degrees(tilt_at_contact)),
                closest_wrist_on_table_m=nearest_on_table if np.isfinite(nearest_on_table) else None,
                requests=controller.requests, rtc_guided=controller.guided, lag_frames=controller.lag_hits,
                board_splices=dict(controller.splices), **reset_info, **timing, **extra)


def run_continuous(env, model, seed, folder, video_path=None, limit=None, *, wall_clock_log=None):
    if len(env.box_suffixes) != 1:
        raise ValueError("Continuous 1117Li playback expects one parcel at the infeed")
    obs, _ = env.reset(seed=seed)
    # Only the deployment server's end-of-connection diagnostics use this history.
    model.tracks = deque(maxlen=1)
    steps = flipped = fallen = 0
    reason = "window_closed"
    writer = video_writer(video_path) if video_path else nullcontext()
    print(f"[continuous] Ready at {HZ} Hz. Ctrl+C to stop. Log: {folder / 'progress.jsonl'}", flush=True)
    with (writer as write_frame, (folder / "progress.jsonl").open("x", buffering=1) as log,
          ThreadPoolExecutor(max_workers=1) as executor):
        clock = BoardClock(env)
        controller = DuoController(model, seed, obs, camera_policy=partial(clock.rgb, env), executor=executor,
                                   wall_clock_log=wall_clock_log)
        try:
            while env.runtime.sim.is_running():
                target = controller.action(obs, steps)
                obs, _, done, _, info = env.step_board(target)
                steps += 1
                if write_frame:
                    policy = clock.rgb(env, obs)
                    write_frame({key: policy[key][0].cpu().numpy() for key in CAMERAS})
                outcome = None
                if done.item():
                    outcome = "flipped" if info["success"][0] else "fallen"
                    flipped += int(info["success"][0])
                    fallen += int(info["fallen"][0])
                    obs = env.refill_boxes()
                clock.finish_tick()
                if outcome or steps == 1 or steps % (10 * HZ) == 0:
                    row = dict(steps=steps, seconds=steps / HZ, requests=controller.requests,
                               outcome=outcome, boxes_flipped=flipped, boxes_fallen=fallen, **clock.timing(steps))
                    print(json.dumps(row), file=log)
                    print("[continuous]", json.dumps(row), flush=True)
                if steps == limit:
                    reason = "step_limit"
                    break
        except KeyboardInterrupt:
            reason = "operator_stop"
        timing = clock.timing(steps)
        if controller.pending is not None:
            controller.receive()
    return dict(seed=seed, steps=steps, reason=reason, requests=controller.requests,
                boxes_flipped=flipped, boxes_fallen=fallen, **timing)


def outcome_counts(episodes):
    outcomes = Counter(row["reason"] for row in episodes)
    total = len(episodes)
    return dict(total_episodes=total, successes=outcomes["success"], falls=outcomes["fall"],
                timeouts=outcomes["time_limit"], success_rate=outcomes["success"] / total)


def run_headless_batches(args):
    """Use fresh Kit processes for long tests; only publish fully verified batches."""
    context = multiprocessing.get_context("spawn")
    episodes = []
    config = None
    seeds = list(args.seeds)
    for start in range(0, len(seeds), HEADLESS_BATCH_SIZE):
        group = seeds[start:start + HEADLESS_BATCH_SIZE]
        for attempt in range(2):
            with tempfile.TemporaryDirectory(prefix=".batch_", dir=args.out) as stage:
                folder = Path(stage)
                child_args = argparse.Namespace(**{**vars(args), "seeds": group, "out": folder})
                child = context.Process(target=evaluate, args=(child_args,))
                child.start()
                try:
                    child.join()
                except KeyboardInterrupt:
                    child.terminate()
                    child.join()
                    raise
                if child.exitcode:
                    if attempt == 0:
                        print(f"[frozen Duo] Retrying interrupted seeds {group} (exit {child.exitcode})", flush=True)
                        continue
                    raise RuntimeError(f"Batch failed twice for seeds {group}, exit {child.exitcode}")
                batch = json.loads((folder / "summary.json").read_text())
                rows = batch.pop("episodes")
                if [r["seed"] for r in rows] != group:
                    raise RuntimeError(f"Missing or duplicated results for seeds {group}")
                counts = outcome_counts(rows)
                if any(batch[k] != v for k, v in counts.items()):
                    raise RuntimeError(f"Episode counts do not match the individual results for {group}")
                settings = {k: v for k, v in batch.items() if k not in counts}
                if config is not None and config != settings:
                    raise RuntimeError("Frozen policy, scoring settings or simulation configuration changed between batches")
                config = settings
                for seed in group:
                    (folder / f"seed_{seed}").rename(args.out / f"seed_{seed}")
                episodes.extend(rows)
                break
    summary = dict(config, episodes=episodes, **outcome_counts(episodes))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"[frozen Duo] {summary['successes']}/{len(episodes)} successful; {args.out / 'summary.json'}", flush=True)


def main():
    from simulation_rl_infra import parse_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--scene_usd", type=Path, help="Override the task scene USD")
    parser.add_argument("--policy-device", help="Inference device (defaults to --device). Use cpu to free GPU memory for RTX.")
    parser.add_argument("--random-parcel", action="store_true",
                        help="Draw one item and starting pose per launch and save them in trial.usda")
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--dit-repo", type=Path, default=SOURCE)
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument("--seeds", type=int, nargs="+", help="One independent trial per policy seed")
    trials.add_argument("--episodes", type=int, help="Run N independent trials using seeds 0 through N-1 (default: 3)")
    trials.add_argument("--box-line-trials", type=Path,
                        help="JSON list of box_21 trials with offset_m, top_face, heading_sign and seed")
    parser.add_argument("--steps", type=int,
                        help=f"Control ticks (default: {EPISODE_SECONDS * HZ} per episode or unlimited in continuous mode)")
    parser.add_argument("--continuous", action="store_true",
                      help="Keep the policy and robot running until stopped, refilling completed or fallen parcels")
    parser.add_argument("--out", type=Path, help="New output directory (default: unique directory in outputs/az1_baseline)")
    parser.add_argument("--wall-clock", action="store_true",
                        help="Timestamp policy observations with a real monotonic clock and log each request")
    video_options = parser.add_mutually_exclusive_group()
    video_options.add_argument("--no-video", action="store_true",
                               help="Skip recording and capture cameras on inference requests only")
    video_options.add_argument("--video", action="store_true",
                        help="Also keep failed trial videos (default: successes only), or record continuous playback")
    args = parse_launcher_args(parser)
    args.line_trials = None
    if args.box_line_trials is not None:
        if args.random_parcel or args.continuous:
            parser.error("--box-line-trials requires a controlled single-box evaluation")
        args.line_trials = json.loads(args.box_line_trials.read_text())
        if not isinstance(args.line_trials, list) or not (1 <= len(args.line_trials) <= HEADLESS_BATCH_SIZE):
            parser.error(f"Supply between 1 and {HEADLESS_BATCH_SIZE} trials per box-line process")
        for trial in args.line_trials:
            if not isinstance(trial, dict) or type(trial.get("seed")) is not int:
                parser.error("Each box-line trial needs an integer seed")
    if not args.continuous and args.steps is None:
        args.steps = EPISODE_SECONDS * HZ
    if args.episodes is not None:
        if args.episodes < 1 or args.continuous:
            parser.error("--episodes requires a positive count in evaluation mode")
        args.seeds = range(args.episodes)
    if args.seeds is None:
        args.seeds = [0] if args.continuous else [0, 1, 2]
    if args.continuous and len(args.seeds) != 1:
        parser.error("--continuous runs one uninterrupted stream with a single seed")
    if (args.steps is not None and args.steps <= 0) or len(set(args.seeds)) != len(args.seeds):
        parser.error("steps must be positive and seeds must be distinct")
    args.enable_cameras = True
    args.device = args.device or "cuda:0"
    args.policy_device = args.policy_device or args.device
    if args.out is None:
        parent = ROOT / "outputs/az1_baseline"
        parent.mkdir(parents=True, exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="dit_continuous_" if args.continuous else "dit_eval_", dir=parent))
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    if args.random_parcel or args.line_trials is not None:
        from simulation_rl_infra.envs.scene.catalog import load_task_config

        base_scene = args.scene_usd or ROOT / load_task_config("box_flip")["az1_sim_control"]["scene_usd"]
        args.scene_usd = args.out.resolve() / "trial.usda"
        # The standalone USD bindings and Kit's USD runtime must load in separate processes.
        spawn_args = ["--item", "box_21"] if args.line_trials is not None else ["--random-pose"]
        subprocess.run([sys.executable, str(ROOT / "scripts/spawn_conveyor_item.py"), *spawn_args,
                        "--scene", str(base_scene), "--out", str(args.scene_usd)], check=True)
    if args.visualizer == [] and len(args.seeds) > HEADLESS_BATCH_SIZE:
        run_headless_batches(args)
    else:
        evaluate(args)


def evaluate(args):
    from isaaclab.app import launch_simulation

    source = args.dit_repo.resolve()
    variant = args.variant or args.checkpoint.with_name("az1_variant.json")
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(source / "src"))
    with args.checkpoint.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    with launch_simulation(None, args):
        import torch
        from dit_yuqi import serve_lemo

        if source not in Path(serve_lemo.__file__).resolve().parents:
            raise RuntimeError(f"Loaded unexpected model source {serve_lemo.__file__}")
        with torch.no_grad():
            model = load_policy(args.checkpoint, variant, args.policy_device)
            before = parameter_hash(model.policy)
            env = make_env(args, label_face_trials=not args.continuous)
            episodes = []
            try:
                trials = ([(trial["seed"], f"trial_{i:03}", trial) for i, trial in enumerate(args.line_trials)]
                          if args.line_trials is not None else [(seed, f"seed_{seed}", None) for seed in args.seeds])
                for seed, name, line_trial in trials:
                    folder = args.out / name
                    folder.mkdir()
                    video = folder / "cameras.mp4"
                    request_file = (folder / "inference.jsonl").open("x") if args.wall_clock else nullcontext()
                    with request_file as request_log:
                        if args.continuous:
                            row = run_continuous(env, model, seed, folder, video if args.video else None,
                                                 limit=args.steps, wall_clock_log=request_log)
                        else:
                            # Publish the video of the scored trial only after ffmpeg closes it.
                            with tempfile.TemporaryDirectory(dir=folder, prefix=".recording_") as temp_dir:
                                recording = None if args.no_video else Path(temp_dir) / video.name
                                row = run_episode(env, model, seed, args.steps, recording, folder / "steps.jsonl",
                                                  line_trial=line_trial, wall_clock_log=request_log)
                                if recording is not None and (row["success"] or args.video or line_trial is not None):
                                    recording.replace(video)
                            row["video_path"] = None
                            if video.exists():
                                row["video_path"] = str(video.relative_to(args.out))
                    episodes.append(row)
                    (folder / "result.json").write_text(json.dumps(row, allow_nan=False, indent=2) + "\n")
                    print("[frozen Duo]", json.dumps(row), flush=True)
            finally:
                env.close()
            after = parameter_hash(model.policy)
            foreign = sorted(name for name in sys.modules if name.split(".")[0] == "speed_rltoken"
                             or name == "dit_yuqi.rlt" or name.startswith("dit_yuqi.rlt."))
            trainable = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
            if before != after or foreign or trainable:
                raise RuntimeError(f"Frozen-only verification failed: {before}, {after}, {foreign}, {trainable}")
            summary = dict(mode="continuous" if args.continuous else "evaluation",
                           dit_commit=commit, source=str(source), policy_class=type(model).__qualname__,
                           policy_source=str(Path(serve_lemo.__file__).resolve()), scene=env.cfg.usd_path,
                           policy_device=args.policy_device, simulation_device=args.device,
                           robot=env.cfg.robot_asset_id, checkpoint=str(args.checkpoint.resolve()),
                           checkpoint_sha256=digest, variant=str(variant.resolve()), speed_or_rlt_modules=foreign,
                           observation_clock="monotonic" if args.wall_clock else "simulation",
                           az1_headmask_env=os.environ.get("AZ1_HEADMASK"),
                           parameter_sha256=before, final_parameter_sha256=after, trainable_parameters=trainable,
                           control_hz=HZ, speed=model.speed, smooth=model.smooth, gripper=model.gripper,
                           arm_target_speed_limit_deg_s=arm_target_speed_limit_deg_s(env),
                           rtc_horizon=model.rtc_horizon, inference_ms=INFERENCE_MS, network_ms=serve_lemo.NET_MS,
                           board_step_deg=model.mirror.step_deg, board_div_slack_s=model.mirror.div_slack_s,
                           board_div_cap_deg=model.mirror.div_cap, episodes=episodes)
            if not args.continuous:
                counts = outcome_counts(episodes)
                summary.update(success_criterion="shipping_label_up_on_right_conveyor", label_normal_local=env.label_trial.label_normal_local,
                               target_belt_paths=env.reward_tracker.cfg.target_belt_paths,
                               target_belt_min_up_force_N=getattr(env.label_trial, "support_threshold_n", None),
                               label_up_min_z=env.reward_tracker.cfg.label_up_min_z,
                               episode_limit_seconds=args.steps / HZ, **counts)
                print(f"[frozen Duo] {counts['successes']}/{counts['total_episodes']} successful "
                      f"({counts['success_rate']:.1%}), {counts['falls']} fallen, {counts['timeouts']} timed out", flush=True)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
