"""Evaluate a frozen native DIT_Yuqi Duo with the repository's AZ1 board model."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from az1_frozen_worker import parameter_hash
from eval_az1_box_flip import CAMERAS, ROOT, make_env, video_writer

SOURCE = ROOT / "third_party/DIT_Yuqi_az1_1117"
DEFAULT_MODEL = (ROOT / "assets/data/model/AZ1_1117Li_ft1114g_lag31_d1116" / "step_008000.pt")
HZ = 30
INFERENCE_MS = 65.0


def load_policy(checkpoint, variant, device):
    from dit_yuqi.serve_lemo import LemoPolicy

    model = LemoPolicy(str(checkpoint), str(variant), device=device, gripper="continuous",
                       client_hz=HZ, speed=1.0, rtc_horizon=20, smooth=7)
    model.policy.eval().requires_grad_(False)
    return model


def predict(model, obs, measured, tick):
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
    actions, info = model.act({"state": state, "images": images}, t_obs=tick / HZ)
    chunk = np.concatenate([np.rad2deg(actions["left_arm"].astype(np.float64)), actions["left_gripper"],
                            np.rad2deg(actions["right_arm"].astype(np.float64)), actions["right_gripper"]], axis=1)
    if chunk.shape != (50, 14) or not np.isfinite(chunk).all():
        raise ValueError("Invalid Duo action chunk")
    model.note_latency(INFERENCE_MS)
    return chunk, info


def run_episode(env, model, seed, limit, video_path=None, trace_path=None):
    from dit_yuqi.serve_lemo import BoardMirror, NET_MS
    from simulation_rl_infra.robots import get_robot_asset
    from simulation_rl_infra.sim_tensors import as_torch

    obs, _ = env.reset(seed=seed)
    model.reset()
    model.lat_ms = None
    model.seed = seed
    b = model.mirror
    board = BoardMirror(HZ, b.prefetch, b.div_max, step_deg=b.step_deg,
                        div_slack_s=b.div_slack_s, div_cap=b.div_cap, record=True)
    delay = int(np.ceil((INFERENCE_MS + NET_MS) * HZ / 1000))
    robot = env.runtime.robot
    asset = get_robot_asset(env.cfg.robot_asset_id)
    wrists = [robot.body_names.index(asset.ee_body(side)) for side in ("left", "right")]
    if len(env.box_suffixes) != 1:
        raise ValueError("This experiment scores a single box")
    box = env.runtime.bodies.assets[env.box_suffixes[0]]
    trace = []
    pending = None
    requests = guided = lag_hits = contacts = 0
    splices = Counter()
    nearest_on_table = np.inf
    tilt_at_contact = peak_tilt = task_return = 0.
    success = fallen = False
    hold = obs["policy"]["joint_state"][0].cpu().numpy().astype(np.float64)
    writer = video_writer(video_path) if video_path else nullcontext()
    with writer as write_frame:
        for k in range(limit):
            measured = obs["policy"]["joint_state"][0].cpu().numpy().astype(np.float64)
            if pending is not None and k == due:
                splices[board.splice(pending, q0)] += 1
                pending = None
            if pending is None and len(board.queue) <= board.prefetch:
                q0 = len(board.queue)
                pending, info = predict(model, obs["policy"], measured, k)
                due = k + delay
                requests += 1
                guided += int(info["rtc"]["guided"])
                lag_hits += int(info.get("lag_fallback") is False)
            if board.queue:
                if board.last_pub is None:
                    board.last_pub = measured.copy()
                board._pop(1, t0=k / HZ)
                hold = board.last_pub
            obs, reward, done, timeout, info = env.step(hold)
            if write_frame:
                write_frame({key: obs["policy"][key][0].cpu().numpy() for key in CAMERAS})
            task_return += reward.item()
            hit = info["robot_contact"][0][0]
            pose = as_torch(box.data.root_link_pose_w)[0].cpu().numpy()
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
                trace.append(dict(tick=k + 1, tilt_deg=float(np.degrees(tilt)), robot_contact=hit,
                                  worktop_contact=info["worktop_contact"][0][0],
                                  belt_contact=info["belt_contact"][0][0], reward=reward.item(),
                                  board_target=hold.tolist(),
                                  executed_target=env.action_adapter.commanded()[0].cpu().tolist(),
                                  state_after=obs["policy"]["joint_state"][0].cpu().tolist(),
                                  success=success, fallen=fallen, timeout=timeout.item()))
            if done.item() or timeout.item():
                break
    if trace_path is not None:
        with trace_path.open("x") as stream:
            for row in trace:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    return dict(seed=seed, steps=k+1, success=success, fallen=fallen,
                reason="success" if success else "fall" if fallen else "time_limit",
                task_return=task_return,
                contact_ticks=contacts, max_tilt_deg=float(np.degrees(peak_tilt)),
                max_tilt_in_contact_deg=float(np.degrees(tilt_at_contact)),
                closest_wrist_on_table_m=nearest_on_table if np.isfinite(nearest_on_table) else None,
                requests=requests, rtc_guided=guided, lag_frames=lag_hits, board_splices=dict(splices))


def main():
    from isaaclab.app import launch_simulation
    from simulation_rl_infra import parse_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--dit-repo", type=Path, default=SOURCE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parse_launcher_args(parser)
    if args.steps <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("steps must be positive and seeds must be distinct")
    args.enable_cameras = True
    args.device = args.device or "cuda:0"
    source = args.dit_repo.resolve()
    variant = args.variant or args.checkpoint.with_name("az1_variant.json")
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(source / "src"))
    with args.checkpoint.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    with launch_simulation(None, args):
        import torch
        from dit_yuqi import serve_lemo

        if source not in Path(serve_lemo.__file__).resolve().parents:
            raise RuntimeError(f"Loaded unexpected model source {serve_lemo.__file__}")
        with torch.no_grad():
            model = load_policy(args.checkpoint, variant, args.device)
            before = parameter_hash(model.policy)
            env = make_env(args)
            episodes = []
            try:
                for seed in args.seeds:
                    folder = args.out / f"seed_{seed}"
                    folder.mkdir()
                    row = run_episode(env, model, seed, args.steps, folder / "cameras.mp4" if args.video else None,
                                      folder / "steps.jsonl")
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
            summary = dict(dit_commit=commit, source=str(source), policy_class=type(model).__qualname__,
                           policy_source=str(Path(serve_lemo.__file__).resolve()), scene=env.cfg.usd_path,
                           robot=env.cfg.robot_asset_id, checkpoint=str(args.checkpoint.resolve()),
                           checkpoint_sha256=digest, variant=str(variant.resolve()), speed_or_rlt_modules=foreign,
                           parameter_sha256=before, final_parameter_sha256=after, trainable_parameters=trainable,
                           control_hz=HZ, speed=model.speed, smooth=model.smooth, gripper=model.gripper,
                           rtc_horizon=model.rtc_horizon, inference_ms=INFERENCE_MS, network_ms=serve_lemo.NET_MS,
                           board_step_deg=model.mirror.step_deg, board_div_slack_s=model.mirror.div_slack_s,
                           board_div_cap_deg=model.mirror.div_cap, episodes=episodes)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
