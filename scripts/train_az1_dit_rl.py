"""Reward-based fine-tuning of the original Duo output biases in the box-flip simulator."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from eval_az1_box_flip import make_env
from eval_az1_dit import DEFAULT_MODEL, HZ, INFERENCE_MS, SOURCE, load_policy, run_episode

BIAS_KEYS = ("L.act_out.bias", "R.act_out.bias")


def record(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(f"[Duo RL] {json.dumps(row, allow_nan=False)}", flush=True)


def native_biases(model):
    weights = dict(model.policy.named_parameters())
    biases = [weights[name] for name in BIAS_KEYS]
    if any(tuple(t.shape) != (7,) for t in biases):
        raise ValueError("Expected six joints and a gripper per Duo output stream")
    return biases


def set_biases(model, values):
    for t, value in zip(native_biases(model), np.split(values, 2), strict=True):
        t.copy_(t.new_tensor(value))


def export_checkpoint(model, base, dest):
    import torch

    ck = torch.load(base, weights_only=False, map_location="cpu")
    changed = {}
    tensors = model.policy.state_dict()
    if set(tensors) != set(ck["model"]):
        raise RuntimeError("Native state dict keys differ")
    for name, old in ck["model"].items():
        new = tensors[name].detach().cpu()
        if not torch.equal(old, new):
            if name not in BIAS_KEYS or not torch.isfinite(new).all():
                raise RuntimeError(f"Unexpected model change in {name}")
            changed[name] = float((old-new).abs().max())
            ck["model"][name] = new.clone()
    if not changed:
        raise RuntimeError("All policy parameters remained identical after the RL update")
    tmp = dest.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(dest)
    return dict(changed=changed, frozen_state_tensors_verified=len(tensors)-len(BIAS_KEYS))


def main():
    from isaaclab.app import launch_simulation
    from simulation_rl_infra import parse_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit-repo", type=Path, default=SOURCE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=240)
    parser.add_argument("--eval-steps", type=int, default=720)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train-seed", type=int, default=100)
    parser.add_argument("--sigma", type=float, default=0.035)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--video", action="store_true", help="Save a matched evaluation video pair for each seed")
    args = parse_launcher_args(parser)
    if min(args.train_steps, args.eval_steps, args.updates, args.pairs) < 1 or not (args.sigma > 0 and args.lr > 0):
        parser.error("Experiment counts, learning rate and noise scale must be positive")
    train_seeds = range(args.train_seed, args.train_seed + args.updates * args.pairs)
    if len(set(args.eval_seeds)) != len(args.eval_seeds) or set(args.eval_seeds).intersection(train_seeds):
        parser.error("Evaluation seeds must be distinct and held out from training")
    args.steps = max(args.train_steps, args.eval_steps)
    args.enable_cameras = True
    args.device = args.device or "cuda:0"
    variant = args.variant or args.checkpoint.with_name("az1_variant.json")
    source = args.dit_repo.resolve()
    if not (source/"src/dit_yuqi/serve_lemo.py").is_file():
        parser.error(f"Missing AZ1 inference source in {source}")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(source/"src"))
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items() if k in {
        "checkpoint","out","updates","pairs","train_steps","eval_steps","eval_seeds","train_seed","sigma","lr","video"}}
    config.update(dit_commit=revision, variant=str(variant.resolve()), algorithm="antithetic parameter-space policy gradient",
                  trainable=list(BIAS_KEYS), control_hz=HZ, inference_ms=INFERENCE_MS, speed=1, rtc_horizon=20, smooth=7)
    (args.out/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    with launch_simulation(None, args):
        import torch
        from dit_yuqi import serve_lemo
        if source not in Path(serve_lemo.__file__).resolve().parents:
            raise RuntimeError(f"Unexpected model source {serve_lemo.__file__}")
        env = make_env(args, training=True)
        try:
            with torch.no_grad():
                train_and_evaluate(env, args, variant, config)
        finally:
            env.close()


def scored_episode(env, model, seed, limit, video=None):
    row = run_episode(env, model, seed, limit, video)
    nearest = row["closest_wrist_on_table_m"]
    approach = 0.25 * np.exp(-nearest / 0.2) if nearest is not None else 0.0
    contact = 0.25 * float(row["contact_ticks"] > 0)
    tilt = (1 - np.cos(np.deg2rad(row["max_tilt_in_contact_deg"]))) / 2
    return dict(**row, objective=float(row["task_return"] + approach + contact + tilt),
                approach_bonus=float(approach), contact_bonus=contact, contact_tilt_bonus=float(tilt))


def train_and_evaluate(env, args, variant, config):
    import torch

    log = args.out/"episodes.jsonl"
    model = load_policy(args.checkpoint, variant, args.device)
    base = np.concatenate([t.cpu().numpy() for t in native_biases(model)]).astype(np.float64)
    center = base.copy()
    rng = np.random.default_rng(args.train_seed)
    for update in range(args.updates):
        gradient = np.zeros_like(center)
        for pair in range(args.pairs):
            seed = args.train_seed + update * args.pairs + pair
            noise = rng.standard_normal(center.shape)
            returns = {}
            # Each sign gets the same policy seed and scene; alternate ordering across pairs.
            for sign in ((1,-1) if pair % 2 == 0 else (-1,1)):
                set_biases(model, center + sign * args.sigma * noise)
                episode = scored_episode(env, model, seed, args.train_steps)
                returns[sign] = episode["objective"]
                record(log, dict(phase="train", update=update+1, pair=pair, sign=sign, **episode))
            gradient += (returns[1] - returns[-1]) * noise / (2 * args.sigma * args.pairs)
        step = args.lr * gradient
        step *= min(1., 0.06/max(float(np.linalg.norm(step)), 1e-12))
        center += step
        set_biases(model, center)
        record(args.out/"updates.jsonl", dict(update=update+1, gradient_norm=float(np.linalg.norm(gradient)),
               step_norm=float(np.linalg.norm(step)), output_bias=center.tolist()))
    checkpoint = args.out/"duo_box_flip_rl.pt"
    verification = export_checkpoint(model, args.checkpoint, checkpoint)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    # Load both deployment checkpoints afresh, then interleave assessments on held-out seeds.
    policies = {name:load_policy(path, variant, args.device) for name,path in
                [("baseline", args.checkpoint), ("trained", checkpoint)]}
    reloaded = np.concatenate([t.cpu().numpy() for t in native_biases(policies["trained"])])
    np.testing.assert_array_equal(reloaded, center.astype(np.float32))
    episodes = []
    for i, seed in enumerate(args.eval_seeds):
        for name in (("baseline","trained") if i%2 == 0 else ("trained","baseline")):
            video = args.out/f"{name}_seed{seed}.mp4" if args.video else None
            episode = dict(phase="evaluation", policy=name, **scored_episode(env, policies[name], seed, args.eval_steps, video))
            episodes.append(episode)
            record(log, episode)
    imported_speed = [key for key in sys.modules if key.split(".")[0] == "speed_rltoken"]
    if imported_speed:
        raise RuntimeError(f"Unexpected Speed modules: {imported_speed}")
    summary = dict(config=config, checkpoint=str(checkpoint.resolve()), verification=verification,
                   speed_rltoken_modules=imported_speed, reloaded_bias_verified=True, evaluation=episodes)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
