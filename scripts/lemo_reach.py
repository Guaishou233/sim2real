#!/usr/bin/env python3
"""运行 ATOM 药盒抓放与数据采集，或 LEMO 方块持握演示。"""
import argparse
import secrets
import sys
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra import parse_launcher_args
from simulation_rl_infra.paths import repo_root


def collect_episode(env, output, episode_id, seed, observation):
    from simulation_rl_infra.data.atom_cameras import capture_views, frame_workspace
    from simulation_rl_infra.data.atom_episode import AtomEpisodeWriter

    if episode_id == 0:
        frame_workspace(env)
    images, masks = capture_views(env, first_frame=True)
    writer = AtomEpisodeWriter(output, episode_id, seed, env)
    try:
        initial_hold = env.adapter.commanded()[0].cpu().numpy()
        writer.capture(env, observation, initial_hold, images, masks, phase="initial")
        while env.runtime.sim.is_running():
            action = env.next_action()
            observation, _, success, timeout, info = env.step(action)
            terminal = success or timeout
            if env.tick % env.render_interval == 0 or terminal:
                images, masks = capture_views(env)
                writer.capture(env, observation, action, images, masks, phase=info["phase"], done=terminal,
                               success=success, info=info)
            if terminal:
                path = writer.finish(info)
                print(f"已保存 {path}（{'成功' if success else '失败'}）", flush=True)
                return True
    except BaseException:
        writer.abort()
        raise
    writer.abort()  # The simulator stopped before the terminal frame.
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("atom_medicine", "lemo_reach"), default="atom_medicine")
    parser.add_argument("--seed", type=int, help="首回合种子，后续逐回合加一")
    parser.add_argument("--episodes", type=int, help="运行指定回合数，默认持续循环")
    parser.add_argument("--output-dir", type=Path, help="ATOM 采集批次目录的父目录，默认 outputs/atom_medicine")
    parser.add_argument("--no-record", action="store_true", help="运行演示并关闭数据采集")
    parser.add_argument("--place-hand", choices=("left", "right", "random"),
                        help="ATOM 最终入白盒的手，默认左手。random 按回合种子选择左右手")
    args = parse_launcher_args(parser)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed 应为非负整数")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes 应为正整数")
    record = args.task == "atom_medicine" and not args.no_record
    if args.output_dir and not record:
        parser.error("--output-dir 需要启用 ATOM 药盒采集")
    if args.place_hand and args.task != "atom_medicine":
        parser.error("--place-hand 仅适用于 ATOM 药盒任务")
    if record:
        args.enable_cameras = True
    from isaaclab.app import launch_simulation

    with launch_simulation(None, args):
        from simulation_rl_infra.envs import build_scripted_cfg, make_scripted_env

        cfg = build_scripted_cfg(args.task)
        cfg.device = args.device or cfg.device
        base_seed = secrets.randbits(32) if args.seed is None else args.seed
        env = make_scripted_env(cfg, seed=base_seed)
        try:
            if record:
                from simulation_rl_infra.data.atom_cameras import install_atom_cameras

                install_atom_cameras(env.runtime)
                parent = (args.output_dir or repo_root() / "outputs/atom_medicine").expanduser().resolve()
                parent.mkdir(parents=True, exist_ok=True)
                output = Path(mkdtemp(prefix=datetime.now().strftime("pick_place_%Y%m%d_%H%M%S_"), dir=parent))
                print(f"采集目录 {output}", flush=True)
            while args.episodes is None or env.episode < args.episodes:
                episode_id = env.episode
                seed = base_seed + episode_id
                options = {"place_hand": args.place_hand} if args.place_hand else None
                observation, _ = env.reset(seed=seed if args.task == "atom_medicine" else None, options=options)
                if record:
                    if not collect_episode(env, output, episode_id, seed, observation):
                        break
                    continue
                while env.runtime.sim.is_running():
                    _, _, done, timeout, _ = env.step(env.next_action())
                    if done or timeout:
                        break
                else:
                    break
        finally:
            env.close()


if __name__ == "__main__":
    main()
