#!/usr/bin/env python3
"""Real GPU scene/RGB/joint/reward smoke test. No weights, training or checkpoints.

PYTHONPATH=$PWD:$PWD/third_party/RLinf ~/.venvs/lab3/bin/python scripts/check_speed_rlt_sim.py
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    from isaaclab.app import launch_simulation
    from simulation_rl_infra import parse_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--line", choices=["rl", "scripted", "teleop"], default="rl")
    parser.add_argument("--robot", default=None, help="资产 ID 或机型名；默认读取任务配置")
    parser.add_argument("--physics-backend", choices=["physx", "newton"], help="默认使用任务 YAML")
    args = parse_launcher_args(parser)
    args.enable_cameras = True
    with launch_simulation(None, args):
        import torch
        import numpy as np
        import omni.usd
        from pxr import UsdGeom
        from omegaconf import OmegaConf
        from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg, make_scripted_env, make_teleop_env
        from simulation_rl_infra.sim_tensors import as_torch
        from simulation_rl_infra.envs.usd_task_env import UsdTaskEnv
        from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg

        if args.line == "teleop":
            cfg = build_teleop_cfg("box_flip", args.robot)
            cfg.num_envs = args.num_envs
            make_env = make_teleop_env
        elif args.line == "scripted":
            cfg = build_scripted_cfg("box_flip", args.robot)
            cfg.num_envs = args.num_envs
            make_env = make_scripted_env
        else:
            root = Path(__file__).resolve().parents[1] / "simulation_rl_infra/rlinf/configs"
            action = OmegaConf.to_container(OmegaConf.load(root / "action/dual_joint.yaml"))
            cameras = OmegaConf.to_container(OmegaConf.load(root / "cameras/speed_three_rgb.yaml"))
            reward = OmegaConf.load(root / "task_reward/box_flip_sim.yaml")
            reward.max_episode_steps = 240
            cfg = BoxFlipEnvCfg(
                robot_asset_id=args.robot or "", num_envs=args.num_envs, device="cuda:0",
                action_adapter=action, cameras=cameras, reward_config=OmegaConf.to_container(reward),
                control_hz=30,
            )
            make_env = UsdTaskEnv
        if args.physics_backend:
            cfg.physics_backend = cfg.physics_parser = args.physics_backend
        env = make_env(cfg)
        cameras = cfg.cameras
        try:
            obs, _ = env.reset()
            actual_backend = type(env.runtime.robot).__module__.split(".")[0]
            assert actual_backend == f"isaaclab_{cfg.physics_backend}", actual_backend
            print(f"[physics] {actual_backend} manager={env.runtime.sim.physics_manager.__name__}", flush=True)
            stage = omni.usd.get_context().get_stage()
            cache = UsdGeom.XformCache()
            points = [cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path).GetParent())
                      for path in env.runtime.robot_prim_paths]
            expected_pos = np.array([point.ExtractTranslation() for point in points])
            rotations = [point.RemoveScaleShear().ExtractRotationQuat() for point in points]
            expected_rot = np.array([(*rot.GetImaginary(), rot.GetReal()) for rot in rotations])

            def check_pose(label):
                data = env.runtime.robot.data
                position = as_torch(data.root_link_pos_w).detach().cpu().numpy()
                rotation = as_torch(data.root_link_quat_w).detach().cpu().numpy()
                position_error = np.linalg.norm(position - expected_pos, axis=1).max()
                # q 与 -q 表示同一朝向；Isaac Lab 3 的四元数顺序为 xyzw。
                rotation = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
                alignment = np.abs(np.sum(rotation * expected_rot, axis=1))
                angle = np.degrees(2 * np.arccos(np.clip(alignment, 0, 1))).max()
                assert position_error < 1e-4, (label, position, expected_pos)
                assert angle < 0.1, (label, rotation, expected_rot, angle)
                print(f"[robot pose] {label} asset={cfg.robot_asset_id} position_error={position_error:.3g}m angle_error={angle:.3g}deg", flush=True)

            def check_rgb(obs):
                for name in cameras:
                    rgb = obs["policy"][name]
                    assert rgb.shape == (args.num_envs, 224, 224, 3), (name, rgb.shape)
                    assert rgb.dtype == torch.uint8 and rgb.float().std() > 0, name

            check_pose("initial")
            check_rgb(obs)
            hold = obs["policy"]["joint_state"].clone()
            assert hold.shape == (args.num_envs, env.action_spec.action_dim)
            bodies = env.runtime.bodies
            initial_pose = bodies.poses()
            initial_obs = obs["policy"].get("box_state")
            saved_obs = initial_obs.clone() if initial_obs is not None else None
            for _ in range(args.steps):
                obs, reward, terminated, truncated, info = env.step(hold)
                assert torch.isfinite(reward).all()
                assert reward.device == terminated.device == truncated.device
            check_pose("after-steps")
            check_rgb(obs)
            if initial_obs is not None:
                assert torch.equal(initial_obs, saved_obs)
                assert obs["policy"]["box_state"].device == hold.device
            before_pose, before_vel = bodies.poses(), bodies.velocities()
            obs, _ = env.reset(env_ids=[args.num_envs - 1])
            selected = torch.arange(len(initial_pose), device=hold.device) % args.num_envs == args.num_envs - 1
            after_pose, after_vel = bodies.poses(), bodies.velocities()
            torch.testing.assert_close(after_pose[selected], initial_pose[selected], atol=1e-5, rtol=0)
            torch.testing.assert_close(after_vel[selected], torch.zeros_like(after_vel[selected]))
            torch.testing.assert_close(after_pose[~selected], before_pose[~selected])
            torch.testing.assert_close(after_vel[~selected], before_vel[~selected])
            check_pose("partial-reset")
            check_rgb(obs)
            env.step(hold)
            check_pose("step-after-reset")
            obs, _ = env.reset()
            check_pose("full-reset")
            check_rgb(obs)
            print(f"[joint sim] ok line={args.line} envs={args.num_envs} steps={args.steps} RGB={len(cameras)} action_dim={env.action_spec.action_dim} reward={reward.tolist()} info={info}", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
