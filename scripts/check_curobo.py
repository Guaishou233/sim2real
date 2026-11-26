#!/usr/bin/env python3
"""Check cuRobo CUDA extensions and planning in the current Python environment."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path


def check() -> dict:
    import torch
    import curobo
    from curobo.geom.sdf.world import CollisionCheckerType, CollisionQueryBuffer
    from curobo.geom.types import Cuboid, WorldConfig
    from curobo.types.math import Pose
    from curobo.types.state import JointState
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

    assert torch.cuda.is_available(), "CUDA is unavailable"
    torch.manual_seed(42)
    extensions = ["lbfgs_step_cu", "kinematics_fused_cu", "line_search_cu", "tensor_step_cu", "geom_cu"]
    for name in extensions:
        importlib.import_module(f"curobo.curobolib.{name}")

    # Use an actual mesh so this also checks the installed Warp interoperability.
    world = WorldConfig(cuboid=[
        Cuboid(name="table", pose=[0, 0, -0.15, 1, 0, 0, 0], dims=[2, 2, 0.2]),
    ]).get_mesh_world()
    planner = MotionGen(MotionGenConfig.load_from_robot_config(
        "franka.yml", world, collision_checker_type=CollisionCheckerType.MESH,
        use_cuda_graph=True, interpolation_dt=0.01,
    ))
    print("Checking mesh collision queries...", flush=True)
    spheres = torch.tensor([[[[0, 0, -0.04, 0.02], [0, 0, 1, 0.02]]]], device="cuda")
    checker = planner.world_coll_checker
    buffer = CollisionQueryBuffer.initialize_from_shape(
        spheres.shape, planner.tensor_args, checker.collision_types,
    )
    distance = checker.get_sphere_distance(
        spheres, buffer, planner.tensor_args.to_device([1.0]),
        planner.tensor_args.to_device([0.01]),
    ).flatten()
    assert distance[0].item() > 0 and distance[1].item() <= 0, distance

    print("Warming up cuRobo (CUDA graphs enabled)...", flush=True)
    planner.warmup(enable_graph=True, warmup_js_trajopt=True)
    start = JointState.from_position(
        planner.get_retract_config().view(1, -1).clone(), joint_names=planner.joint_names,
    )
    target = start.clone()
    target.position[:, 0] += 0.2
    target_fk = planner.kinematics.get_state(target.position)
    goal = Pose(target_fk.ee_position.clone(), target_fk.ee_quaternion.clone())
    ik_result = planner.ik_solver.solve_single(goal)
    assert ik_result.success.any().item(), "IK failed"
    pose_result = planner.plan_single(start, goal, MotionGenPlanConfig(max_attempts=3))
    assert pose_result.success.all().item(), f"Pose planning failed: {pose_result.status}"
    trajectory = pose_result.get_interpolated_plan()
    assert trajectory.position.shape[0] > 1 and torch.isfinite(trajectory.position).all()
    final_fk = planner.kinematics.get_state(trajectory.position[-1:])
    position_error = torch.linalg.vector_norm(final_fk.ee_position - goal.position).item()
    quat_dot = (final_fk.ee_quaternion * goal.quaternion).sum(-1).abs().clamp(0, 1)
    rotation_error = (2 * torch.acos(quat_dot)).max().item()
    assert position_error < 0.005, position_error
    assert rotation_error < 0.05, rotation_error
    js_result = planner.plan_single_js(start, target, MotionGenPlanConfig(max_attempts=3))
    assert js_result.success.all().item(), f"Joint planning failed: {js_result.status}"
    torch.cuda.synchronize()
    return {
        "success": True,
        "curobo": curobo.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "warp": importlib.metadata.version("warp-lang"),
        "gpu": torch.cuda.get_device_name(),
        "extensions": extensions,
        "mesh_collision": True,
        "cuda_graph": True,
        "ik": True,
        "pose_planning": True,
        "joint_planning": True,
        "trajectory_steps": trajectory.position.shape[0],
        "position_error_m": position_error,
        "rotation_error_rad": rotation_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaacsim", action="store_true", help="Also launch headless Kit and import the Lab planner")
    parser.add_argument("--output", type=Path, help="Save validation results as JSON")
    args = parser.parse_args()
    app = None
    exit_code = 1
    try:
        if args.isaacsim:
            from isaacsim import SimulationApp

            app = SimulationApp({"headless": True})
            from isaaclab_mimic.motion_planners.curobo.curobo_planner import CuroboPlanner

            print(f"Isaac Lab planner imported: {CuroboPlanner.__name__}", flush=True)
        report = check()
        report["isaacsim_same_process"] = args.isaacsim
        if app is not None:
            for _ in range(3):
                app.update()
            report["isaacsim"] = importlib.metadata.version("isaacsim")
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        exit_code = 0
    except BaseException:
        # Kit closes via os._exit(); print the exception before that bypasses unwinding.
        if app is not None:
            import traceback

            traceback.print_exc()
        raise
    finally:
        if app is not None:
            app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
