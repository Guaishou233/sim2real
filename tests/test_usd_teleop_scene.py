"""遥操场景以 USD 为准。不启动仿真。"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np

from simulation_rl_infra.envs.build import build_teleop_cfg
from pxr import Usd

from simulation_rl_infra.envs.resolve_scenes import (
    load_physics_scene,
    load_robot_drives,
    resolve_scene_usd,
    zero_mass_collision_bodies,
)
from simulation_rl_infra.envs.usd_teleop_env import ACTION_DIM, position_targets

ROOT = Path(__file__).resolve().parents[1]


def test_teleop_cfg_points_at_the_playable_usd() -> None:
    cfg = build_teleop_cfg("pick_place", "openarm")
    assert cfg.line == "teleop"
    assert cfg.usd_path.endswith("assets/Sences/ConveyorBeltdemo.usd")
    assert Path(cfg.usd_path).is_file()
    assert not hasattr(cfg, "scene")
    assert "install_task_scene" not in inspect.getsource(build_teleop_cfg)
    teleop_source = (ROOT / "simulation_rl_infra" / "envs" / "usd_teleop_env.py").read_text(encoding="utf-8")
    play_source = (ROOT / "simulation_rl_infra" / "envs" / "resolve_scenes" / "play.py").read_text(encoding="utf-8")
    assert "ResolvedScene" in teleop_source
    assert "open_stage" not in teleop_source
    assert "attach_stage" not in teleop_source
    for source in (teleop_source, play_source):
        assert "SimulationContext(" not in source
        assert "isaaclab.sim" not in source
        assert "install_task_scene" not in source
        assert "set_dof_stiffnesses" not in source
        assert "write_parsed_mass" not in source
        assert "set_masses" not in source
    assert "open_stage" in play_source
    assert "attach_stage" in play_source


def test_zero_mass_boxes_go_to_the_parser() -> None:
    stage = Usd.Stage.Open(str(resolve_scene_usd(None)))
    paths = zero_mass_collision_bodies(stage)
    assert paths == [
        "/World/longbox_a10",
        "/World/longbox_a10_01",
        "/World/longbox_a10_02",
        "/World/longbox_a10_03",
    ]
    prim = stage.GetPrimAtPath("/World/longbox_a10")
    assert float(prim.GetAttribute("physics:mass").Get()) == 0.0
    assert float(prim.GetAttribute("physics:density").Get()) == 0.0


def test_usd_physics_scene_and_drives_stay_authored() -> None:
    path = resolve_scene_usd(None)
    physics = load_physics_scene(path)
    assert physics.prim_path == "/PhysicsScene"
    assert physics.gpu_dynamics is True
    assert math.isinf(physics.gravity_magnitude) and physics.gravity_magnitude < 0.0

    drives = {drive.name: drive for drive in load_robot_drives(path)}
    joint = drives["left_joint1"]
    assert joint.motion == "revolute"
    assert math.isclose(joint.stiffness, 1.7453292608261108, rel_tol=0.0, abs_tol=1.0e-6)
    assert math.isclose(joint.damping, 0.01745329238474369, rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(joint.lower, math.radians(-150.00035095214844), rel_tol=0.0, abs_tol=1.0e-6)

    defaults = {drive.name: drive.target for drive in drives.values()}
    held = position_targets(np.zeros(ACTION_DIM, dtype=np.float32), defaults, list(drives.values()))
    assert held["left_joint1"] == defaults["left_joint1"]
    assert "stiffness" not in held

    action = np.zeros(ACTION_DIM, dtype=np.float32)
    action[-2] = 1.0
    action[-1] = -1.0
    moved = position_targets(action, defaults, list(drives.values()))
    assert math.isclose(moved["left_joint7"], 0.04)
    assert math.isclose(moved["left_joint8"], -0.04)
    assert moved["right_joint7"] == 0.0
    assert moved["right_joint8"] == 0.0
    assert math.isclose(drives["left_joint1"].stiffness, joint.stiffness)
