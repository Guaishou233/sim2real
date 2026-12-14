"""Placement, conveyor direction and model evaluation in the VideoLab CAD frame."""
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.configure_pipeline_conveyors import BELTS
from scripts.eval_az1_box_flip import ROOT, make_env
from scripts.spawn_conveyor_item import MARKER, spawn_item
from simulation_rl_infra.envs import usd_task_env
from simulation_rl_infra.envs.scene import prepare_conveyors, robot_spawn_point_pose
from simulation_rl_infra.tasks.box_flip.score import scene_box_paths

SCENES = ROOT / "assets/Sences"
LAB = SCENES / "VideoLab.usd"
EVAL = SCENES / "VideoLabAZ1.usda"
LINE = "/World/pipline/AssemblyLine/"


def _world(stage, path):
    return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)


@pytest.mark.parametrize("scene", [LAB, EVAL])
def test_conveyor_drives_in_cad_coordinates(scene):
    stage = Usd.Stage.Open(str(scene))
    assert not stage.GetCompositionErrors()
    assert _world(stage, "/World/pipline") == Gf.Matrix4d(1)
    playback = stage.GetPrimAtPath("/ConveyorPlayback")
    assert playback.IsActive() == (scene == LAB)
    if playback.IsActive():
        script, = playback.GetAttribute("omni:scripting:scripts").Get()
        assert script.resolvedPath == str(SCENES / "conveyor_playback.py")
    if scene == EVAL:
        for name in ("Parcel", "Parcel_02"):
            carton = stage.GetPrimAtPath("/World/Packing/" + name)
            assert not carton or not carton.IsActive()

    stage.SetEditTarget(stage.GetSessionLayer())
    surfaces = prepare_conveyors(stage, "/World")
    assert {s.prim_path for s in surfaces} == {LINE + suffix for suffix in BELTS}
    assert sum(bool(s.roller_path) for s in surfaces) == 1
    for surface in surfaces:
        assert surface.velocity == pytest.approx(BELTS[surface.prim_path.removeprefix(LINE)])
        assert not UsdPhysics.CollisionAPI(stage.GetPrimAtPath(surface.prim_path + "/Collision")).GetCollisionEnabledAttr().Get()
        assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(surface.proxy_path)).GetCollisionEnabledAttr().Get()


def test_az1_follows_both_editable_marker_poses(monkeypatch):
    monkeypatch.setattr(usd_task_env, "UsdTaskEnv", lambda cfg: cfg)
    args = SimpleNamespace(steps=900, device="cuda:0")
    cfg = make_env(args, label_face_trials=True)
    assert cfg.usd_path == str(EVAL)
    assert scene_box_paths("", cfg.usd_path) == ("/Object_point/Parcel",)
    stage = Usd.Stage.Open(cfg.usd_path)
    stage.SetEditTarget(stage.GetSessionLayer())
    position, orientation = robot_spawn_point_pose(LAB, "/World/robotpoint")
    assert cfg.robot_spawn.base_pos == pytest.approx(position)
    assert cfg.robot_spawn.base_rot == pytest.approx(orientation)
    for source, target in [("/World/robotpoint", "/World/robopoint"), ("/World/objectpoint", MARKER + "/Parcel")]:
        assert _world(stage, target) == _world(stage, source)
        # Exercise edits in the session only, including a new transform op and order.
        marker = UsdGeom.Xformable(stage.GetPrimAtPath(source))
        marker.AddTranslateOp(opSuffix="test").Set(Gf.Vec3d(.1, -.02, .03))
        marker.AddRotateXYZOp(opSuffix="test").Set(Gf.Vec3f(5, -7, 43))
        assert _world(stage, target) == _world(stage, source)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(LINE + "TransferTable/Worktop/Part_250/Collision"))
    vertices = np.array([mesh.ComputeLocalToWorldTransform(0).Transform(Gf.Vec3d(v))
                         for v in mesh.GetPointsAttr().Get()])
    top_z = vertices[:, 2].max()
    assert cfg.reward_config["fallen_z"] < top_z
    assert top_z == pytest.approx(.196910, abs=1e-6)


def test_trial_inherits_lab_fall_height_while_warehouse_retains_its_own(monkeypatch, tmp_path):
    monkeypatch.setattr(usd_task_env, "UsdTaskEnv", lambda cfg: cfg)
    args = SimpleNamespace(steps=900, device="cuda:0")
    warehouse = make_env(args, training=True)
    assert warehouse.usd_path == str(SCENES / "ConveyorBeltAZ1.usda")
    trial = tmp_path / "trial.usda"
    spawn_item(trial, scene=EVAL, item="box_21", random_pose=True, seed=32)
    args.scene_usd = trial
    lab = make_env(args)
    assert lab.reward_config["fallen_z"] == pytest.approx(warehouse.reward_config["fallen_z"] - .556201357)
    assert scene_box_paths("", lab.usd_path) == ("/Object_point/Parcel",)
    args.scene_usd = warehouse.usd_path
    assert make_env(args).reward_config["fallen_z"] == warehouse.reward_config["fallen_z"]
