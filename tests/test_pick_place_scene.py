import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs.build import build_scripted_cfg
from simulation_rl_infra.envs.scene import load_task_config, resolve_task_scene
from simulation_rl_infra.envs.scene.read import dynamic_body_prims
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config


def test_scripted_pick_place_uses_one_piper_in_its_own_workcell():
    cfg = build_scripted_cfg("pick_place")
    assert cfg.robot_asset_id == "piper_uni"
    assert len(cfg.robot_spawns) == 1
    assert cfg.robot_spawn.prim_path == "{ENV_REGEX_NS}/PickPlace/robopoint/piper"
    actions = JointActionSpec(default_joint_config(cfg.robot_spawns), cfg.robot_spawns)
    assert actions.action_dim == 7


def test_box_and_goal_match_the_authored_contact_surfaces():
    spec = resolve_task_scene("pick_place", "piper")
    settings = load_task_config("pick_place", "piper")["pick_place"]
    stage = Usd.Stage.Open(spec.usd_path)
    assert not stage.GetCompositionErrors()
    workcell = stage.GetDefaultPrim()
    assert not any(p.IsA(UsdPhysics.Scene) for p in Usd.PrimRange(workcell))
    box, = dynamic_body_prims(workcell)
    assert str(box.GetPath()) == settings["object_path"]
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    box_bounds = bounds.ComputeWorldBound(box).ComputeAlignedRange()
    goal = stage.GetPrimAtPath(settings["goal_path"])
    goal_pos = UsdGeom.XformCache().GetLocalToWorldTransform(goal).ExtractTranslation()
    start, = settings["pick_support_paths"]
    end, = settings["support_paths"]
    start_floor, end_floor = (stage.GetPrimAtPath(path) for path in (start, end))
    assert start_floor.HasAPI(UsdPhysics.CollisionAPI) and end_floor.HasAPI(UsdPhysics.CollisionAPI)
    start_bounds = bounds.ComputeWorldBound(start_floor).ComputeAlignedRange()
    end_bounds = bounds.ComputeWorldBound(end_floor).ComputeAlignedRange()
    # The box settles under gravity from a small clearance above the stand.
    assert 0 <= box_bounds.GetMin()[2] - start_bounds.GetMax()[2] <= 0.005
    # The configured goal denotes the whole box resting inside the bin footprint.
    half_size = box_bounds.GetSize() * 0.5
    assert goal_pos[2] - half_size[2] == pytest.approx(end_bounds.GetMax()[2])
    for axis in (0, 1):
        assert end_bounds.GetMin()[axis] < goal_pos[axis] - half_size[axis]
        assert end_bounds.GetMax()[axis] > goal_pos[axis] + half_size[axis]


def test_randomized_usd_is_reproducible_and_moves_goal_to_resting_height(tmp_path):
    import json
    import numpy as np
    from simulation_rl_infra.tasks.pick_place.randomization import read_nominal_geometry, write_episode_scene

    settings = load_task_config("pick_place")["pick_place"]
    source = resolve_task_scene("pick_place").usd_path
    first = tmp_path / "sample.usda"
    nominal = read_nominal_geometry(source, settings)
    record = write_episode_scene(source, first, settings, seed=14)
    assert write_episode_scene(source, tmp_path / "same.usda", settings, seed=14) == record
    assert write_episode_scene(source, tmp_path / "replay.usda", settings, seed=99,
                               recorded=json.loads(json.dumps(record))) == record
    other = write_episode_scene(source, tmp_path / "other.usda", settings, seed=15)
    assert other["dimensions_wlh_m"] != record["dimensions_wlh_m"]
    assert other["position_w_m"] != record["position_w_m"]
    assert other["yaw_deg"] != record["yaw_deg"]
    assert read_nominal_geometry(source, settings) == nominal

    stage = Usd.Stage.Open(str(first))
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    box = stage.GetPrimAtPath(settings["object_path"])
    bound = bbox.ComputeWorldBound(box).ComputeAlignedRange()
    assert tuple(bound.GetMidpoint()) == pytest.approx(record["position_w_m"])
    assert UsdPhysics.MassAPI(box).GetMassAttr().Get() == pytest.approx(record["mass_kg"])
    assert tuple(UsdPhysics.MassAPI(box).GetDiagonalInertiaAttr().Get()) == pytest.approx(record["inertia_local_kg_m2"])
    mass_ratio = np.prod(record["dimensions_wlh_m"]) / np.prod(nominal["dimensions_wlh_m"])
    assert record["mass_kg"] == pytest.approx(nominal["mass_kg"] * mass_ratio)
    assert record["goal_position_w_m"][2] == pytest.approx(0.196 + bound.GetSize()[2] / 2)

    marker_path = settings["goal_marker_path"]
    marker_pos = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(marker_path)).ExtractTranslation()
    source_stage = Usd.Stage.Open(source)
    original_marker = UsdGeom.XformCache().GetLocalToWorldTransform(source_stage.GetPrimAtPath(marker_path))
    assert tuple(marker_pos) == pytest.approx(tuple(original_marker.ExtractTranslation()))
