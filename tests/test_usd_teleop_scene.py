"""遥操场景走标准 Isaac Lab 链路，物理场景按 USD 对齐。不启动仿真。"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs.build import build_teleop_cfg
from simulation_rl_infra.envs.scene import (
    auto_compute_mass_bodies,
    build_simulation_cfg,
    env_scene_root,
    gravity_from_facts,
    load_physics_scene,
    physx_kwargs_from_facts,
    remap_scene_prim,
    resolve_scene_usd,
    simulation_mismatches,
)

ROOT = Path(__file__).resolve().parents[1]
SCENE_DIR = ROOT / "simulation_rl_infra" / "envs" / "scene"


def test_teleop_cfg_points_at_the_conveyor_usd() -> None:
    cfg = build_teleop_cfg("box_flip", "piper")
    assert cfg.line == "teleop"
    assert cfg.usd_path.endswith("assets/Sences/ConveyorBelt.usd")
    assert Path(cfg.usd_path).is_file()
    assert cfg.robot_prim_path == ""
    assert not hasattr(cfg, "scene")
    assert "install_task_scene" not in inspect.getsource(build_teleop_cfg)
    teleop_source = (ROOT / "simulation_rl_infra" / "envs" / "usd_teleop_env.py").read_text(encoding="utf-8")
    runtime_source = (SCENE_DIR / "runtime.py").read_text(encoding="utf-8")
    scene_source = (SCENE_DIR / "scene_cfg.py").read_text(encoding="utf-8")
    assert "SceneRuntime" in teleop_source
    assert "SimulationContext" in runtime_source
    assert "InteractiveScene" in runtime_source
    assert "UsdFileCfg" in scene_source
    for source in (teleop_source, runtime_source):
        assert "open_stage" not in source
        assert "set_dof_stiffnesses" not in source
        assert "set_masses" not in source
    # 重建场景时不能写死刚体/质量/碰撞属性，否则 auto compute 质量会被顶掉。
    assert "mass_props=" not in scene_source
    assert "rigid_props=" not in scene_source
    assert "collision_props=" not in scene_source


def test_parcel_mass_properties_match_a_uniform_loaded_box() -> None:
    stage = Usd.Stage.Open(str(resolve_scene_usd(None)))
    prim = stage.GetPrimAtPath("/World/longbox_a10")
    properties = UsdPhysics.MassAPI(prim)
    assert str(prim.GetPath()) not in auto_compute_mass_bodies(stage)
    mass = properties.GetMassAttr().Get()
    assert mass == pytest.approx(0.5)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    box = bounds.ComputeUntransformedBound(prim).ComputeAlignedRange()
    x, y, z = box.GetSize()
    inertia = (mass * (y**2 + z**2) / 12, mass * (x**2 + z**2) / 12, mass * (x**2 + y**2) / 12)
    assert tuple(properties.GetCenterOfMassAttr().Get()) == pytest.approx(tuple(box.GetMidpoint()))
    assert tuple(properties.GetDiagonalInertiaAttr().Get()) == pytest.approx(inertia)
    assert properties.GetPrincipalAxesAttr().Get() == Gf.Quatf.GetIdentity()


def test_zero_mass_boxes_go_to_the_parser() -> None:
    stage = Usd.Stage.Open(str(resolve_scene_usd(None)))
    stage.SetEditTarget(stage.GetSessionLayer())
    prim = stage.GetPrimAtPath("/World/longbox_a10")
    UsdPhysics.MassAPI(prim).GetMassAttr().Set(0.0)
    assert str(prim.GetPath()) in auto_compute_mass_bodies(stage)


def test_cardboard_material_composes_from_the_packaged_asset() -> None:
    from pxr import UsdShade
    from simulation_rl_infra.tasks.box_flip.score import scene_box_paths

    stage = Usd.Stage.Open(str(resolve_scene_usd(None)))
    assert not stage.GetCompositionErrors()
    path, *_ = scene_box_paths(str(stage.GetDefaultPrim().GetPath()))
    colliders = [p for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert colliders
    for collider in colliders:
        material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
        api = UsdPhysics.MaterialAPI(material.GetPrim())
        assert api
        assert api.GetDensityAttr().Get() == 689
        assert api.GetDynamicFrictionAttr().Get() == pytest.approx(0.7)


def test_usd_physics_scene_is_translated() -> None:
    facts = load_physics_scene(resolve_scene_usd(None))
    assert facts.prim_path == "/PhysicsScene"
    assert facts.gpu_dynamics is True
    assert math.isinf(facts.gravity_magnitude) and facts.gravity_magnitude < 0.0
    assert facts.uses_default_gravity
    assert gravity_from_facts(facts) == (0.0, 0.0, -9.81)
    kwargs = physx_kwargs_from_facts(facts)
    assert kwargs["solver_type"] == 1
    assert kwargs["enable_ccd"] is False
    assert kwargs["bounce_threshold_velocity"] == 0.5


def test_scene_prim_paths_are_remapped() -> None:
    root = env_scene_root(0)
    assert root == "/World/envs/env_0/ConveyorBelt"
    assert remap_scene_prim("/World/longbox_a10") == f"{root}/longbox_a10"
    assert remap_scene_prim("/World") == root
    assert remap_scene_prim("") == ""
    assert remap_scene_prim("/Other/thing") == "/Other/thing"


def test_simulation_cfg_matches_usd() -> None:
    pytest.importorskip("isaaclab")
    facts = load_physics_scene(resolve_scene_usd(None))
    cfg = build_simulation_cfg(facts, device="cuda:0")
    assert cfg.dt == pytest.approx(1.0 / 60.0)
    assert tuple(cfg.gravity) == pytest.approx((0.0, 0.0, -9.81))
    assert cfg.physics_prim_path == "/PhysicsScene"
    assert cfg.physics.solver_type == 1
    assert simulation_mismatches(cfg, facts) == []


def test_cuda_device_conflicts_with_usd_gpu_flag() -> None:
    pytest.importorskip("isaaclab")
    facts = load_physics_scene(resolve_scene_usd(None))
    with pytest.raises(ValueError):
        build_simulation_cfg(facts, device="cpu")
