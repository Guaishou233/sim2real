"""遥操场景走标准 Isaac Lab 链路，物理场景按 USD 对齐。不启动仿真。"""

from __future__ import annotations

import inspect
import math
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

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
from simulation_rl_infra.tasks.box_flip.score import scene_box_paths

ROOT = Path(__file__).resolve().parents[1]
SCENE_DIR = ROOT / "simulation_rl_infra" / "envs" / "scene"
RIGID_SCENE = ROOT / "assets/Sences/ConveyorBeltRigid.usda"


def test_teleop_cfg_points_at_the_conveyor_usd() -> None:
    cfg = build_teleop_cfg("box_flip", "piper")
    assert cfg.line == "teleop"
    assert cfg.show_deformable_collision is False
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


def test_mailer_wireframe_uses_collision_faces_and_tracks_live_world_nodes():
    from simulation_rl_infra.envs.scene.deformable_collision_view import _CollisionSurfaces

    stage = Usd.Stage.CreateInMemory()
    asset_file = ROOT / "assets/objects/opaque_white_poly_mailer/isaac_opaque_white_poly_mailer.usd"
    paths, start_positions = [], []
    for i in range(2):
        root = UsdGeom.Xform.Define(stage, f"/Bag{i}")
        root.GetPrim().GetReferences().AddReference(str(asset_file))
        root.AddTranslateOp().Set((4.0 + i * 20.0, -10.0, 0.8))
        mesh = UsdGeom.TetMesh.Get(stage, f"/Bag{i}/Generate_a_SimReady/CollisionMesh")
        paths.append(str(mesh.GetPath()))
        world = mesh.ComputeLocalToWorldTransform(0)
        start_positions.append([world.Transform(Gf.Vec3d(v)) for v in mesh.GetPointsAttr().Get()])
    faces = np.asarray(mesh.GetSurfaceFaceVertexIndicesAttr().Get())
    assert faces.ndim == 2 and faces.shape[0] > 0 and faces.shape[1] == 3
    positions = np.array(start_positions, dtype=np.float32)
    view = SimpleNamespace(collision_mesh_prim_paths=paths,
                           get_collision_nodal_positions=lambda: SimpleNamespace(numpy=lambda: positions))

    def polygon_mesh(points, colors, counts, indices, *, wireframe, **kwargs):
        assert wireframe
        np.testing.assert_array_equal(np.reshape(indices, (-1, 3)), faces)
        np.testing.assert_array_equal(counts, np.full(len(faces), 3))
        return SimpleNamespace(positions=points)

    surface = _CollisionSurfaces(SimpleNamespace(root_view=view), stage, polygon_mesh)
    np.testing.assert_array_equal([drawn.positions for drawn in surface.meshes], positions)

    # The first bag moves with the belt. The second deforms at one surface vertex.
    positions[0, :, 0] += 0.1
    positions[1, faces[0, 0], 2] -= 0.02
    surface.update()
    np.testing.assert_array_equal([drawn.positions for drawn in surface.meshes], positions)


def test_task_parcels_have_six_thin_walls_and_an_empty_interior() -> None:
    scene = str(RIGID_SCENE)
    stage = Usd.Stage.Open(scene)
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    transforms = UsdGeom.XformCache()
    for path in scene_box_paths(str(stage.GetDefaultPrim().GetPath()), scene):
        parcel = stage.GetPrimAtPath(path)
        parcel_to_world = transforms.GetLocalToWorldTransform(parcel)
        assert tuple(Gf.Transform(parcel_to_world).GetScale()) == pytest.approx((1, 1, 1))
        prims = list(Usd.PrimRange(parcel, Usd.TraverseInstanceProxies()))
        mesh = next(p for p in prims if p.GetName() == "M_LongBox_A01_Body")
        mesh_to_parcel, _ = transforms.ComputeRelativeTransform(mesh, parcel)
        outer = Gf.Range3d()
        for point in UsdGeom.Mesh(mesh).GetPointsAttr().Get():
            outer.UnionWith(mesh_to_parcel.Transform(Gf.Vec3d(point)))
        # The parcel's long edge follows local Y in the conveyor scene.
        assert tuple(outer.GetSize()) == pytest.approx((0.10, 0.17, 0.12), abs=1.e-7)
        colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)
                     and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        assert len(colliders) == 6
        walls = []
        collision_bounds = Gf.Range3d()
        for collider in colliders:
            assert collider.IsA(UsdGeom.Cube)
            material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
            cardboard = material.GetPrim()
            assert cardboard.GetAttribute("physxMaterial:compliantContactStiffness").Get() == pytest.approx(160_000)
            assert cardboard.GetAttribute("physxMaterial:compliantContactDamping").Get() == pytest.approx(85)
            half = Gf.Vec3d(UsdGeom.Cube(collider).GetSizeAttr().Get() / 2)
            wall_to_parcel, _ = transforms.ComputeRelativeTransform(collider, parcel)
            wall = Gf.BBox3d(Gf.Range3d(-half, half), wall_to_parcel).ComputeAlignedRange()
            assert min(wall.GetSize()) == pytest.approx(0.003)
            assert not wall.Contains(outer.GetMidpoint())
            collision_bounds.UnionWith(wall)
            walls.append(wall)

        assert tuple(collision_bounds.GetMin()) == pytest.approx(tuple(outer.GetMin()), abs=1.e-7)
        assert tuple(collision_bounds.GetMax()) == pytest.approx(tuple(outer.GetMax()), abs=1.e-7)
        # A probe in the middle of each outside face must meet exactly one wall.
        for axis in range(3):
            for face in (outer.GetMin(), outer.GetMax()):
                probe = outer.GetMidpoint()
                probe[axis] = face[axis] + math.copysign(0.0015, probe[axis] - face[axis])
                assert sum(wall.Contains(probe) for wall in walls) == 1
        for a, b in combinations(walls, 2):
            overlap = Gf.Range3d.GetIntersection(a, b)
            assert overlap.IsEmpty() or min(overlap.GetSize()) < 1.e-7
        outer_size = outer.GetSize()
        shell_volume = math.prod(outer_size) - math.prod(side - 0.006 for side in outer_size)
        assert sum(math.prod(wall.GetSize()) for wall in walls) == pytest.approx(shell_volume)


def test_parcel_mass_properties_match_the_cardboard_shell() -> None:
    scene = str(RIGID_SCENE)
    stage = Usd.Stage.Open(scene)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "guide", "proxy", "render"], False, True)
    for path in scene_box_paths(str(stage.GetDefaultPrim().GetPath()), scene):
        parcel = stage.GetPrimAtPath(path)
        properties = UsdPhysics.MassAPI(parcel)
        assert path not in auto_compute_mass_bodies(stage)
        mass = properties.GetMassAttr().Get()
        assert mass == pytest.approx(0.10)
        walls = [bounds.ComputeRelativeBound(p, parcel).ComputeAlignedRange()
                 for p in Usd.PrimRange(parcel, Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        volumes = [math.prod(wall.GetSize()) for wall in walls]
        total_volume = sum(volumes)
        center = sum((w.GetMidpoint() * v for w, v in zip(walls, volumes)), Gf.Vec3d()) / total_volume
        inertia = Gf.Vec3d()
        for wall, volume in zip(walls, volumes):
            dx, dy, dz = wall.GetMidpoint() - center
            x, y, z = wall.GetSize()
            # Add the panel inertia at its center and its parallel-axis contribution.
            offset = Gf.Vec3d(dy**2 + dz**2, dx**2 + dz**2, dx**2 + dy**2)
            panel = Gf.Vec3d(y**2 + z**2, x**2 + z**2, x**2 + y**2) / 12
            inertia += (panel + offset) * (mass * volume / total_volume)
        assert tuple(properties.GetCenterOfMassAttr().Get()) == pytest.approx(tuple(center), abs=1.e-8)
        assert tuple(properties.GetDiagonalInertiaAttr().Get()) == pytest.approx(tuple(inertia))
        assert properties.GetPrincipalAxesAttr().Get() == Gf.Quatf.GetIdentity()


def test_zero_mass_boxes_go_to_the_parser() -> None:
    stage = Usd.Stage.Open(str(RIGID_SCENE))
    stage.SetEditTarget(stage.GetSessionLayer())
    prim = stage.GetPrimAtPath("/World/Object_point/longbox_a10")
    UsdPhysics.MassAPI(prim).GetMassAttr().Set(0.0)
    assert str(prim.GetPath()) in auto_compute_mass_bodies(stage)


def test_cardboard_material_composes_from_the_packaged_asset() -> None:
    from pxr import UsdShade

    stage = Usd.Stage.Open(str(RIGID_SCENE))
    assert not stage.GetCompositionErrors()
    path, *_ = scene_box_paths(str(stage.GetDefaultPrim().GetPath()), str(RIGID_SCENE))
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
    assert remap_scene_prim("/World/Object_point/longbox_a10") == f"{root}/Object_point/longbox_a10"
    assert remap_scene_prim("/World") == root
    assert remap_scene_prim("") == ""
    assert remap_scene_prim("/Other/thing") == "/Other/thing"


def test_simulation_cfg_matches_usd() -> None:
    pytest.importorskip("isaaclab")
    facts = load_physics_scene(resolve_scene_usd(None))
    cfg = build_simulation_cfg(facts, device="cuda:0")
    assert cfg.dt == pytest.approx(1.0 / 120.0)
    assert tuple(cfg.gravity) == pytest.approx((0.0, 0.0, -9.81))
    assert cfg.physics_prim_path == "/PhysicsScene"
    assert cfg.physics.solver_type == 1
    assert simulation_mismatches(cfg, facts) == []


def test_cuda_device_conflicts_with_usd_gpu_flag() -> None:
    pytest.importorskip("isaaclab")
    facts = load_physics_scene(resolve_scene_usd(None))
    with pytest.raises(ValueError):
        build_simulation_cfg(facts, device="cpu")
