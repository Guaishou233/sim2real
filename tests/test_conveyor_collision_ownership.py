"""回归：Part 刚体和 Collision 子网格分离时，加载器必须处理真实碰撞体。"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from simulation_rl_infra.envs.scene.conveyor import cloned_conveyors, prepare_conveyors


ROOT = "/World/envs/env_0/ConveyorBelt"
SCENE = Path(__file__).resolve().parents[1] / "assets/Sences/ConveyorBelt.usd"


def test_worktop_has_closed_support_with_the_original_landing_footprint():
    stage = Usd.Stage.Open(str(SCENE))
    part = stage.GetPrimAtPath("/World/pipline/AssemblyLine/TransferTable/Worktop/Part_250")
    collider = UsdGeom.Mesh(part.GetChild("Collision"))
    cad = UsdGeom.Mesh(part.GetChild("Visual"))

    def landing_triangles(mesh):
        points = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        tri = points[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        top = tri[(tri[:, :, 2].min(axis=1) >= points[:, 2].max() - 1.e-6) & (normals[:, 2] > 0)]
        return sorted(tuple(sorted(map(tuple, face[:, :2]))) for face in top)

    # Matching the actual triangle footprint also preserves the curved downstream cutout.
    footprint = landing_triangles(cad)
    assert footprint and landing_triangles(collider) == footprint
    points = np.asarray(collider.GetPointsAttr().Get())
    cad_z = np.asarray(cad.GetPointsAttr().Get())[:, 2]
    assert np.unique(points[:, 2]) == pytest.approx([cad_z.min(), cad_z.max()])
    faces = np.asarray(collider.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    edges = Counter((a, b) for face in faces for a, b in zip(face, np.roll(face, -1)))
    assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    assert UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get()
    assert UsdPhysics.MeshCollisionAPI(collider).GetApproximationAttr().Get() == UsdPhysics.Tokens.none


@pytest.mark.parametrize("split", [False, True])
def test_disables_owned_colliders_and_keeps_independent_bodies(split):
    stage = Usd.Stage.CreateInMemory()
    path = ROOT + "/Belt"
    if split:
        body = UsdGeom.Xform.Define(stage, path).GetPrim()
        shapes = [
            UsdGeom.Cube.Define(stage, path + "/Collision").GetPrim(),
            UsdGeom.Cube.Define(stage, path + "/Shapes/Collision2").GetPrim(),
        ]
        visual = UsdGeom.Cube.Define(stage, path + "/Visual").GetPrim()
    else:
        body = UsdGeom.Cube.Define(stage, path).GetPrim()
        shapes = [body]
    rb = UsdPhysics.RigidBodyAPI.Apply(body)
    rb.CreateKinematicEnabledAttr(True)
    rb.CreateVelocityAttr((0.25, 0.0, 0.0))
    # CollisionAPI 的默认值为 true；未手动创建 collisionEnabled 也应能关闭。
    for shape in shapes:
        UsdPhysics.CollisionAPI.Apply(shape)
    rubber = UsdShade.Material.Define(stage, ROOT + "/Rubber")
    UsdPhysics.MaterialAPI.Apply(rubber.GetPrim()).CreateDynamicFrictionAttr(0.65)
    UsdShade.MaterialBindingAPI.Apply(body).Bind(rubber, materialPurpose="physics")
    nested = UsdGeom.Xform.Define(stage, path + "/IndependentBody").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(nested)
    nested_shape = UsdGeom.Cube.Define(stage, path + "/IndependentBody/Collision").GetPrim()
    UsdPhysics.CollisionAPI.Apply(nested_shape)
    neighbour = UsdGeom.Cube.Define(stage, ROOT + "/Frame").GetPrim()
    UsdPhysics.CollisionAPI.Apply(neighbour)
    original = stage.GetRootLayer().ExportToString()
    stage.SetEditTarget(stage.GetSessionLayer())

    surfaces = prepare_conveyors(stage, ROOT)

    assert len(surfaces) == 1
    assert surfaces[0].velocity == pytest.approx((0.25, 0.0, 0.0))
    assert not body.HasAPI(UsdPhysics.RigidBodyAPI)
    for shape in shapes:
        attr = UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr()
        assert attr.GetTypeName() == Sdf.ValueTypeNames.Bool
        assert attr.Get() is False
    if split:
        assert not body.GetAttribute("physics:collisionEnabled")
        assert not visual.GetAttribute("physics:collisionEnabled")
    for shape in (nested_shape, neighbour):
        assert UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get() is True
    assert nested.HasAPI(UsdPhysics.RigidBodyAPI)
    proxy = stage.GetPrimAtPath(ROOT + "/ConveyorProxy_0")
    assert UsdPhysics.CollisionAPI(proxy).GetCollisionEnabledAttr().Get() is True
    assert proxy.HasAPI(UsdPhysics.RigidBodyAPI)
    assert not UsdPhysics.RigidBodyAPI(proxy).GetKinematicEnabledAttr().Get()
    material, _ = UsdShade.MaterialBindingAPI(proxy).ComputeBoundMaterial("physics")
    assert material.GetPath() == rubber.GetPath()
    filtered = set(UsdPhysics.FilteredPairsAPI(proxy).GetFilteredPairsRel().GetTargets())
    assert neighbour.GetPath() in filtered
    assert nested.GetPath() not in filtered
    assert stage.GetRootLayer().ExportToString() == original
    assert prepare_conveyors(stage, ROOT) == []


@pytest.mark.parametrize("num_envs", [1, 2])
def test_current_pipeline_scene_loads_without_untyped_parent_attributes(num_envs):
    """使用报错中的引用路径，覆盖真实场景及克隆环境；不改动源资产。"""
    source_bytes = SCENE.read_bytes()
    stage = Usd.Stage.CreateInMemory()
    roots = []
    for index in range(num_envs):
        env = UsdGeom.Xform.Define(stage, f"/World/envs/env_{index}")
        env.AddTranslateOp().Set((0.0, index * 30.0, 0.0))
        root = str(env.GetPath()) + "/ConveyorBelt"
        roots.append(root)
        stage.DefinePrim(root).GetReferences().AddReference(str(SCENE))
    stage.SetEditTarget(stage.GetSessionLayer())
    surfaces = prepare_conveyors(stage, roots)

    assert len(surfaces) == 6 * num_envs
    for surface in surfaces:
        body = stage.GetPrimAtPath(surface.prim_path)
        assert not body.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not body.GetAttribute("physics:collisionEnabled")
        collision = stage.GetPrimAtPath(surface.prim_path + "/Collision")
        assert UsdPhysics.CollisionAPI(collision).GetCollisionEnabledAttr().Get() is False
        assert not stage.GetPrimAtPath(surface.prim_path + "/Visual").HasAPI(UsdPhysics.CollisionAPI)
    for root in roots:
        assert sum(s.prim_path.startswith(root + "/") for s in surfaces) == 6
        for index in range(6):
            proxy = stage.GetPrimAtPath(f"{root}/ConveyorProxy_{index}")
            assert UsdPhysics.CollisionAPI(proxy).GetCollisionEnabledAttr().Get() is True
    assert prepare_conveyors(stage, roots) == []
    assert SCENE.read_bytes() == source_bytes


def test_newton_imports_proxies_before_cloning_and_reads_each_world():
    stage = Usd.Stage.CreateInMemory()
    prototype = stage.DefinePrim(ROOT, "Xform")
    prototype.GetReferences().AddReference(str(SCENE))
    source_surfaces = prepare_conveyors(stage, ROOT, source=prototype, kinematic=True)
    clone = ROOT.replace("env_0", "env_1")
    origin = UsdGeom.Xform.Define(stage, "/World/envs/env_1")
    origin.AddTranslateOp().Set((26, 0, 0))
    stage.DefinePrim(clone).GetReferences().AddInternalReference(ROOT)
    surfaces = cloned_conveyors(stage, (ROOT, clone))
    assert surfaces[:6] == source_surfaces
    assert len(surfaces) == 12
    for a, b in zip(source_surfaces, surfaces[6:], strict=True):
        assert b.prim_path == a.prim_path.replace(ROOT, clone)
        assert b.velocity == a.velocity
        assert b.min_xy == pytest.approx((a.min_xy[0] + 26, a.min_xy[1]))
    plate = stage.GetPrimAtPath(clone + "/ConveyorProxy_0")
    assert plate.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.RigidBodyAPI(plate).GetKinematicEnabledAttr().Get()
    assert plate.GetAttribute("newton:contactMargin").Get() == pytest.approx(0.005)


def test_standalone_stage_can_create_a_separate_proxy_root():
    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Cube.Define(stage, "/World/Belt").GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    body.CreateKinematicEnabledAttr(True)
    body.CreateVelocityAttr((0.25, 0, 0))
    surface, = prepare_conveyors(stage, ROOT)
    assert surface.prim_path == "/World/Belt"
    assert surface.proxy_path == ROOT + "/ConveyorProxy_0"
