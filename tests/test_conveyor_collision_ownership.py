"""回归：Part 刚体和 Collision 子网格分离时，加载器必须处理真实碰撞体。"""

from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs.scene.conveyor import cloned_conveyors, prepare_conveyors


ROOT = "/World/envs/env_0/ConveyorBelt"
SCENE = Path(__file__).resolve().parents[1] / "assets/Sences/ConveyorBelt.usd"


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
    assert not proxy.HasAPI(UsdPhysics.RigidBodyAPI)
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
    source_surfaces = prepare_conveyors(stage, ROOT, source=prototype)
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
    assert stage.GetPrimAtPath(clone + "/ConveyorProxy_0").HasAPI(UsdPhysics.CollisionAPI)
