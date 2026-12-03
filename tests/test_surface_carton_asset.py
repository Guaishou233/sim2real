from collections import Counter

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from simulation_rl_infra.envs.scene.read import default_scene_usd, is_deformable_body
from simulation_rl_infra.tasks.box_flip.score import scene_box_paths


DEFORMABLE_SCENE = default_scene_usd().with_name("ConveyorBeltSurface.usda")
RIGID_SCENE = DEFORMABLE_SCENE.with_name("ConveyorBeltRigid.usda")


def test_surface_entrypoints_select_one_deformable_parcel():
    paths = (DEFORMABLE_SCENE, DEFORMABLE_SCENE.parent / "experiments/ConveyorBeltDeformable.usda")
    for path in paths:
        stage = Usd.Stage.Open(str(path))
        root = stage.GetPrimAtPath("/World/Object_point/longbox_a10")
        assert not stage.GetCompositionErrors()
        assert scene_box_paths("/World", str(path)) == (str(root.GetPath()) + "/Shell",)
        assert is_deformable_body(root.GetChild("Shell"))
        assert [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [root.GetChild("Backing")]


def test_rigid_reference_selects_only_the_six_walls():
    stage = Usd.Stage.Open(str(RIGID_SCENE))
    root = stage.GetPrimAtPath("/World/Object_point/longbox_a10")
    assert scene_box_paths("/World", str(RIGID_SCENE)) == (str(root.GetPath()),)
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    assert [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [root]
    assert not any(is_deformable_body(p) for p in prims)
    colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)
                 and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    assert len(colliders) == 6 and all(p.IsA(UsdGeom.Cube) for p in colliders)


def test_surface_and_rigid_variants_share_the_warehouse_pose_and_inertia():
    rigid = Usd.Stage.Open(str(RIGID_SCENE))
    path = DEFORMABLE_SCENE
    surface = Usd.Stage.Open(str(path))
    root = "/World/Object_point/longbox_a10"
    shell, = scene_box_paths("/World", str(path))
    assert shell == root + "/Shell"
    assert rigid.GetPrimAtPath(root).HasAPI(UsdPhysics.RigidBodyAPI)
    assert not surface.GetPrimAtPath(shell).HasAPI(UsdPhysics.RigidBodyAPI)
    assert surface.GetTimeCodesPerSecond() == rigid.GetTimeCodesPerSecond()
    assert surface.GetPrimAtPath("/PhysicsScene").GetAttribute("physxScene:timeStepsPerSecond").Get() == 120
    for name in (root, "/World/robopoint", "/World/pipline"):
        expected = UsdGeom.Xformable(rigid.GetPrimAtPath(name)).ComputeLocalToWorldTransform(0)
        actual = UsdGeom.Xformable(surface.GetPrimAtPath(name)).ComputeLocalToWorldTransform(0)
        np.testing.assert_allclose(actual, expected)
    mass = surface.GetPrimAtPath(shell).GetAttribute("omniphysics:mass").Get()
    backing = surface.GetPrimAtPath(root + "/Backing")
    assert backing.HasAPI(UsdPhysics.RigidBodyAPI)
    assert not UsdPhysics.RigidBodyAPI(backing).GetKinematicEnabledAttr().Get()
    rigid_mass = UsdPhysics.MassAPI(rigid.GetPrimAtPath(root))
    core = UsdPhysics.MassAPI(backing)
    np.testing.assert_allclose(mass + core.GetMassAttr().Get(), rigid_mass.GetMassAttr().Get())

    # Independent six-face uniform-area shell inertia about the box center.
    mesh = surface.GetPrimAtPath(shell + "/SimMesh")
    points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
    mesh_to_parcel, _ = UsdGeom.XformCache().ComputeRelativeTransform(mesh, surface.GetPrimAtPath(root))
    matrix = np.asarray(mesh_to_parcel)
    points = points @ matrix[:3, :3] + matrix[3, :3]
    widths = np.ptp(points, axis=0)
    # The simulation nodes lie midway through the 3 mm cardboard wall.
    shell_half_wall = mesh.GetAttribute("physxCollision:restOffset").Get()
    assert UsdGeom.GetStageMetersPerUnit(surface) == 1.0
    np.testing.assert_allclose(widths + 2 * shell_half_wall, (0.10, 0.17, 0.12), atol=1.e-7)
    np.testing.assert_allclose((points.min(0) + points.max(0)) / 2,
                               rigid_mass.GetCenterOfMassAttr().Get(), atol=1.e-7)
    face_areas = np.prod(widths) / widths
    second_moments = mass * widths**2 * (1 / 12 + face_areas / face_areas.sum() / 6)
    shell_inertia = second_moments.sum() - second_moments
    np.testing.assert_allclose(np.asarray(core.GetDiagonalInertiaAttr().Get()) + shell_inertia,
                               rigid_mass.GetDiagonalInertiaAttr().Get(), rtol=1e-5)
    stop = surface.GetPrimAtPath(root + "/Backing/Collision")
    assert stop.HasAPI(UsdPhysics.CollisionAPI)
    excluded = UsdPhysics.FilteredPairsAPI(backing).GetFilteredPairsRel().GetTargets()
    assert excluded == [surface.GetPrimAtPath(shell).GetPath()]
    recess = (widths - np.asarray(stop.GetAttribute("xformOp:scale").Get())) / 2
    rest_offset = stop.GetAttribute("physxCollision:restOffset").Get()
    np.testing.assert_allclose(shell_half_wall + recess - rest_offset, .002, atol=1e-6)
    assert stop.GetAttribute("physxCollision:contactOffset").Get() > rest_offset
    assert UsdGeom.Imageable(stop).ComputeVisibility() == UsdGeom.Tokens.invisible

    attachment = surface.GetPrimAtPath(root + "/EdgeAttachments")
    assert attachment.GetTypeName() == "OmniPhysicsVtxXformAttachment"
    assert [str(p) for p in attachment.GetRelationship("omniphysics:src0").GetTargets()] == [shell + "/SimMesh"]
    assert attachment.GetRelationship("omniphysics:src1").GetTargets() == [backing.GetPath()]
    indices = np.asarray(attachment.GetAttribute("omniphysics:vtxIndicesSrc0").Get())
    edge_coordinates = np.isclose(points, points.min(0)) | np.isclose(points, points.max(0))
    np.testing.assert_array_equal(indices, np.flatnonzero(edge_coordinates.sum(1) >= 2))
    anchors = np.asarray(attachment.GetAttribute("omniphysics:localPositionsSrc1").Get())
    np.testing.assert_allclose(anchors + backing.GetAttribute("xformOp:translate").Get(), points[indices], atol=1e-7)


def test_shell_collision_and_render_share_a_closed_textured_mesh():
    stage = Usd.Stage.Open(str(DEFORMABLE_SCENE))
    box = stage.GetPrimAtPath("/World/Object_point/longbox_a10/Shell")
    mesh, = [UsdGeom.Mesh(p) for p in Usd.PrimRange(box) if p.IsA(UsdGeom.Mesh)]
    assert mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert mesh.GetPurposeAttr().Get() == UsdGeom.Tokens.default_
    points = np.asarray(mesh.GetPointsAttr().Get())
    assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    edges = Counter((a, b) for tri in faces for a, b in zip(tri, np.roll(tri, -1)))
    assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    assert len(points) - len(edges) // 2 + len(faces) == 2
    assert np.allclose(mesh.GetPrim().GetAttribute("omniphysics:restShapePoints").Get(), points)
    texcoords = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    assert texcoords.GetInterpolation() == "faceVarying"
    assert len(texcoords.ComputeFlattened()) == faces.size
    material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
    assert material
    board, _ = UsdShade.MaterialBindingAPI(box).ComputeBoundMaterial("physics")
    assert board.GetPrim().GetAttribute("omniphysics:surfaceBendStiffness").Get() > 0
