from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.spawn_conveyor_item import MARKER, SCENE, spawn_item
from simulation_rl_infra.tasks.box_flip.score import scene_box_paths

BOXES = {"box_18": ((.10, .18, .12), .05), "box_21": ((.11, .21, .14), .06),
         "box_25_5": ((.15, .255, .185), .10)}


def test_top_pinch_friction_comparison_uses_the_bound_bag_material():
    experiments = SCENE.parent / "experiments"
    for name, friction in (("MailerTopPinch", .7), ("MailerTopPinchLowFriction", .5)):
        stage = Usd.Stage.Open(str(experiments / f"{name}.usda"))
        parcel = stage.GetPrimAtPath(MARKER + "/Parcel")
        assert parcel.GetVariantSet("item").GetVariantSelection() == "mailer_green"
        body = parcel.GetChild("Generate_a_SimReady")
        assert body.GetAttribute("omniphysics:mass").Get() == pytest.approx(.05)
        material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
        assert material.GetPrim().GetAttribute("omniphysics:dynamicFriction").Get() == pytest.approx(friction)


def test_film_fold_scene_uses_a_separate_skin_and_free_insert():
    scene = SCENE.parent / "experiments/MailerFilmFold.usda"
    stage = Usd.Stage.Open(str(scene))
    assert not stage.GetCompositionErrors()
    parcel = stage.GetPrimAtPath(MARKER + "/Parcel")
    assert parcel.GetVariantSet("item").GetVariantSelection() == "green_film"
    skin = parcel.GetChild("Generate_a_SimReady")
    insert = parcel.GetChild("Contents")
    assert skin.GetChild("CollisionMesh").IsA(UsdGeom.Mesh)
    assert insert.GetChild("CollisionMesh").IsA(UsdGeom.TetMesh)
    assert skin.GetAttribute("omniphysics:mass").Get() == pytest.approx(.015)
    assert insert.GetAttribute("omniphysics:mass").Get() == pytest.approx(.035)
    assert scene_box_paths("/World", scene) == (str(skin.GetPath()),)
    assert not insert.GetRelationship("simrl:parcelOwner")
    assert not any(p.IsA(UsdPhysics.Joint) or "Attachment" in p.GetTypeName() for p in Usd.PrimRange(parcel))
    material, _ = UsdShade.MaterialBindingAPI(skin).ComputeBoundMaterial("physics")
    assert material.GetPrim().GetAttribute("omniphysics:dynamicFriction").Get() == pytest.approx(.75)
    shader = UsdShade.Shader.Get(stage, parcel.GetPath().AppendPath("Looks/Material_001/Shader"))
    texture = Path(shader.GetInput("diffuse_texture").Get().resolvedPath)
    assert texture.is_file() and texture.name == "green_mailer_albedo.jpg"


@pytest.mark.parametrize("item", [*BOXES, "mailer_white", "mailer_green"])
def test_single_item_geometry_material_mass_and_spawn(tmp_path, item):
    output = tmp_path / "trial.usda"
    assert spawn_item(output, item=item) == item
    stage = Usd.Stage.Open(str(output))
    assert not stage.GetCompositionErrors()
    path, = scene_box_paths("/World", output)
    body = stage.GetPrimAtPath(path)
    marker = stage.GetPrimAtPath(MARKER)
    parcel, = marker.GetChildren()
    assert parcel.GetVariantSet("item").GetVariantSelection() == item
    cache = UsdGeom.XformCache()
    assert np.allclose(cache.GetLocalToWorldTransform(body).ExtractTranslation(),
                       cache.GetLocalToWorldTransform(marker).ExtractTranslation())
    if item in BOXES:
        dims, mass = BOXES[item]
        assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == pytest.approx(mass)
        assert tuple(np.ptp(UsdGeom.Mesh(body).GetPointsAttr().Get(), axis=0)) == pytest.approx(dims)
        bounds = UsdGeom.BBoxCache(0, ["guide"]).ComputeRelativeBound(body.GetChild("Collision"), body)
        assert tuple(bounds.ComputeAlignedRange().GetSize()) == pytest.approx(dims)
    else:
        assert body.GetAttribute("omniphysics:mass").Get() == pytest.approx(.05)
        physics_material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
        for attr in ("omniphysics:dynamicFriction", "omniphysics:staticFriction"):
            assert physics_material.GetPrim().GetAttribute(attr).Get() == pytest.approx(.7)
        assert body.GetAttribute("physxDeformableBody:autoDeformableBodyEnabled").Get() is False
        mesh = body.GetChild("Visuals").GetChildren()[0]
        mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        shader, _, _ = mat.ComputeSurfaceSource("mdl")
        texture = Path(shader.GetInput("diffuse_texture").Get().resolvedPath)
        assert texture.is_file()
        assert texture.name == ("green_mailer_albedo.jpg" if item == "mailer_green" else "material_001_base_color.png")
        sim = UsdGeom.TetMesh(body.GetChild("SimulationMesh"))
        nodes = np.asarray(sim.GetPointsAttr().Get())
        tets = np.asarray(sim.GetTetVertexIndicesAttr().Get())
        np.testing.assert_array_equal(sim.GetPrim().GetAttribute("omniphysics:restShapePoints").Get(), nodes)
        np.testing.assert_array_equal(sim.GetPrim().GetAttribute("omniphysics:restTetVtxIndices").Get(), tets)
        # Measure the baked elements at the spawned parcel scale; automatic cooking is disabled.
        linear = np.asarray(cache.GetLocalToWorldTransform(sim.GetPrim()))[:3, :3]
        vertices = (nodes @ linear)[tets]
        volumes_cm3 = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) * (1e6 / 6)
        assert len(tets) == 360 and np.allclose(volumes_cm3, 8.98, atol=.01)
        hit = body.GetChild("CollisionMesh")
        collision = UsdGeom.TetMesh(hit)
        exterior = np.asarray(collision.GetSurfaceFaceVertexIndicesAttr().Get())
        assert exterior.shape == (6008, 3)
        assert not UsdGeom.TetMesh.FindInvertedElements(collision, Usd.TimeCode.Default())
        faces = np.asarray(hit.GetAttribute("simrl:labelTriangles").Get())
        assert faces.shape == (160, 3)
        assert set(map(tuple, np.sort(faces, axis=1))) <= set(map(tuple, np.sort(exterior, axis=1)))
        patch = np.asarray(collision.GetPointsAttr().Get())[faces]
        assert np.all(np.cross(patch[:, 1] - patch[:, 0], patch[:, 2] - patch[:, 0])[:, 1] > 0)


def test_sampling_is_repeatable_and_leaves_shared_layer_untouched(tmp_path):
    a = spawn_item(tmp_path / "a.usda", seed=9)
    b = spawn_item(tmp_path / "b.usda", seed=9)
    assert a == b
    stage = Usd.Stage.Open(str(SCENE))
    assert stage.GetPrimAtPath(MARKER + "/Parcel").GetVariantSet("item").GetVariantSelection() == "box_18"
    with pytest.raises(ValueError, match="Unknown item"):
        spawn_item(tmp_path / "typo.usda", item="greenn")
    assert not (tmp_path / "typo.usda").exists()


@pytest.mark.parametrize("item", [*BOXES, "mailer_white", "mailer_green"])
def test_randomized_release_pose_fits_infeed_and_replays(tmp_path, item):
    from simulation_rl_infra.envs.scene import prepare_conveyors

    scene = SCENE.with_name("ConveyorBeltAZ1.usda")
    warehouse = Usd.Stage.Open(str(scene))
    warehouse.SetEditTarget(warehouse.GetSessionLayer())
    marker = UsdGeom.Xformable(warehouse.GetPrimAtPath(MARKER)).ComputeLocalToWorldTransform(0)
    anchor = marker.ExtractTranslation()
    # Measure against the actual oriented collision plate under the original marker.
    for belt in prepare_conveyors(warehouse, "/World"):
        plate = UsdGeom.Cube(warehouse.GetPrimAtPath(belt.proxy_path))
        to_plate = plate.ComputeLocalToWorldTransform(0).GetInverse()
        half = plate.GetSizeAttr().Get() / 2
        if max(abs(v) for v in to_plate.Transform(anchor)[:2]) < half:
            break
    else:
        pytest.fail("The parcel marker is outside the infeed")

    poses = []
    for i, seed in enumerate((9, 10, 9)):
        output = tmp_path / f"trial_{i}.usda"
        assert spawn_item(output, item=item, seed=seed, scene=scene, random_pose=True) == item
        trial = Usd.Stage.Open(str(output))
        parcel = trial.GetPrimAtPath(MARKER + "/Parcel")
        pose = UsdGeom.Xformable(parcel).ComputeLocalToWorldTransform(0)
        dx, dy, dz = pose.ExtractTranslation() - anchor
        assert 0 < abs(dx) <= .05 and 0 < abs(dy) <= .05 and dz == pytest.approx(0)
        if item not in BOXES:
            assert abs(pose.TransformDir(Gf.Vec3d.YAxis())[2]) == pytest.approx(1)
        bbox = UsdGeom.BBoxCache(0, ["default", "guide", "render", "proxy"]).ComputeWorldBound(parcel)
        for j in range(8):
            corner = bbox.GetMatrix().Transform(bbox.GetRange().GetCorner(j))
            x, y, z = to_plate.Transform(corner)
            assert max(abs(x), abs(y)) < half and z > half
        poses.append(np.asarray(pose))
    assert np.array_equal(poses[0], poses[2])
    assert not np.allclose(poses[0][:3, :3], poses[1][:3, :3])
    assert not np.allclose(poses[0][3, :2], poses[1][3, :2])


@pytest.mark.parametrize("scene", ["ConveyorBeltAZ1.usda", "VideoLabAZ1.usda"])
def test_medium_carton_line_uses_marker_world_height_and_rotated_collision_plate(tmp_path, scene):
    from itertools import product
    from types import SimpleNamespace

    from simulation_rl_infra.envs.scene import prepare_conveyors
    from simulation_rl_infra.tasks.box_flip.label_trial import _collision_bounds, _infeed_plate, line_placement

    output = tmp_path / "medium.usda"
    spawn_item(output, item="box_21", scene=SCENE.with_name(scene))
    stage = Usd.Stage.Open(str(output))
    stage.SetEditTarget(stage.GetSessionLayer())
    runtime = SimpleNamespace(sim=SimpleNamespace(stage=stage), conveyor_surfaces=prepare_conveyors(stage, "/World"))
    point = stage.GetPrimAtPath(MARKER)
    if scene == "VideoLabAZ1.usda":
        target, = point.GetRelationship("simrl:lineTrialPoint").GetForwardedTargets()
        point = stage.GetPrimAtPath(target)
    marker = np.asarray(UsdGeom.Xformable(point).ComputeLocalToWorldTransform(0).ExtractTranslation())
    plate = _infeed_plate(runtime, marker)
    surface, origin, axes, plate_half, _ = plate
    cache = UsdGeom.BBoxCache(0, ["guide", "proxy"], False, True)
    low, high = _collision_bounds(stage.GetPrimAtPath(MARKER + "/Parcel"), cache)
    half_size = (high - low) / 2
    corners = np.array(list(product((-1, 1), repeat=3))) * half_size
    flow = np.asarray(surface.velocity) / np.linalg.norm(surface.velocity)
    across = np.cross([0, 0, 1], flow)
    # The two USD markers have different lateral offsets. Exercise the same two physical
    # edge positions on each belt, plus the unshifted marker.
    middle = (origin - marker[:2]) @ across[:2]
    offsets = (middle - .405, 0, middle + .405)
    for heading, face, offset in product((-1, 1), ("+Z", "-Z", "+X", "-X"), offsets):
        trial = dict(offset_m=offset, top_face=face, heading_sign=heading)
        center, rot, meta = line_placement(trial, plate, half_size, marker)
        assert center == pytest.approx(marker + offset * across)
        assert rot.apply([0, 1, 0]) == pytest.approx(heading * flow)
        top = np.eye(3)["XYZ".index(face[1])] * (1 if face[0] == "+" else -1)
        assert rot.apply(top) == pytest.approx([0, 0, 1])
        points = center + rot.apply(corners)
        clearance = (plate_half - np.abs((points[:, :2] - origin) @ axes.T)).min()
        assert meta["edge_clearance_m"] == pytest.approx(clearance)
        assert meta["release_bottom_gap_m"] == pytest.approx(points[:, 2].min() - surface.top_z)
        assert min(clearance, meta["release_bottom_gap_m"]) > 0
        assert meta["box_size_local_xyz_m"] == pytest.approx((.11, .21, .14))
        assert meta["offset_m"] == offset and meta["top_face"] == face and meta["heading_sign"] == heading
    for invalid in [dict(trial, offset_m=2.), dict(trial, top_face="+Y"), dict(trial, heading_sign=0)]:
        with pytest.raises(ValueError):
            line_placement(invalid, plate, half_size, marker)
