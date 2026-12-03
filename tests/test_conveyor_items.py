from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.spawn_conveyor_item import MARKER, SCENE, spawn_item
from simulation_rl_infra.tasks.box_flip.score import scene_box_paths

BOXES = {"box_18": ((.10, .18, .12), .05), "box_21": ((.11, .21, .14), .06),
         "box_25_5": ((.15, .255, .185), .10)}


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
        assert body.GetAttribute("physxDeformableBody:autoDeformableBodyEnabled").Get() is False
        mesh = body.GetChild("Visuals").GetChildren()[0]
        mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        shader, _, _ = mat.ComputeSurfaceSource("mdl")
        texture = Path(shader.GetInput("diffuse_texture").Get().resolvedPath)
        assert texture.is_file()
        assert texture.name == ("green_mailer_albedo.jpg" if item == "mailer_green" else "material_001_base_color.png")
        sim = UsdGeom.TetMesh(body.GetChild("SimulationMesh"))
        assert len(sim.GetTetVertexIndicesAttr().Get()) > 0
        hit = body.GetChild("CollisionMesh")
        faces = np.asarray(hit.GetAttribute("simrl:labelTriangles").Get())
        patch = np.asarray(UsdGeom.TetMesh(hit).GetPointsAttr().Get())[faces]
        assert len(patch) > 0 and np.all(np.cross(patch[:, 1] - patch[:, 0], patch[:, 2] - patch[:, 0])[:, 1] > 0)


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
