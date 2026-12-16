from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from simulation_rl_infra.data.atom_cameras import VIEWS, complete_mask, visible_mask
from simulation_rl_infra.data.atom_masks import CartonSilhouettes, camera_rays, render_mesh
from simulation_rl_infra.paths import assets_dir
from simulation_rl_infra.tasks.atom_medicines import medicine_catalog


def target_scene():
    stage = Usd.Stage.CreateInMemory()
    target = UsdGeom.Xform.Define(stage, "/Carton").GetPrim()
    panel = UsdGeom.Mesh.Define(stage, "/Carton/Printed_face")
    panel.CreateSubdivisionSchemeAttr("none")
    panel.CreatePointsAttr([(-.5, -.5, 0), (.5, -.5, 0), (-.5, .5, 0)])
    panel.CreateFaceVertexCountsAttr([3])
    panel.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdGeom.Cube.Define(stage, "/Carton/HiddenCollider").MakeInvisible()
    cam = UsdGeom.Camera.Define(stage, "/Camera")
    cam.CreateFocalLengthAttr(10.)
    cam.CreateHorizontalApertureAttr(20.)
    cam.CreateVerticalApertureAttr(20.)
    cam.CreateClippingRangeAttr((.2, 3.))
    return stage, target, cam


def test_visible_instances_are_per_view_and_exclude_neighbors_with_same_path_prefix():
    image = np.array([[0, 2, 3, 4, 5]])
    labels = {"2": "/box/Surface", "3": "/box", "4": "/box_2/Surface", "5": "/shelf"}
    np.testing.assert_array_equal(visible_mask(image, labels, "/box"), [[False, True, True, False, False]])
    assert not visible_mask(image, {}, "/box").any()


def test_complete_mask_retains_independently_verified_rtx_edges_and_rejects_optics_or_pose_misalignment():
    geometry = np.zeros((8, 10), dtype=bool)
    geometry[2:7, 1:5] = True
    visible = np.zeros_like(geometry)
    visible[2:4, 1:6] = True
    result = complete_mask(visible, geometry)
    assert np.all(result[visible]) and np.all(result[geometry])
    assert result.sum() == geometry.sum() + 2 and not result[5, 5]
    visible[3, 8] = True
    with pytest.raises(ValueError, match="1 visible target pixel"):
        complete_mask(visible, geometry)


def test_all_catalog_meshes_include_the_authored_textured_surface_and_exclude_the_hidden_collider():
    population = Usd.StagePopulationMask()
    population.Add("/World/MedicinePool")
    stage = Usd.Stage.OpenMasked(str(assets_dir() / "Sences/AtomMedicineTable.usda"), population)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for medicine in medicine_catalog():
            target = stage.GetPrimAtPath("/World" + medicine.suffix)
            UsdGeom.Imageable(target).MakeVisible()
            points, triangles = render_mesh(target)
            assert len(triangles) > 100 and triangles.max() < len(points)
            # The rounded textured panel edges lie close to the catalog bounds;
            # their vertices retain the printed surfaces rather than eight box corners.
            np.testing.assert_allclose(np.ptp(points, axis=0), medicine.size_m, atol=.001)


def test_target_only_mask_uses_the_printed_triangle_at_current_pose_and_clips_near_and_at_image_edges():
    stage, target, cam = target_scene()
    renderer = CartonSilhouettes(target, {"top": cam.GetPrim()}, 64, 64, "cpu")
    pose = np.array([0., 0., 1., 0., 0., 0., 1.])
    camera = np.zeros(3)
    identity = np.array([0., 0., 0., 1.])
    mask = renderer.mask("top", pose, camera, identity)
    assert mask.any() and mask.dtype == bool and mask[22, 22] and not mask[42, 42]
    assert mask.shape == (64, 64)
    # No occluder or visible pixel enters this projection. The true silhouette
    # survives complete occlusion and clips naturally on each frame boundary.
    for axis, sign in [(0, 1), (0, -1), (1, 1), (1, -1)]:
        shifted = pose.copy()
        shifted[axis] += sign
        partial = renderer.mask("top", shifted, camera, identity)
        assert 0 < partial.sum() < mask.sum()
        assert partial.take(0 if sign < 0 else -1, axis=1 - axis).any()
    for depth in [-2., .19, 3.1]:
        shifted = pose.copy()
        shifted[2] = depth
        assert not renderer.mask("top", shifted, camera, identity).any()
    # Co-moving camera and target undergo the same rigid transform.
    rot = Rotation.from_euler("xyz", [.2, -.1, .6])
    translated = np.array([.3, -.5, .1])
    moved = np.r_[rot.apply(pose[:3]) + translated, rot.as_quat()]
    equivalent = renderer.mask("top", moved, translated, rot.as_quat())
    # Pixel-center hits exactly on the diagonal may round either way.
    assert np.count_nonzero(mask != equivalent) <= 32


def test_actual_wrist_distortion_round_trips_render_pixel_centres_and_keeps_distinct_calibrations():
    stage = Usd.Stage.Open(str(assets_dir() / "robots/atom/atom_robot.usd"))
    corners = []
    for side in ("left", "right"):
        camera = next(p for p in stage.Traverse() if p.GetName() == side + "_wrist_camera")
        rays, (near, far, radial_clip) = camera_rays(camera, 640, 480)
        assert near == pytest.approx(.02) and far == 1000.
        assert radial_clip and np.all(rays[:, :, 2] == 1.)
        prefix = "omni:lensdistortion:opencvPinhole:"
        attr = lambda name: camera.GetAttribute(prefix + name).Get()
        intrinsics = np.array([[attr("fx"), 0., attr("cx")], [0., attr("fy"), attr("cy")], [0., 0., 1.]])
        coefficients = np.array([attr(key) for key in ("k1", "k2", "p1", "p2", "k3")])
        points = rays[[0, 125, 479], [0, 432, 639]].astype(float)
        pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), intrinsics, coefficients)
        np.testing.assert_allclose(pixels[:, 0], [[.5, .5], [432.5, 125.5], [639.5, 479.5]], atol=.0001)
        corners.append(rays[0, 0])
    assert not np.allclose(*corners)


def test_optics_rejects_exposure_interval_instantaneous_geometry_cannot_reproduce():
    stage, _, cam = target_scene()
    cam.GetShutterCloseAttr().Set(.5)
    with pytest.raises(ValueError, match="instantaneous"):
        camera_rays(cam.GetPrim(), 64, 64)


def test_native_wrist_near_clip_uses_ray_distance_at_oblique_image_edges():
    asset = Usd.Stage.Open(str(assets_dir() / "robots/atom/atom_robot.usd"))
    camera = next(p for p in asset.Traverse() if p.GetName() == "right_wrist_camera")
    stage, target, _ = target_scene()
    renderer = CartonSilhouettes(target, {"right_wrist": camera}, 64, 48, "cpu")
    # The target plane is axially nearer than the 2 cm clip. Off-axis rays
    # intersect it beyond 2 cm, as they do on the right D405 housing in RTX.
    mask = renderer.mask("right_wrist", np.array([0., 0., .018, 0., 0., 0., 1.]), np.zeros(3), [0., 0., 0., 1.])
    assert not mask[20, 26] and mask[3, 2]


def test_visible_and_amodal_capture_share_each_render_for_all_views_even_with_fully_occluded_target(monkeypatch):
    from contextlib import nullcontext

    import torch
    from simulation_rl_infra.data import atom_cameras

    target = "/World/env0/Carton"
    products = {}
    for index, view in enumerate(VIEWS):
        ids = torch.zeros((1, 6, 8, 1), dtype=torch.int32)
        if index == 0:
            ids[0, 2, 3, 0] = 17
        image = torch.arange(6 * 8 * 3, dtype=torch.uint8).reshape(1, 6, 8, 3)
        data = SimpleNamespace(output={"rgb": image, atom_cameras.INSTANCE_IDS: ids}, pos_w=torch.zeros(1, 3),
                               quat_w_ros=torch.tensor([[0., 0., 0., 1.]]),
                               info={atom_cameras.INSTANCE_IDS: {"idToLabels": {"17": target + "/Printed_side"}}})
        products[view] = SimpleNamespace(data=data, update=lambda *args, **kwargs: None)
    calls = Counter()
    runtime = SimpleNamespace(scene=products, scene_root="/World/env0", camera_capture=nullcontext,
                              sim=SimpleNamespace(render=lambda: calls.update(["render"])),
                              bodies=SimpleNamespace(pose=lambda _: torch.tensor([[0., 0., 1., 0., 0., 0., 1.]])))
    env = SimpleNamespace(runtime=runtime, object_paths=["/Carton"], target=0)
    full = np.ones((6, 8), dtype=bool)
    monkeypatch.setattr(atom_cameras, "_target_renderer", lambda *_: SimpleNamespace(mask=lambda *_: full.copy()))
    for first in (True, False):
        images, masks = atom_cameras.capture_views(env, first_frame=first)
        assert tuple(images) == tuple(masks) == VIEWS
        assert masks["top"]["visible"].sum() == 1
        for wrist in VIEWS[1:]:
            assert not masks[wrist]["visible"].any() and masks[wrist]["amodal"].all()
    assert calls["render"] == 2


def test_sdg_cameras_use_the_native_optical_frame_and_matched_intrinsics():
    import json
    from simulation_rl_infra.data.atom_cameras import apply_reference_optics

    assets = assets_dir() / "robots/atom"
    stage = Usd.Stage.Open(str(assets / "atom_tabletop.usda"))
    stage.SetEditTarget(stage.GetSessionLayer())
    calibration = json.loads((assets / "effective_cameras.json").read_text())["cameras"]
    assert set(VIEWS) == {"top", *calibration} and len(calibration) == 3
    for name, spec in calibration.items():
        prim, = [p for p in stage.Traverse() if p.GetName() == name + "_camera"]
        apply_reference_optics(prim, spec)
        cam = UsdGeom.Camera(prim)
        assert list(cam.GetClippingRangeAttr().Get()) == pytest.approx([.05, 100.])
        assert cam.GetFocalLengthAttr().Get() == 20.
        assert cam.GetHorizontalApertureAttr().Get() == pytest.approx(20 * 640 / spec["intrinsics"]["fx"])
        assert cam.GetVerticalApertureAttr().Get() == pytest.approx(20 * 480 / spec["intrinsics"]["fy"])
        prefix = "omni:lensdistortion:opencvPinhole:"
        assert tuple(prim.GetAttribute(prefix + "imageSize").Get()) == (640, 480)
        for key, value in spec["intrinsics"].items():
            assert prim.GetAttribute(prefix + key).Get() == pytest.approx(value)
        coeff = [prim.GetAttribute(prefix + k).Get() for k in ("k1", "k2", "p1", "p2", "k3")]
        assert coeff == pytest.approx(spec["lens_distortion"]["coefficients"])
        with pytest.raises(ValueError, match="Camera mount"):
            apply_reference_optics(prim, {**spec, "optical_extrinsic": {
                **spec["optical_extrinsic"], "T_parent_cv": np.eye(4)}})
