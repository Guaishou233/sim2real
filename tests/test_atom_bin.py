from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import warp as wp
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from simulation_rl_infra.paths import assets_dir
from simulation_rl_infra.tasks.atom_bin import MedicineBin
from simulation_rl_infra.tasks.lemo_tabletop import SQUARE_CORNERS, Tabletop


@pytest.fixture
def bin_scene():
    wp.init()
    scene = assets_dir() / "Sences/AtomMedicineTable.usda"
    stage = Usd.Stage.OpenMasked(str(scene), Usd.StagePopulationMask(["/World/WhiteBin"]))
    assert not stage.GetCompositionErrors()
    parked = torch.tensor([[7., 5., 0., 0., 0., 0., 1.]]).repeat(2, 1)
    view = Mock(prim_paths=["/World/WhiteBin/Walls", "/World/WhiteBin/Floor"])
    view.get_transforms.return_value = wp.from_torch(parked)
    runtime = SimpleNamespace(scene_root="/World", sim=SimpleNamespace(stage=stage),
                              physics_sim_view=Mock(create_rigid_body_view=Mock(return_value=view)))
    return stage, MedicineBin(runtime), view


def test_floor_filter_excludes_four_kinematic_walls(bin_scene):
    stage, bin_, _ = bin_scene
    for path, expected_panels in ((bin_.floor_path, 1), (bin_.walls_path, 4)):
        body = stage.GetPrimAtPath(path)
        assert UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()
        assert len(body.GetChildren()) == expected_panels
        for panel in body.GetChildren():
            assert panel.HasAPI(UsdPhysics.CollisionAPI)
            assert tuple(panel.GetAttribute("primvars:displayColor").Get()[0]) == pytest.approx((.94,) * 3)
    np.testing.assert_allclose(bin_.outer_xy, [.24, .24])
    np.testing.assert_allclose(bin_.inner_xy, [.228, .228])
    assert bin_.rim_height == pytest.approx(.032)
    assert bin_.floor_thickness == pytest.approx(.008)


def test_reset_moves_physical_shapes_together_and_can_park_them(bin_scene):
    _, bin_, view = bin_scene
    for moved, expected in ((lambda: bin_.place([-.37, .24], .758), [-.37, .24, .758]),
                            (bin_.park, [7., 5., 0.])):
        moved()
        poses, indices = view.set_transforms.call_args.args
        np.testing.assert_allclose(poses.numpy(), [[*expected, 0., 0., 0., 1.]] * 2)
        np.testing.assert_array_equal(indices.numpy(), [0, 1])


def test_bin_checks_the_whole_oriented_package(bin_scene):
    _, bin_, _ = bin_scene
    center = np.array([.6, -.3])
    # A long tilted carton whose high corner overhangs the rim.
    size = [.14, .06, .05]
    pose = np.r_[center + [.049, 0], .2, Rotation.from_euler("y", 15, degrees=True).as_quat()]
    assert not bin_.contains(center, pose, size)
    pose[:2] = center + [.03, 0]
    assert bin_.contains(center, pose, size)
    assert not bin_.clear_of(center, pose, size)
    pose[0] += .25
    assert bin_.clear_of(center, pose, size)


def test_bin_proposals_are_on_the_requested_side_and_clear_of_starting_cartons(bin_scene):
    _, bin_, _ = bin_scene
    corners = np.array([[1., 2.], [2., 2.], [2., 3.], [1., 3.]])
    surface = Tabletop(.8, corners[[[0, 1, 2], [0, 2, 3]]])
    centers = np.array([[x, y] for x in np.arange(1.05, 2., .1) for y in np.arange(2.05, 3., .1)])
    tiles = np.pad(centers[:, None, :] + SQUARE_CORNERS * .045, ((0, 0), (0, 0), (0, 1)))
    proj = tiles, np.where(centers[:, 0] >= 1.5, 1, 2)
    poses = [[1.7, 2.55, .83, 0., 0., 0., 1.]]
    sizes = [[.14, .07, .06]]
    for side in (0, 1):
        samples = list(bin_.candidates(np.random.default_rng(9), surface, proj, side, poses, sizes))
        assert len(samples) >= 10
        for xy in samples:
            assert (xy[0] > 1.5) == (side == 0)
            assert surface.contains(xy + SQUARE_CORNERS * bin_.outer_xy / 2).all()
            assert bin_.clear_of(xy, poses[0], sizes[0])
