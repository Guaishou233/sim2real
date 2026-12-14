import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simulation_rl_infra.tasks.lemo_reach import StableHold


def test_pose_sign_flip_during_five_second_contact():
    hold = StableHold(1 / 120)
    pose = np.array([0., 0., .15, 0., 0., 0., 1.])
    for _ in range(600):
        pose[3:] *= -1
        hold.update(pose, .1, [1., 1.])
    assert hold.seconds < 5.
    hold.update(pose, .1, [1., 1.])
    assert hold.seconds == pytest.approx(5.)


@pytest.mark.parametrize("interruption", ["finger", "height", "drift", "rotation"])
def test_interrupted_hold_starts_over(interruption):
    hold = StableHold(.01)
    pose = np.array([0., 0., .15, 0., 0., 0., 1.])
    for _ in range(170):
        hold.update(pose, .1, [1., 1.])
    assert hold.seconds > 1.
    if interruption == "drift":
        pose[0] += .005
    if interruption == "rotation":
        pose[3:] = Rotation.from_euler("x", 6., degrees=True).as_quat()
    hold.update(pose, .04 if interruption == "height" else .1,
                [1., 0.] if interruption == "finger" else [1., 1.])
    assert hold.seconds == 0.


def test_workspace_projection_clips_to_surface_and_distinguishes_arm_overlap():
    from simulation_rl_infra.tasks.lemo_tabletop import Tabletop

    # A triangular tabletop. Its bounding rectangle includes the unsupported corner (1.5, 1.5).
    top = Tabletop(.3, np.array([[[0., 0.], [2., 0.], [0., 2.]]]))
    left = np.array([[.2, .2, .8], [.2, .2, 1.2], [.7, .2, .8], [1.5, 1.5, .4], [.2, .7, .1]])
    right = np.array([[.7, .2, .6], [.2, .7, .7]])
    corners, masks = top.project([left, right], pitch=.1)
    centers = corners.mean(axis=1)
    assert len(masks) == 3
    assert np.allclose(np.ptp(corners[:, :, :2], axis=1), .1)
    assert list(masks[np.lexsort((centers[:, 1], centers[:, 0]))]) == [1, 2, 3]
    assert np.allclose(corners[:, :, 2], top.height + .0002)
    assert top.contains(corners[:, :, :2].reshape(-1, 2)).all()


def test_cube_clearance_uses_lowest_rotated_corner():
    from simulation_rl_infra.tasks.lemo_tabletop import cube_bottom_height

    quat = Rotation.from_euler("x", [[0.], [45.]], degrees=True).as_quat()
    poses = np.column_stack([np.tile([0., 0., .1], (2, 1)), quat])
    assert cube_bottom_height(poses, [.04, .04]) == pytest.approx([.08, .1 - .02 * np.sqrt(2)])


def test_rectangular_medicine_clearance_uses_the_rotated_local_dimensions():
    from simulation_rl_infra.tasks.lemo_tabletop import cube_bottom_height

    quats = Rotation.from_euler("y", [[0.], [90.]], degrees=True).as_quat()
    poses = np.column_stack([np.tile([0., 0., .10], (2, 1)), quats])
    sizes = [[.12, .07, .04], [.12, .07, .04]]
    assert cube_bottom_height(poses, sizes) == pytest.approx([.08, .04])


def test_table_height_follows_the_work_surface_under_marker_instead_of_raised_rim():
    from pxr import Gf, Usd, UsdGeom
    from simulation_rl_infra.tasks.lemo_tabletop import Tabletop

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Table")
    mesh.AddTranslateOp().Set(Gf.Vec3d(1., 2., .5))
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0),
                           (1, 0, .02), (1.1, 0, .02), (1, 1, .02)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5])
    table = Tabletop.from_mesh(mesh.GetPrim(), np.array([1.2, 2.2, .55]))
    assert table.height == pytest.approx(.5)
    assert table.contains([[1.2, 2.2], [2.01, 2.1]]).tolist() == [True, False]


@pytest.mark.parametrize("handedness,scale_x", [("rightHanded", 1.), ("leftHanded", -1.)])
def test_markerless_table_selects_largest_upward_surface(handedness, scale_x):
    from pxr import Gf, Usd, UsdGeom
    from simulation_rl_infra.tasks.lemo_tabletop import Tabletop

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Table")
    mesh.AddTranslateOp().Set(Gf.Vec3d(1., 2., .5))
    mesh.AddScaleOp().Set(Gf.Vec3f(scale_x, 1., 1.))
    mesh.CreateOrientationAttr(handedness)
    # The underside is wider than the top. The small lip sits above the top.
    faces = np.array([[(0, 0, -.1), (0, 3, -.1), (3, 0, -.1)],
                      [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                      [(1, 0, .02), (1.1, 0, .02), (1, 1, .02)]])
    mesh.CreatePointsAttr(faces.reshape(-1, 3).tolist())
    indices = np.arange(9).reshape(-1, 3)
    if handedness == "leftHanded":
        indices = indices[:, ::-1]
    mesh.CreateFaceVertexCountsAttr([3, 3, 3])
    mesh.CreateFaceVertexIndicesAttr(indices.ravel().tolist())
    table = Tabletop.from_mesh(mesh.GetPrim())
    assert table.height == pytest.approx(.5)
    assert table.contains([[1. + scale_x * .2, 2.2], [1. + scale_x * 1.02, 2.1]]).tolist() == [True, False]
