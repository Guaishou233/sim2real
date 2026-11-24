"""Regression checks for the absolute, seeded top-grasp trajectory."""

import numpy as np

from simulation_rl_infra.tasks.pick_place.policy import _pad_pose, plan_pick_place


def test_seeded_descent_is_vertical_and_targets_the_sampled_point():
    base = np.array([0.02, 0., 0.18])
    kwargs = dict(initial_action=[0., 42.97, -54.43, 0., 31.51, 0., 87.5],
                  object_position_w=[.32, .145, .2285], goal_position_w=[.32, -.15, .2425],
                  base_position_w=base, base_quat_xyzw=[0., 0., 0., 1.], dt=1 / 60)
    plan = plan_pick_place(seed=0, **kwargs)
    same = plan_pick_place(seed=0, **kwargs)
    other = plan_pick_place(seed=1, **kwargs)
    np.testing.assert_array_equal(plan.actions, same.actions)
    assert not np.allclose(plan.offset_xy_m, other.offset_xy_m)
    assert np.linalg.norm(plan.offset_xy_m) <= .06
    centered = plan_pick_place(seed=1, alignment_radius_m=0., **kwargs)
    np.testing.assert_array_equal(centered.offset_xy_m, [0., 0.])
    descending = plan.actions[np.asarray(plan.phases) == 'descend']
    poses = np.asarray([_pad_pose(np.deg2rad(action[:6])) for action in descending])
    xyz = poses[:, :3, 3] + base
    np.testing.assert_allclose(xyz[:, :2], np.broadcast_to(plan.alignment_point_w[:2], xyz[:, :2].shape),
                               atol=.0006)
    assert np.all(np.diff(xyz[:, 2]) <= 0.)
    np.testing.assert_allclose(xyz[-1], plan.alignment_point_w, atol=.0002)
    np.testing.assert_allclose(poses[:, 2, 2], -1., atol=.001)
    np.testing.assert_allclose(descending[:, -1], 100.)
    np.testing.assert_allclose(plan.actions[np.asarray(plan.phases) == 'transfer', -1], 0.)
    np.testing.assert_allclose(plan.actions[-1, -1], 100.)


def test_box_dimensions_and_yaw_define_grasp_and_carried_clearance():
    from scipy.spatial.transform import Rotation

    from simulation_rl_infra.tasks.pick_place.policy import NOMINAL_QUAT_XYZW, planned_tcp_poses

    height, length, width = (0.098, 0.170, 0.050)
    obj = np.array([.317, .158, .18 + height / 2])
    goal = [.32, -.15, .196 + height / 2]
    yaw = Rotation.from_euler("z", 5, degrees=True)
    box_rot = yaw * Rotation.from_quat(NOMINAL_QUAT_XYZW)
    base = [.02, 0., .18]
    plan = plan_pick_place(
        initial_action=[0., 42.97, -54.43, 0., 31.51, 0., 87.5], object_position_w=obj,
        object_quat_xyzw=box_rot.as_quat(), object_size_xyz_m=[height, length, width], goal_position_w=goal,
        base_position_w=base, base_quat_xyzw=[0, 0, 0, 1], dt=1 / 60, seed=0, alignment_radius_m=0.0,
    )
    np.testing.assert_allclose(plan.alignment_point_w, obj + [0, 0, height / 2 - .0285])
    phases = np.asarray(plan.phases)
    closed = np.flatnonzero(phases == "close")[-1]
    wrist = Rotation.from_quat(plan.tcp_target_quats_xyzw[closed]).as_matrix()
    np.testing.assert_allclose(wrist[:, 0], -box_rot.as_matrix()[:, 2], atol=2e-4)
    np.testing.assert_allclose(wrist[:, 2], [0, 0, -1], atol=2e-4)
    carrying = plan.tcp_targets_w[phases == "transfer"]
    below_pad = height - .0285
    assert min(carrying[:, 2]) - below_pad > .256 + .026
    assert plan.tcp_targets_w.shape == (len(plan.actions), 3)
    assert plan.tcp_target_quats_xyzw.shape == (len(plan.actions), 4)
    for group in np.unique(phases):
        progress = plan.phase_progress[phases == group]
        np.testing.assert_allclose(progress, np.arange(1, len(progress) + 1) / len(progress))
    # A legacy replay needs only its absolute joint commands to recover TCP targets.
    shifted, rotated = planned_tcp_poses(plan.actions, base_position_w=[.18, .03, 0], base_quat_xyzw=yaw.as_quat())
    np.testing.assert_allclose(shifted, yaw.apply(plan.tcp_targets_w - base) + [.18, .03, 0])
    np.testing.assert_allclose(Rotation.from_quat(rotated).as_matrix(),
                               yaw.as_matrix() @ Rotation.from_quat(plan.tcp_target_quats_xyzw).as_matrix())


def test_far_tall_box_keeps_rim_clearance_within_piper_joint_limits():
    from scipy.spatial.transform import Rotation

    from simulation_rl_infra.tasks.pick_place.policy import NOMINAL_QUAT_XYZW

    height = .098
    orientation = Rotation.from_euler("z", 5., degrees=True) * Rotation.from_quat(NOMINAL_QUAT_XYZW)
    plan = plan_pick_place(
        initial_action=[0., 42.97, -54.43, 0., 31.51, 0., 87.5],
        object_position_w=[.332, .163, .18 + height / 2], object_quat_xyzw=orientation.as_quat(),
        object_size_xyz_m=[height, .180, .051], goal_position_w=[.32, -.15, .196 + height / 2],
        base_position_w=[.02, 0., .18], base_quat_xyzw=[0, 0, 0, 1], dt=1 / 60, seed=63,
    )
    carry = plan.tcp_targets_w[np.asarray(plan.phases) == "transfer"]
    np.testing.assert_allclose(carry[:, 2] - (height - .0285) - .256, .016, atol=.001)
