"""ATOM motion and first-contact regressions without launching Isaac Sim."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simulation_rl_infra.envs import atom_medicine_env
from simulation_rl_infra.envs.atom_medicine_env import AtomMedicineEnv
from simulation_rl_infra.tasks import atom_transfer
from simulation_rl_infra.tasks.atom_clearance import arm_boxes, checked_gap, static_boxes
from simulation_rl_infra.tasks.atom_motion import ARM, LIMITS, linear_grasps, trajectory
from simulation_rl_infra.tasks.atom_reach import AtomReachArm

DT = 1 / 120
SLICES = [slice(0, 8), slice(8, 16)]


def pose(x=0., y=0., z=.15):
    return np.array([x, y, z, 0., 0., 0., 1.])


def state():
    return np.r_[np.zeros(7), 100., np.zeros(7), 100.]


def test_cruise_through_knots_stop_at_hold_and_preserve_grip():
    initial = state()
    initial[7] = 55.
    frames = []
    for i in range(1, 7):
        q = initial.copy()
        q[0] = 6. * i
        q[8] = min(i, 3) * 5.
        frames.append(("transfer", q, .6))
    frames.append(("transfer", q, .35))
    frames.append(("verify_place", q, .25))
    result = trajectory(initial, frames, DT)
    commands = np.vstack([x for _, x in result])
    assert len(commands) == 6*72 + 42 + 30
    assert np.all(np.diff(commands[:, 0]) >= -1.e-9)
    assert np.all(commands[:, 7] == 55.)
    assert np.all(commands[-72:] == q)
    assert np.all(commands[-150:, 8] == 15.)
    # No near-zero speed at any of the five internal arm waypoints.
    speed = np.gradient(commands[:, 0], DT)
    for angle in np.arange(6., 36., 6.):
        assert speed[np.argmin(np.abs(commands[:, 0]-angle))] > 6.
    assert np.all(commands[-72:] == commands[-1])
    assert result[-31][0] == "transfer" and result[-30][0] == "verify_place"


def test_limit_retime_and_collision_screen_use_same_curve():
    start = state()
    q = start.copy()
    q[0] = 80.
    mid = (start + q) / 2
    mid[1] = 18.
    frames = [("approach", mid, .08), ("approach", q, .08)]
    full = trajectory(start, frames, DT)
    checked = trajectory(start, frames, DT, screen=True)
    assert len(full) > .16 / DT
    commands = np.vstack([start, *(x for _, x in full)])
    np.testing.assert_array_equal(commands[1:], np.stack([x for _, x in checked]))
    np.testing.assert_array_equal(commands[-1], q)
    v = np.pad(commands[:, ARM], ((2, 2), (0, 0)), mode="edge")
    for limit in LIMITS:
        v = np.diff(v, axis=0) / DT
        assert np.abs(v).max() <= limit * 1.0001


@pytest.mark.parametrize("side", ["left", "right"])
def test_local_palm_jacobian_and_cartesian_refinement(side):
    model = arm_boxes(side)
    q = np.array([[.02, -.06, -.1, .1, -.15, .1, .03]])
    tf, jac = model.palm_jacobian(q)
    fk = model.world_boxes(np.c_[np.rad2deg(q), 100.], np.zeros(3), Rotation.identity())[1]
    np.testing.assert_allclose(fk, tf, atol=1.e-9)
    step = 1.e-6
    moved = model.palm_jacobian(q + np.eye(7)*step)[0]
    np.testing.assert_allclose((moved[:, :3, 3] - tf[0, :3, 3])/step, jac[0, :3].T, atol=1.e-6)
    spin = Rotation.from_matrix(moved[:, :3, :3] @ tf[0, :3, :3].T).as_rotvec()
    np.testing.assert_allclose(spin/step, jac[0, 3:].T, atol=1.e-6)
    arm = object.__new__(AtomReachArm)
    arm.side, arm.lower, arm.upper = side, np.full(7, -2.), np.full(7, 2.)
    arm.base_position, arm.rotation, arm.pad = np.zeros(3), Rotation.identity(), np.array([.064, -.015, .113])
    x, y = state(), state()
    index = int(side == "right")
    x[SLICES[index]][:7] = np.rad2deg(q[0])
    y[:] = x
    y[8*index + 3] += 12.
    knots = linear_grasps([arm, arm], SLICES, x, [("descend", y, .9)], index, index)
    assert knots and len(knots) > 3
    commands = np.vstack([x, *(u for _, u, _ in knots)])
    pm = model.world_boxes(commands[:, SLICES[index]], np.zeros(3), Rotation.identity())[1]
    pads = pm[:, :3, 3] + pm[:, :3, :3] @ arm.pad
    np.testing.assert_allclose(pads, np.linspace(pads[0], pads[-1], len(pads)), atol=.0015)
    assert sum(d for _, _, d in knots) == pytest.approx(.9)
    y[index*8+3] += 75.
    assert linear_grasps([arm, arm], SLICES, x, [("descend", y, .9)], index, index) is None


def test_swept_thumb_requires_raised_approach_even_when_endpoints_clear():
    # Regression layout: ATOM V1 left thumb crosses a 32 mm high package.
    rt = Rotation.from_matrix([[0., 1., 0.], [-.999985, 0., -.00545], [-.00545, 0., .999985]])
    arm = SimpleNamespace(side="left", rotation=rt, base_position=np.array([-.07150, .86656, .33428]))
    target = np.r_[.42478, .61779, .1441, 0., 0., .9968, .0801]
    size = np.array([.105, .057, .032])
    initial = state()
    end = initial.copy()
    end[:7] = [50.49, 42.37, 52.07, -6.59, -51.22, 27.26, -37.12]
    frames = [("approach", end, 1.8)]
    model = arm_boxes("left")
    def gap(commands):
        boxes = model.world_boxes(commands[:, :8], arm.base_position, rt)[0]
        item = static_boxes([(target[:3], Rotation.from_quat(target[3:]).as_matrix(), size)], len(commands))
        return checked_gap(boxes, item, model.hulls, threshold=.006)
    assert gap(np.stack([initial, end])) >= .006
    assert gap(np.linspace(initial, end, 161)) < .006
    clear = atom_transfer._clear_pick_approach(arm, SLICES[0], initial, frames, target, size)
    assert len(clear) == 2
    q = np.vstack([x for _, x in trajectory(initial, clear, DT)])
    assert gap(q) >= .006
    np.testing.assert_allclose(q[-1], end)


@pytest.mark.parametrize("phase,shift,force", [("approach", 0., .02), ("descend", .009, 0.), ("settle", .010, 0.)])
def test_retry_only_once_and_before_closing(monkeypatch, phase, shift, force):
    env = object.__new__(AtomMedicineEnv)
    env.target, env.tick, env.dt, env.pick_retry = 0, 0, DT, False
    env.measured_transfer, env.arms, env.arm_slices = {}, [], SLICES
    env.pick_reference, env.place_pose = pose(), pose(.20)
    env.plan = SimpleNamespace(donor=0)
    env.dimensions = [np.array([.10, .06, .04])]
    env.phases = [(phase, state()), ("close", state())]
    env._placement_constraints = lambda: {}
    obs = {"joint_state": [state()], "medicine_poses": [pose(shift)]}
    retreat = Mock(return_value=[("pickup_retreat", state(), .2), ("pickup_recheck", state(), .3)])
    monkeypatch.setattr(atom_medicine_env, "pickup_retreat", retreat)
    assert env._guard_pickup(phase, obs, [force, 0.]) is None
    assert env.pick_retry and env.measured_transfer["pickup_retry"]["step"] == 1
    assert env.phases[1][0] == "pickup_retreat" and env.phases[-1][0] == "pickup_recheck"
    assert env._guard_pickup(phase, obs, [force, 0.]) == "pickup_disturbed_again"
    assert retreat.call_count == 1


def test_elbow_at_limit_does_not_overshoot_between_valid_knots():
    from simulation_rl_infra.tasks.atom_motion import joint_bounds
    from scipy.interpolate import CubicSpline

    elbow_min = joint_bounds()[0, 3]
    points = np.tile(state(), (5, 1))
    points[:, 0] = [0., 15., 30., 45., 60.]
    points[:, 3] = elbow_min + np.array([13., 4., .08, .12, 5.])
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    raw = CubicSpline(s, points, bc_type="natural")(np.linspace(0., s[-1], 401))
    assert raw[:, 3].min() < elbow_min
    frames = [("transfer", p, .6) for p in points[1:]]
    actual = np.stack([x for _, x in trajectory(points[0], frames, DT)])
    assert actual[:, 3].min() >= elbow_min
    assert (np.diff(actual[:, 0]) > 0).all()
    np.testing.assert_array_equal(actual[-1], points[-1])


def test_handoff_rejects_large_branch_and_retries_only_the_wait_point(monkeypatch):
    initial = state()
    initial[15] = 55.
    plan = atom_transfer.TransferPlan("handoff", 1, 0, np.array([0., 0., .15]), [], .012,
        receiver_strip_local=np.array([.04, 0., 0.]), original_orientation=pose()[3:],
        donor_home=initial[8:15], donor_home_opening=100., donor_opening=55.)
    receiver = SimpleNamespace(rotation=Rotation.identity(), grasp_open_percent=55.)
    receiver.grasp_plan = Mock(side_effect=[
        [np.full(7, 150.), np.zeros(7)], [np.zeros(7), np.full(7, 150.)],
        [np.full(7, 4.), np.full(7, 13.)]])
    giving = SimpleNamespace(_solve=Mock(return_value=[np.zeros(7)]))
    monkeypatch.setattr(atom_transfer, "_measured_pad", lambda *args: (Rotation.identity(), np.zeros(3)))
    monkeypatch.setattr(atom_transfer, "_place", lambda *args: True)
    screen = Mock(return_value=("checked", .015))
    monkeypatch.setattr(atom_transfer, "_program", screen)
    result = atom_transfer.plan_handoff_reception(
        [receiver, giving], SLICES, initial, pose(), np.array([.14, .05, .04]), np.array([.3, .2, .15]), plan,
        bin_rim_z=.17, bin_inner_xy=(.228, .228))
    assert result == ("checked", .015)
    assert screen.call_count == 1
    first, _, last = receiver.grasp_plan.call_args_list
    np.testing.assert_allclose(first.kwargs["offset_w"], last.kwargs["offset_w"])
    assert np.linalg.norm(last.kwargs["approach_w"] - first.kwargs["approach_w"]) < .011
    assert not np.allclose(last.kwargs["approach_w"], first.kwargs["approach_w"])


def test_replan_uses_new_pose_keeps_target_and_original_home(monkeypatch):
    env = object.__new__(AtomMedicineEnv)
    env.target, env.tick, env.dt = 0, 0, DT
    env.arms, env.arm_slices, env.initial = [], SLICES, state()
    env.tabletop = SimpleNamespace(height=.13)
    env.bin = SimpleNamespace(floor_thickness=.008, contains=Mock(return_value=True))
    env.bin_xy, env.place_pose = np.array([.2, 0.]), pose(.2, 0., .158)
    env.plan = SimpleNamespace(receiver=0, donor=0, route="direct")
    env.phases = [("pickup_recheck", state())]
    env.measured_transfer = {"pickup_retry": {}}
    env.dimensions = [np.array([.1, .05, .04])]
    env.object_paths = ["/target"]
    env.runtime = SimpleNamespace(bodies=SimpleNamespace(
        velocity=lambda path: [SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros(6)))]))
    env._placement_constraints = lambda: {}
    env._fits_table = Mock(return_value=True)
    measured = state()
    measured[0] = 22.
    obs = {"joint_state": [measured], "medicine_poses": [pose(.011)]}
    plan = SimpleNamespace(waypoint=None, keyframes=[("approach", state(), .85)])
    solve = Mock(return_value=plan)
    monkeypatch.setattr(atom_medicine_env, "plan_transfer", solve)
    assert env._retry_pickup(obs) is None
    assert env.plan is plan and env.phases[1][0] == "approach"
    np.testing.assert_array_equal(solve.call_args.args[2], measured)
    np.testing.assert_array_equal(solve.call_args.args[3], pose(.011))
    np.testing.assert_allclose(solve.call_args.args[5], [.20, 0., .158])
    np.testing.assert_array_equal(solve.call_args.kwargs["home"], state())
    assert not solve.call_args.kwargs["allow_handoff"]
    obs["medicine_poses"][0][2] -= .2
    assert env._retry_pickup(obs) == "pickup_not_stable"
    assert solve.call_count == 1


def test_nearly_identical_hold_knots_are_not_divided_by_roundoff():
    q = state()
    end = q.copy()
    end[0] = 40.
    hold = end.copy()
    hold[8] = np.finfo(float).eps
    commands = trajectory(q, [("transfer", end, 1.8), ("transfer", hold, .35)], DT)
    assert np.allclose(np.array([a for _, a in commands[-42:]]), end)
