import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simulation_rl_infra.tasks.atom_clearance import arm_boxes, box_gap, static_boxes
from simulation_rl_infra.tasks.atom_transfer import _edge_grasps


def test_diagonal_clearance_refines_overlapping_world_bounds():
    rotation = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    center = np.zeros(3)
    size = np.array([.11, .02, .04])
    carton = static_boxes([(center, rotation, size)], 1)
    for separation, expected in [(.0265, .0065), (.017, -.003)]:
        other = static_boxes([(center + rotation[:, 1] * separation, rotation, size)], 1)
        np.testing.assert_allclose(box_gap(carton, other), expected, atol=1e-9)


def test_authored_clearance_bounds_include_moving_fingers_of_both_hands():
    park = np.r_[np.zeros(7), 100.]
    models = [arm_boxes(side) for side in ("left", "right")]
    poses = [model.world_boxes(np.array([park, park * 0.]), np.zeros(3), Rotation.identity())[0]
             for model in models]
    for (centers, axes, half), model in zip(poses, models, strict=True):
        assert centers.shape == (2, 22, 3)
        assert 0 < half.min() < half.max() < .15
        assert np.linalg.norm(centers[0] - centers[1], axis=1).max() > .04
    assert .1 < box_gap(*poses) < .25


@pytest.mark.parametrize("side, finger", [("left", "lh_index_distal"), ("right", "rh_index_distal")])
def test_measured_colliders_follow_individual_finger_links_in_physics_order(side, finger):
    model = arm_boxes(side)
    names = ["body_yaw_link", *dict.fromkeys(reversed(model.collider_link_names))]
    poses = np.tile([.2, .4, .1, 0., 0., 0., 1.], (len(names), 1))
    turned = Rotation.from_euler("y", 30, degrees=True)
    finger_pose = np.r_[[.7, .1, .5], turned.as_quat()]
    poses[names.index(finger)] = finger_pose
    centers, axes, halves = model.measured_world_boxes(poses, names)
    mask = np.array(model.collider_link_names) == finger
    assert mask.any()
    np.testing.assert_allclose(centers[0, mask], finger_pose[:3] + turned.apply(model.centers[mask]))
    np.testing.assert_allclose(axes[0, mask], np.broadcast_to(turned.as_matrix(), axes[0, mask].shape))
    np.testing.assert_allclose(centers[0, ~mask], [.2, .4, .1] + model.centers[~mask])
    np.testing.assert_array_equal(halves, model.half)


def test_handoff_contacts_fit_both_ends_and_mirror_with_hand_order():
    pose = np.r_[np.zeros(3), Rotation.from_euler("z", 45, degrees=True).as_quat()]
    size = np.array([.123, .056, .037])
    right, left = np.array([.1, .1, .2]), np.array([-.1, -.1, .2])
    choices = list(_edge_grasps(pose, size, right, left))
    mirrors = list(_edge_grasps(pose, size, left, right))
    assert len(choices) == 2
    for (axis, offset), (mirrored_axis, mirrored_offset) in zip(choices, mirrors, strict=True):
        assert axis == mirrored_axis == 1
        np.testing.assert_allclose(offset, -mirrored_offset)
        np.testing.assert_allclose(np.linalg.norm(offset) + .018, size[0] / 2)
    assert not list(_edge_grasps(pose, [.065, .04, .03], left, right))
    assert not list(_edge_grasps(pose, [.133, .12, .03], left, right))


@pytest.mark.parametrize("route", ["handoff", "stage"])
def test_receiver_can_clear_the_donor_arm_but_intersect_the_moving_carton(monkeypatch, route):
    from types import SimpleNamespace
    import coal
    from simulation_rl_infra.tasks import atom_transfer

    # Move the carton 12 cm under the donor palm. A receiver finger at its
    # midpoint misses both endpoint poses and the donor throughout the motion.
    def model(side):
        def world_boxes(actions, position, rotation):
            palms = np.tile(np.eye(4), (len(actions), 1, 1))
            palms[:, :3, 3] = position
            palms[:, 0, 3] += actions[:, 0] / 300.
            return ((palms[:, None, :3, 3], palms[:, None, :3, :3], np.full((1, 3), .005)), palms)
        return SimpleNamespace(world_boxes=world_boxes, hulls=[coal.Box(.01, .01, .01)],
                               clears_torso=lambda boxes, *args: np.ones(len(boxes[0]), dtype=bool))

    monkeypatch.setattr(atom_transfer, "arm_boxes", model)
    arms = [SimpleNamespace(side="left", base_position=np.array([0., 0., .4]), rotation=Rotation.identity()),
            SimpleNamespace(side="right", base_position=np.array([.06, 0., .2]), rotation=Rotation.identity(),
                            pad=np.zeros(3))]
    sl = [slice(0, 8), slice(8, 16)]
    start = np.r_[np.zeros(7), 53., np.zeros(7), 100.]
    end = start.copy()
    end[0] = 36.
    end[8] = 6.
    phases = (["handoff_transfer", "receiver_approach", "receiver_descend", "receiver_close", "verify_receiver_hold"]
              if route == "handoff" else
              ["stage_transfer", "stage_lower", "stage_touchdown", "stage_release", "stage_retreat",
               "stage_clear", "verify_stage", "receiver_approach", "receiver_descend", "receiver_close",
               "receiver_verify_lift"])
    frames = [(phase, end, .6) for phase in phases]
    pose = np.array([0., 0., .2, 0., 0., 0., 1.])
    args = (arms, sl, start, frames, [], pose, np.array([.04, .04, .04]), 0, 1, None, True)
    assert atom_transfer._trajectory_clearance(*args) is None
    arms[1].base_position[1] += .08
    assert atom_transfer._trajectory_clearance(*args) > .006


def test_receiver_replan_uses_measured_carton_and_donor_joints(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from simulation_rl_infra.tasks import atom_transfer

    pose = np.array([.4, .02, .1, 0., 0., 0., 1.])
    size = np.array([.14, .06, .05])
    initial = np.r_[np.full(7, 10.), 95., np.full(7, -7.), 61.]
    sl = [slice(0, 8), slice(8, 16)]
    plan = atom_transfer.TransferPlan(
        "handoff", 1, 0, pose[:3] - [.02, 0., 0.], [], .03,
        receiver_strip_local=np.array([.052, 0., 0.]), original_orientation=pose[3:],
        donor_home=np.full(7, .5), donor_opening=53., donor_home_opening=94.,
    )
    donor = SimpleNamespace(side="right", _update_frame=Mock(), base_position=np.zeros(3),
                            rotation=Rotation.identity(), pad=np.array([.1, 0., .01]),
                            _solve=Mock(return_value=[np.full(7, 2.)]))
    receiver = SimpleNamespace(grasp_plan=Mock(return_value=[np.full(7, 3.), np.full(7, 4.)]),
                               grasp_open_percent=57.)
    monkeypatch.setattr(atom_transfer, "_place", lambda *args: True)
    checked = Mock(return_value=("verified program", .023))
    monkeypatch.setattr(atom_transfer, "_program", checked)
    args = ([receiver, donor], sl, initial, pose, size, np.array([.45, .2, .06]), plan)
    kwargs = dict(bin_rim_z=.065, bin_inner_xy=(.228, .228))
    assert atom_transfer.plan_handoff_reception(*args, **kwargs) == ("verified program", .023)
    np.testing.assert_allclose(receiver.grasp_plan.call_args.args[0], pose[:3])
    np.testing.assert_allclose(receiver.grasp_plan.call_args.kwargs["offset_w"], plan.receiver_strip_local)
    np.testing.assert_allclose(donor._solve.call_args.args[2], initial[sl[1]][:-1])
    frames = checked.call_args.args[3]
    correction, = [f for f in frames if f[0] == "receiver_approach" and f[1] == plan.receiver]
    np.testing.assert_array_equal(correction[2], receiver.grasp_plan.return_value[0])
    assert 0. < correction[4] < .5  # a short adjustment from the nearby waiting pose
    assert checked.call_args.kwargs["already_held"] is True
    np.testing.assert_allclose(frames[0][2], initial[sl[1]][:-1])
    assert frames[0][3] == 53.  # keep the original squeeze despite a 61% measured opening
    phases = [f[0] for f in frames]
    assert phases.index("verify_dual_grasp") < phases.index("donor_release")
    assert phases.index("donor_release") < phases.index("donor_retreat") < phases.index("verify_receiver_hold")
    np.testing.assert_allclose(checked.call_args.kwargs["return_home"], [*plan.donor_home, 94.])
    plan.waypoint = pose[:3] - [.09, 0., 0.]
    assert atom_transfer.plan_handoff_reception(*args, **kwargs) is None
    assert checked.call_count == 1


@pytest.mark.parametrize("donor", [0, 1])
def test_empty_hand_approaches_while_the_donor_transports_the_carton(donor):
    from simulation_rl_infra.tasks.atom_transfer import _handoff_approach_variants

    slices = (slice(0, 8), slice(8, 16))
    giving, receiving = slices[donor], slices[1 - donor]
    home = np.r_[np.zeros(7), 100.]
    wait = np.r_[np.arange(20., 27.), 100.]
    frames = []
    for name, shoulder, duration in [
        ("donor_verify_lift", 5., .45),
        ("handoff_transfer", 10., .6), ("handoff_transfer", 15., .6),
        ("handoff_transfer", 20., .6), ("handoff_transfer", 25., .6), ("handoff_transfer", 25., .35),
        ("receiver_approach", 25., 1.8), ("receiver_descend", 25., .9), ("receiver_close", 25., 1.25),
    ]:
        action = np.empty(16)
        action[giving] = np.r_[np.full(7, shoulder), 53.]
        action[receiving] = home if name.startswith(("donor", "handoff")) else wait
        if name == "receiver_close":
            action[receiving][-1] = 55.
        frames.append((name, action, duration))

    parallel, staggered = _handoff_approach_variants(frames, receiving, wait)
    for candidate in (parallel, staggered):
        np.testing.assert_array_equal(candidate[0][1][receiving], home)
        carry = [action for name, action, _ in candidate if name == "handoff_transfer"]
        assert all(action[giving][-1] == 53. and action[receiving][-1] == 100. for action in carry)
        np.testing.assert_array_equal(carry[-1][receiving], wait)
        np.testing.assert_array_equal(carry[-1][giving][:-1], np.full(7, 25.))
        assert next(action[receiving][-1] for name, action, _ in candidate if name == "receiver_close") == 55.
    # Simultaneous departure is visible before the donor arrives. In the
    # staggered variant the receiver departs only once the donor is at its target.
    concurrent_carry = [action for name, action, _ in parallel if name == "handoff_transfer"]
    assert any(a[giving][0] < 25. and a[receiving][0] > 0. for a in concurrent_carry)
    donor_only = [action for name, action, _ in staggered if name == "handoff_carry_alone"]
    assert donor_only and any(a[giving][0] < 25. for a in donor_only)
    assert all(np.array_equal(a[receiving], home) for a in donor_only)
    delayed_approach = [action for name, action, _ in staggered if name == "handoff_transfer"]
    assert all(a[giving][0] == 25. for a in delayed_approach)


@pytest.mark.parametrize("donor", [0, 1])
def test_return_home_and_bin_transport_preserve_each_arms_role(donor):
    from simulation_rl_infra.tasks.atom_transfer import _handoff_home_variants

    sides = (slice(0, 8), slice(8, 16))
    giving, receiving = sides[donor], sides[1 - donor]
    home = np.r_[np.arange(7), 92.]
    withdrawn = np.r_[np.arange(7) + 30., 100.]
    phases = ["donor_retreat", "verify_receiver_hold", "transfer", "transfer",
              "transfer", "lower", "release", "verify_place"]
    original = []
    for phase, receiver_angle in zip(phases, [2., 2., 8., 16., 20., 25., 25., 30.], strict=True):
        action = np.empty(16)
        action[giving] = withdrawn
        action[receiving] = [*np.full(7, receiver_angle), 100. if phase in ("release", "verify_place") else 55.]
        original.append((phase, action, .6))

    concurrent, serial = list(_handoff_home_variants(original, giving, home))
    for candidate in (concurrent, serial):
        until_release = [action for name, action, _ in candidate if name in ("donor_retreat", "verify_receiver_hold")]
        for action in until_release:
            np.testing.assert_array_equal(action[giving], withdrawn)
        for name, action, _ in candidate:
            if name in ("lower", "release", "verify_place"):
                np.testing.assert_array_equal(action[giving], home)
        # The donor's new targets must leave the receiver's grasp, carry and release intact.
        for name in ("transfer", "lower", "release", "verify_place"):
            np.testing.assert_allclose([a[receiving] for n, a, _ in candidate if n == name],
                                       [a[receiving] for n, a, _ in original if n == name])
    parallel_carry = [a[giving] for name, a, _ in concurrent if name == "transfer"]
    assert np.max(abs(parallel_carry[0] - home)) < np.max(abs(withdrawn - home))
    np.testing.assert_array_equal(parallel_carry[-1], home)
    serial_names = [name for name, _, _ in serial]
    park = serial_names.index("donor_return_home")
    assert serial_names.index("verify_receiver_hold") < park < serial_names.index("transfer")
    np.testing.assert_array_equal(serial[park][1][receiving], original[1][1][receiving])
    assert all(np.array_equal(a[giving], home) for _, a, _ in serial[park:])


@pytest.mark.parametrize("donor", [0, 1])
def test_staging_overlaps_both_motions_with_a_stationary_clear_window(monkeypatch, donor):
    from simulation_rl_infra.tasks import atom_transfer

    receiver = 1 - donor
    slices = (slice(0, 8), slice(8, 16))
    giving, taking = slices[donor], slices[receiver]
    initial = np.r_[np.zeros(7), 100., np.zeros(7), 100.]
    home = initial[giving].copy()
    wait = np.r_[np.full(7, 12.), 100.]
    route = [
        ("donor_verify_lift", donor, 20., 54., .45),
        ("stage_transfer", donor, 28., 54., .6), ("stage_transfer", donor, 36., 54., .6),
        ("stage_transfer", donor, 36., 54., .35), ("stage_lower", donor, 40., 54., 1.25),
        ("stage_touchdown", donor, 40., 54., .25), ("stage_release", donor, 40., 100., .8),
        ("stage_retreat", donor, 36., 100., 1.1), ("stage_clear", donor, 18., 100., .9),
        ("verify_stage", donor, 18., 100., .65),
        ("receiver_approach", receiver, 28., 100., 1.8), ("receiver_descend", receiver, 32., 100., .9),
        ("receiver_close", receiver, 32., 56., 1.25), ("transfer", receiver, 46., 56., 1.8),
        ("release", receiver, 46., 100., .8),
    ]
    raw = [(phase, side, np.full(7, angle), grip, seconds) for phase, side, angle, grip, seconds in route]
    monkeypatch.setattr(atom_transfer, "_trajectory_clearance", lambda *args: .01)
    plan, _ = atom_transfer._program(
        [None, None], slices, initial, raw, [], np.r_[np.zeros(6), 1.], np.ones(3), donor, receiver,
        stage=True, receiver_wait=wait, return_home=home,
    )
    actions = {phase: command for phase, command, _ in plan}
    first_carry = next(command for phase, command, _ in plan if phase == "stage_transfer")
    assert 0. < first_carry[taking][0] < wait[0] and 20. < first_carry[giving][0] < 36.
    for phase in ("stage_transfer", "stage_lower", "stage_touchdown", "stage_release", "stage_retreat",
                  "stage_clear", "verify_stage"):
        np.testing.assert_array_equal(actions[phase][taking], wait)
    assert actions["verify_stage"][giving][0] == 18.
    # Both arms move on the first checked segment after the gate. The
    # receiving fingers stay open until descent then close on the carton.
    approach = actions["receiver_approach"]
    assert approach[giving][0] < 18. and approach[taking][0] > wait[0] and approach[taking][-1] == 100.
    assert actions["receiver_close"][taking][-1] == 56.
    for phase in ("receiver_close", "transfer", "release", "verify_place"):
        np.testing.assert_array_equal(actions[phase][giving], home)


def test_colliding_concurrent_return_requires_a_separately_checked_serial_path(monkeypatch):
    from unittest.mock import Mock
    from simulation_rl_infra.tasks import atom_transfer

    slices = [slice(0, 8), slice(8, 16)]
    state = np.r_[np.full(7, 15.), 100., np.zeros(7), 53.]
    receiver_q = state[slices[1]][:-1]
    frames = [("verify_receiver_hold", 1, receiver_q, 53., .45),
              ("transfer", 1, receiver_q + 20., 53., 2.),
              ("lower", 1, receiver_q + 25., 53., 1.)]
    screen = Mock(side_effect=[None, .009])
    monkeypatch.setattr(atom_transfer, "_trajectory_clearance", screen)
    args = ([None, None], slices, state, frames, [], np.r_[np.zeros(6), 1.], np.full(3, .05), 0, 1)
    kwargs = dict(already_held=True, return_home=np.r_[np.zeros(7), 95.])
    selected, gap = atom_transfer._program(*args, **kwargs)
    checked = [call.args[3] for call in screen.call_args_list]
    assert len(checked) == 2 and selected is checked[1] and gap == .009
    assert not any(phase == "donor_return_home" for phase, _, _ in checked[0])
    assert any(phase == "donor_return_home" for phase, _, _ in selected)
    screen.side_effect = [None, None]
    assert atom_transfer._program(*args, **kwargs) is None


def test_handoff_staggers_the_approach_if_the_simultaneous_path_is_blocked(monkeypatch):
    from simulation_rl_infra.tasks import atom_transfer

    state = np.r_[np.zeros(7), 50., np.zeros(7), 100.]
    wait = np.r_[np.full(7, 10.), 100.]
    frames = [("donor_verify_lift", 0, np.zeros(7), 50., .45),
              ("handoff_transfer", 0, np.ones(7), 50., .6),
              ("handoff_transfer", 0, np.full(7, 2.), 50., .6),
              ("handoff_transfer", 0, np.full(7, 2.), 50., .35),
              ("receiver_approach", 1, wait[:-1], 100., .3)]
    checked = []

    def clearance(arms, slices, start, keyframes, *args):
        first_carry = next(action for name, action, _ in keyframes if name.startswith("handoff_"))
        checked.append(keyframes)
        return None if first_carry[8] > 0 else .012

    monkeypatch.setattr(atom_transfer, "_trajectory_clearance", clearance)
    result, gap = atom_transfer._program(
        [None, None], [slice(0, 8), slice(8, 16)], state, frames, [],
        np.r_[np.zeros(6), 1.], np.full(3, .05), 0, 1, receiver_wait=wait,
    )
    assert len(checked) == 2 and result is checked[1] and gap == .012


def test_torso_mesh_distinguishes_free_corner_from_actual_elbow_collision():
    model = arm_boxes("left")
    commands = np.array([[49.3, -11., 64.5, 35.5, -73., 85.6, 47., 100.],
                         [51.5, -66.9, -8.9, -23.3, 76.8, 25.9, 58.1, 100.]])
    boxes, _ = model.world_boxes(commands, np.zeros(3), Rotation.identity())
    torso = static_boxes([(c, np.eye(3), 2 * h) for c, h, _ in model.torso], len(commands))
    distal = boxes[0][:, model.distal], boxes[1][:, model.distal], boxes[2][model.distal]
    assert np.all(box_gap(distal, torso, all_pairs=True).min(axis=(1, 2)) < 0.)
    np.testing.assert_array_equal(model.clears_torso(boxes, np.zeros(3), Rotation.identity()), [True, False])


def test_stage_regrasp_warm_start_still_checks_actual_parked_arms(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from simulation_rl_infra.tasks import atom_transfer

    state = np.r_[np.zeros(7), 100., np.ones(7), 100.]
    warm = np.arange(7) + 3.
    receiver = SimpleNamespace(
        grasp_plan=Mock(side_effect=lambda p, rot, seed, size, **kw: [warm] * 3 if np.array_equal(seed, warm) else None),
        grasp_open_percent=60.,
    )
    monkeypatch.setattr(atom_transfer, "_place", lambda *args: True)
    screen = Mock(return_value=([], .01))
    monkeypatch.setattr(atom_transfer, "_program", screen)
    p = atom_transfer.plan_transfer(
        [receiver, None], [slice(0, 8), slice(8, 16)], state, np.array([.3, .1, .06, 0., 0., 0., 1.]),
        [.12, .05, .03], [.5, .1, .07], 0, pickup_seed=warm,
    )
    assert p.route == "direct"
    np.testing.assert_array_equal(receiver.grasp_plan.call_args.args[2], warm)
    np.testing.assert_array_equal(screen.call_args.args[2], state)


def test_measured_stage_trims_grasp_shift_to_the_usable_box_face(monkeypatch):
    from types import SimpleNamespace
    from simulation_rl_infra.tasks import atom_transfer

    offsets = []
    def solve(center, orientation, q, size, *, offset_w, pinch_axis, heading_sign):
        if offset_w is None:
            return None
        offsets.append(offset_w)
        assert pinch_axis == 1
        return [q, q, q]

    arm = SimpleNamespace(grasp_plan=solve, grasp_open_percent=52.)
    monkeypatch.setattr(atom_transfer, "_place", lambda *args: True)
    pose = np.r_[np.zeros(3), Rotation.from_euler("z", 35, degrees=True).as_quat()]
    size = np.array([.05, .04, .025])
    args = (arm, np.zeros(7), pose, size, np.array([.3, .1, .04]), 0, .08)
    assert next(atom_transfer._direct(*args, pickup_seed=np.ones(7)), None) is not None
    shift_carton = Rotation.from_quat(pose[3:]).inv().apply(offsets[0])
    np.testing.assert_allclose(shift_carton, [.007, 0., 0.], atol=1e-10)
    assert not list(atom_transfer._direct(*args, pickup_seed=None))


@pytest.mark.parametrize("receiver_prepositioned", [False, True])
def test_redirect_held_carton_keeps_donor_loaded_until_table_touchdown(monkeypatch, receiver_prepositioned):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from simulation_rl_infra.tasks import atom_transfer

    donor, receiver = 1, 0
    q = np.r_[np.full(7, 3.), 100., np.full(7, -8.), 69.]
    sl = [slice(0, 8), slice(8, 16)]
    rot = Rotation.from_euler("x", 9., degrees=True)
    pose = np.r_[[-.07, .4, .20], rot.as_quat()]
    size = np.array([.14, .07, .05])
    dest = np.array([.35, .4, .033])
    point = np.array([0., .4, .025])
    original = atom_transfer.TransferPlan("handoff", donor, receiver, pose[:3], [], .02,
                                         original_orientation=Rotation.identity().as_quat(),
                                         donor_home=np.full(7, -1.), donor_opening=53.)
    if receiver_prepositioned:
        original.receiver_home = np.r_[np.full(7, -6.), 96.]
    pad = pose[:3] + [.02, .012, .003]
    measured = Mock(return_value=(rot, pad))
    monkeypatch.setattr(atom_transfer, "_measured_pad", measured)
    # IK stubs leave contact / collision checks observable at the program boundary.
    giving = SimpleNamespace(_solve=lambda centers, tool, previous, **kw: [previous.copy() for _ in centers])
    taking = SimpleNamespace(grasp_plan=lambda center, quat, previous, *args, **kw: [previous] * 3,
                             grasp_open_percent=55., grasp_offset=np.zeros(3), grasp_tool=rot,
                             _solve=giving._solve)
    screen = Mock(return_value=(["approved"], .008))
    monkeypatch.setattr(atom_transfer, "_program", screen)
    inputs = ([taking, giving], sl, q, pose, size, dest, original)
    options = dict(stage_centers=[point], bin_inner_xy=(.228, .228), bin_rim_z=.04,
                   tabletop=SimpleNamespace(height=0.))
    fallback = atom_transfer.plan_held_staging(*inputs, **options)
    assert fallback.route == "stage" and (fallback.donor, fallback.receiver) == (donor, receiver)
    assert fallback.keyframes == ["approved"] and fallback.clearance_m == .008
    np.testing.assert_allclose(fallback.waypoint, [*point[:2], abs(rot.as_matrix()[2]) @ size / 2])
    np.testing.assert_allclose(measured.call_args.args[1], q[sl[donor]])
    np.testing.assert_allclose(giving.grasp_offset, pad - pose[:3])
    assert giving.grasp_tool is rot
    frames = screen.call_args.args[3]
    park = original.receiver_home if receiver_prepositioned else q[sl[receiver]]
    np.testing.assert_array_equal(fallback.receiver_home, park)
    withdrawal = [f for f in frames if f[0] == "stage_receiver_retreat"]
    assert withdrawal[0][1] == donor and withdrawal[0][3] == original.donor_opening
    np.testing.assert_array_equal(withdrawal[0][2], q[sl[donor]][:-1])
    assert withdrawal[-1][1] == receiver
    np.testing.assert_array_equal(np.r_[withdrawal[-1][2], withdrawal[-1][3]], park)
    assert frames[:len(withdrawal)] == withdrawal
    frames = frames[len(withdrawal):]
    phases = [f[0] for f in frames]
    assert phases[0] == "stage_transfer" and "donor_close" not in phases
    assert "donor_release" not in phases and "receiver_close" in phases
    assert phases.index("stage_touchdown") < phases.index("stage_release") < phases.index("verify_stage")
    assert phases.index("verify_stage") < phases.index("receiver_approach") < phases.index("release")
    assert all(f[1] == donor for f in frames[:phases.index("receiver_approach")])
    assert all(f[3] == 53. for f in frames[:phases.index("stage_release")])
    cleared = frames[phases.index("stage_clear")][2]
    np.testing.assert_allclose(frames[phases.index("verify_stage")][2], cleared)
    assert not np.array_equal(cleared, original.donor_home)
    np.testing.assert_array_equal(screen.call_args.kwargs["return_home"], np.r_[original.donor_home, 100.])
    np.testing.assert_array_equal(screen.call_args.args[2], q)
    np.testing.assert_array_equal(screen.call_args.args[5], pose)
    assert screen.call_args.kwargs["already_held"] is True
    screen.return_value = None
    monkeypatch.setattr(atom_transfer, "_stage_wait_actions", lambda *args: [park])
    assert atom_transfer.plan_held_staging(*inputs, **options) is None


@pytest.mark.parametrize("side_sign", [-1., 1.])
def test_staging_can_wait_to_the_receivers_side_of_the_carry_corridor(monkeypatch, side_sign):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from simulation_rl_infra.tasks import atom_transfer

    palms = np.stack([np.eye(4), np.eye(4)])
    palms[1, 1, 3] = .4
    model = SimpleNamespace(world_boxes=lambda *args: (None, palms))
    monkeypatch.setattr(atom_transfer, "arm_boxes", lambda _: model)
    solve = Mock(return_value=[np.arange(7)])
    arm = SimpleNamespace(side="left", origin=np.array([side_sign, 0., 0.]), base_position=np.zeros(3),
                          rotation=Rotation.identity(), pad=np.zeros(3), _solve=solve)
    donor = SimpleNamespace(origin=-arm.origin)
    waits = list(atom_transfer._stage_wait_actions(arm, donor, np.r_[np.zeros(7), 100.], np.ones(7)))
    assert [w[-1] for w in waits] == [100.] * len(waits)
    np.testing.assert_array_equal(waits[-1][:-1], np.arange(7))
    np.testing.assert_allclose(solve.call_args_list[0].args[0], [[side_sign * .1, .14, 0.]])
