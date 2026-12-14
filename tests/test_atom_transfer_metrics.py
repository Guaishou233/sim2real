import numpy as np
import pytest

from simulation_rl_infra.tasks.atom_transfer_metrics import AtomTransferMetrics, digit_contact_forces, donor_home_errors


def measure(tracker, phase, *, repeats=1, grasp_side=None, **changes):
    digits = np.zeros((2, 3))
    if grasp_side == "both":
        digits[:] = .02
    elif grasp_side is not None:
        digits[grasp_side] = .02
    sample = dict(digit_forces=digits, hand_forces=digits.sum(axis=1), table_force=0.,
                  bin_floor_force=0., bin_wall_force=0., weight=.25, rise=.10, bottom=.10, table_z=0.,
                  floor_z=.008, place_error=.01, stage_error=.005, inside_bin=False, velocity=np.zeros(6),
                  donor_home_joint_error_deg=0., donor_home_opening_error_pct=0.)
    sample.update(changes)
    for _ in range(repeats):
        success, info = tracker.update(phase, **sample)
    return success, info


@pytest.mark.parametrize("donor", [0, 1])
def test_air_requires_sustained_live_dual_contact_then_independent_receiver_and_bin_support(donor):
    receiver = 1 - donor
    tracker = AtomTransferMetrics("handoff", donor, receiver, .05)
    measure(tracker, "donor_lift", grasp_side=donor, repeats=2)
    assert tracker.grasped
    measure(tracker, "verify_receiver_hold", grasp_side=donor, repeats=2)
    assert not tracker.receiver_grasped
    wait = dict(receiver_wait_joint_error_deg=0., receiver_wait_opening_error_pct=0.)
    measure(tracker, "handoff_transfer", grasp_side=donor, **wait)
    assert not tracker.can_present
    measure(tracker, "handoff_transfer", grasp_side=donor, **wait)
    assert tracker.can_present
    measure(tracker, "verify_dual_grasp", grasp_side="both")
    assert not tracker.can_release_donor
    measure(tracker, "verify_dual_grasp", grasp_side="both")
    assert tracker.can_release_donor and tracker.dual_grasp
    measure(tracker, "verify_dual_grasp", grasp_side=donor)
    assert tracker.dual_grasp and not tracker.can_release_donor
    measure(tracker, "verify_dual_grasp", grasp_side="both", repeats=2)
    measure(tracker, "verify_receiver_hold", grasp_side="both", repeats=2)
    assert not tracker.receiver_grasped
    measure(tracker, "verify_receiver_hold", grasp_side=receiver, repeats=2, donor_home_joint_error_deg=32.)
    assert tracker.receiver_grasped and tracker.can_carry_receiver
    assert not tracker.donor_at_home and "donor_returned_home" not in tracker.events
    measure(tracker, "verify_receiver_hold", grasp_side="both")
    assert tracker.receiver_grasped and not tracker.can_carry_receiver
    measure(tracker, "verify_receiver_hold", grasp_side=receiver, repeats=2)
    measure(tracker, "transfer", grasp_side=receiver, inside_bin=True)
    assert tracker.over_goal
    final = dict(bottom=.008, inside_bin=True, place_error=.04, bin_floor_force=.25)
    assert not measure(tracker, "verify_place", repeats=5, **(final | {"inside_bin": False}))[0]
    assert not measure(tracker, "verify_place", repeats=5, **(final | {"bin_floor_force": 0., "bin_wall_force": .25}))[0]
    assert not measure(tracker, "verify_place", repeats=5, **(final | {"hand_forces": [.1, .1]}))[0]
    assert not measure(tracker, "verify_place", repeats=4, **final)[0]
    success, info = measure(tracker, "verify_place", **final)
    assert success and info["stable_s"] == .25
    assert list(info["event_physics_steps"]) == [
        "pickup", "presented", "receiver_prepositioned", "dual_grasp", "receiver_hold",
        "donor_returned_home", "carried_to_bin", "placed",
    ]


@pytest.mark.parametrize("interruption", [{"table_force": .25}, {"bin_wall_force": .01},
                                          {"hand_forces": [0., 0.]}, {"hand_forces": [.2, 0.]}])
def test_air_handoff_is_invalid_if_object_is_dropped_or_rests_on_another_surface(interruption):
    tracker = AtomTransferMetrics("handoff", 1, 0, .05)
    measure(tracker, "donor_verify_lift", grasp_side=1, repeats=2)
    measure(tracker, "exchange", grasp_side=1, **interruption)
    measure(tracker, "verify_dual_grasp", grasp_side="both", repeats=3)
    assert tracker.handoff_interrupted and not tracker.can_release_donor


@pytest.mark.parametrize("receiver", [0, 1])
@pytest.mark.parametrize("phase", ["handoff_carry_alone", "handoff_transfer", "receiver_approach"])
def test_open_receiver_touch_during_exchange_transit_blocks_closing_and_staging_fallback(receiver, phase):
    donor = 1 - receiver
    tracker = AtomTransferMetrics("handoff", donor, receiver, .05)
    measure(tracker, "donor_lift", grasp_side=donor, repeats=2)
    measure(tracker, "handoff_transfer", grasp_side=donor, repeats=2)
    assert tracker.can_present
    hand_forces = np.zeros(2)
    hand_forces[donor] = .06
    hand_forces[receiver] = .006  # open palm brushes carton, receiver digits still unloaded
    _, info = measure(tracker, phase, grasp_side=donor, hand_forces=hand_forces)
    assert info["receiver_contact_before_handoff"] and tracker.handoff_interrupted
    assert info["event_physics_steps"]["receiver_contact_before_handoff"] == 5
    measure(tracker, "handoff_transfer", grasp_side=donor, repeats=2)
    assert not tracker.can_present
    with pytest.raises(ValueError, match="donor"):
        tracker.switch_to_stage()
    measure(tracker, "verify_dual_grasp", grasp_side="both", repeats=2)
    assert not tracker.can_release_donor


def test_receiver_preposition_requires_measured_open_wait_pose_and_live_donor_grip_together():
    tracker = AtomTransferMetrics("handoff", 1, 0, .05)
    measure(tracker, "donor_lift", grasp_side=1, repeats=2)
    wait = dict(receiver_wait_joint_error_deg=1.5, receiver_wait_opening_error_pct=2.)
    measure(tracker, "handoff_carry_alone", grasp_side=1, repeats=2, **wait)
    assert tracker.can_present and not tracker.receiver_ready
    for miss in ({"receiver_wait_joint_error_deg": 2.1}, {"receiver_wait_opening_error_pct": 5.1}):
        measure(tracker, "handoff_transfer", grasp_side=1, repeats=2, **(wait | miss))
        assert tracker.can_present and not tracker.receiver_ready
    measure(tracker, "handoff_transfer", grasp_side=1, **wait)
    assert not tracker.receiver_ready
    measure(tracker, "handoff_transfer", grasp_side=1, **wait)
    assert tracker.receiver_ready
    measure(tracker, "handoff_transfer", grasp_side=1, **(wait | {"receiver_wait_joint_error_deg": 3.}))
    assert not tracker.receiver_ready and tracker.can_present
    # A missed wait point can lead to a measured tabletop fallback as long as
    # the donor still carries the carton alone and the receiver hasn't touched.
    tracker.switch_to_stage()
    measure(tracker, "stage_receiver_retreat", grasp_side=1, repeats=2)
    assert not tracker.can_start_stage_transfer
    measure(tracker, "stage_receiver_retreat", grasp_side=1, repeats=2, **wait)
    assert tracker.can_start_stage_transfer
    assert tracker.events["receiver_parked_for_stage"] > tracker.events["handoff_to_stage"]


@pytest.mark.parametrize("drifted", [False, True])
def test_dual_grasp_cannot_follow_a_missing_or_stale_presentation(drifted):
    tracker = AtomTransferMetrics("handoff", 0, 1, .05)
    measure(tracker, "donor_lift", grasp_side=0, repeats=2)
    if drifted:
        measure(tracker, "handoff_transfer", grasp_side=0, repeats=2,
                receiver_wait_joint_error_deg=0., receiver_wait_opening_error_pct=0.)
        assert tracker.receiver_ready
        measure(tracker, "handoff_transfer", grasp_side=0,
                receiver_wait_joint_error_deg=4., receiver_wait_opening_error_pct=0.)
    measure(tracker, "receiver_descend", grasp_side="both")
    measure(tracker, "verify_dual_grasp", grasp_side="both", repeats=2)
    assert not tracker.can_release_donor and not tracker.dual_grasp
    measure(tracker, "verify_receiver_hold", grasp_side=1, repeats=2)
    assert not tracker.receiver_grasped


@pytest.mark.parametrize("interruption", [{"table_force": .25}, {"hand_forces": [.01, .06]},
                                          {"hand_forces": [0., 0.]}])
def test_receiver_withdrawing_before_stage_cannot_hide_a_drop_or_unplanned_contact(interruption):
    tracker = AtomTransferMetrics("handoff", 1, 0, .05)
    measure(tracker, "donor_lift", grasp_side=1, repeats=2)
    measure(tracker, "handoff_transfer", grasp_side=1, repeats=2)
    tracker.switch_to_stage()
    measure(tracker, "stage_receiver_retreat", grasp_side=1, **interruption)
    measure(tracker, "stage_receiver_retreat", grasp_side=1, repeats=2,
            receiver_wait_joint_error_deg=0., receiver_wait_opening_error_pct=0.)
    assert tracker.stage_retreat_interrupted and not tracker.can_start_stage_transfer
    measure(tracker, "stage_transfer", grasp_side=1)
    assert not tracker.carried_to_stage


@pytest.mark.parametrize("receiver", [0, 1])
def test_serial_donor_return_requires_current_independent_grip_and_rejects_a_dropped_carton(receiver):
    donor = 1 - receiver
    tracker = AtomTransferMetrics("handoff", donor, receiver, .05)
    measure(tracker, "donor_lift", grasp_side=donor, repeats=2)
    measure(tracker, "handoff_transfer", grasp_side=donor, repeats=2,
            receiver_wait_joint_error_deg=0., receiver_wait_opening_error_pct=0.)
    measure(tracker, "verify_dual_grasp", grasp_side="both", repeats=2)
    measure(tracker, "verify_receiver_hold", grasp_side=receiver, repeats=2)
    measure(tracker, "donor_return_home", grasp_side=receiver)
    assert tracker.can_carry_receiver
    # With two fingers still loaded, a restored third finger must satisfy the
    # entire hold interval before the receiver may start its bin transfer.
    weak = np.zeros((2, 3))
    weak[receiver] = [.02, .02, 0.]
    measure(tracker, "donor_return_home", grasp_side=receiver, digit_forces=weak)
    assert not tracker.can_carry_receiver and not tracker.handoff_interrupted
    measure(tracker, "donor_return_home", grasp_side=receiver)
    assert not tracker.can_carry_receiver
    measure(tracker, "donor_return_home", grasp_side=receiver)
    assert tracker.can_carry_receiver
    measure(tracker, "donor_return_home")
    measure(tracker, "donor_return_home", grasp_side=receiver, repeats=2)
    assert tracker.handoff_interrupted and not tracker.can_carry_receiver


STAGE_WAIT = dict(receiver_wait_joint_error_deg=1., receiver_wait_opening_error_pct=4.)
ON_STAGE = dict(**STAGE_WAIT, stage_arms_clear=True, table_force=.25, bottom=0., donor_home_joint_error_deg=24.)


def carry_to_stage(tracker):
    measure(tracker, "donor_lift", grasp_side=tracker.donor, repeats=2)
    measure(tracker, "stage_transfer", grasp_side=tracker.donor, repeats=2, **STAGE_WAIT)
    assert tracker.stage_receiver_ready


@pytest.mark.parametrize("donor", [0, 1])
def test_staging_requires_stable_table_support_and_safe_gap_then_enables_pickup_before_donor_is_home(donor):
    tracker = AtomTransferMetrics("stage", donor, 1 - donor, .05)
    stage = ON_STAGE
    measure(tracker, "verify_stage", repeats=5, **stage)
    assert not tracker.stage_settled
    carry_to_stage(tracker)
    assert tracker.carried_to_stage
    # A dropped carton that slides to rest in the staging region has no
    # donor-controlled touchdown, even if it briefly passed over the target.
    measure(tracker, "stage_touchdown", **stage)
    measure(tracker, "verify_stage", repeats=5, **stage)
    assert not tracker.stage_touchdown and not tracker.stage_settled
    measure(tracker, "stage_lower", grasp_side=donor, bottom=.006)
    assert tracker.stage_touchdown
    donor_palm = np.zeros(2)
    donor_palm[donor] = .02
    for bad in ({"stage_error": .10}, {"table_force": 0.}, {"donor_clear": False},
                {"stage_arms_clear": False}, {"stage_arms_clear": None}, {"receiver_wait_opening_error_pct": 6.},
                {"velocity": [.2, 0, 0, 0, 0, 0]}, {"hand_forces": donor_palm}):
        measure(tracker, "verify_stage", repeats=5, **(stage | bad))
        assert not tracker.stage_settled
    measure(tracker, "verify_stage", repeats=5, **stage)
    assert tracker.stage_settled and tracker.can_regrasp_stage and not tracker.donor_at_home
    measure(tracker, "verify_stage", **(stage | {"stage_error": .10}))
    assert tracker.stage_settled and not tracker.can_regrasp_stage
    measure(tracker, "verify_stage", repeats=5, **stage)
    measure(tracker, "receiver_approach", **stage)
    measure(tracker, "receiver_close", grasp_side=tracker.receiver, **stage)
    assert tracker.stage_receiver_contact and not tracker.receiver_contact_before_stage_pickup
    assert not tracker.over_goal
    measure(tracker, "receiver_verify_lift", grasp_side=tracker.receiver, repeats=2, donor_home_joint_error_deg=10.)
    assert tracker.receiver_grasped and not tracker.donor_at_home
    measure(tracker, "transfer", grasp_side=tracker.receiver, inside_bin=True)
    assert tracker.over_goal
    success, info = measure(tracker, "verify_place", repeats=5, bottom=.008, inside_bin=True, bin_floor_force=.25)
    assert success
    events = info["event_physics_steps"]
    assert events["stage_receiver_prepositioned"] < events["stage_settled"] < events["stage_receiver_first_contact"]
    assert events["stage_receiver_first_contact"] < events["receiver_regrasp"] < events["donor_returned_home"]


@pytest.mark.parametrize("miss", [{"stage_error": .04}, {"receiver_wait_joint_error_deg": 2.1},
                                  {"receiver_wait_opening_error_pct": 5.1}])
def test_stage_lowering_requires_both_live_donor_arrival_and_open_receiver_wait(miss):
    tracker = AtomTransferMetrics("stage", 1, 0, .05)
    measure(tracker, "donor_lift", grasp_side=1, repeats=2)
    measure(tracker, "stage_carry_alone", grasp_side=1, repeats=2, **STAGE_WAIT)
    assert tracker.can_stage_wait_donor and not tracker.stage_receiver_ready
    measure(tracker, "stage_transfer", grasp_side=1, **STAGE_WAIT)
    assert not tracker.stage_receiver_ready
    measure(tracker, "stage_transfer", grasp_side=1, **STAGE_WAIT)
    assert tracker.stage_receiver_ready
    measure(tracker, "stage_transfer", grasp_side=1, **(STAGE_WAIT | miss))
    assert not tracker.stage_receiver_ready
    measure(tracker, "stage_touchdown", grasp_side=1, bottom=.005)
    assert not tracker.stage_touchdown


@pytest.mark.parametrize("phase", ["stage_carry_alone", "stage_transfer", "stage_release", "stage_clear",
                                   "verify_stage", "stage_donor_return_home", "receiver_approach"])
@pytest.mark.parametrize("receiver", [0, 1])
def test_staging_latches_premature_receiver_palm_contact(phase, receiver):
    tracker = AtomTransferMetrics("stage", 1 - receiver, receiver, .05)
    carry_to_stage(tracker)
    measure(tracker, "stage_touchdown", grasp_side=tracker.donor, bottom=.005)
    if phase in ("stage_donor_return_home", "receiver_approach"):
        measure(tracker, "verify_stage", repeats=5, **ON_STAGE)
    forces = np.zeros(2)
    forces[receiver] = .006
    _, info = measure(tracker, phase, hand_forces=forces, **ON_STAGE)
    assert info["receiver_contact_before_stage_pickup"]
    measure(tracker, "verify_stage", repeats=5, **ON_STAGE)
    measure(tracker, "receiver_close", grasp_side=receiver, **ON_STAGE)
    measure(tracker, "receiver_verify_lift", grasp_side=receiver, repeats=2)
    assert not tracker.can_regrasp_stage and not tracker.receiver_grasped
    assert "stage_receiver_first_contact" not in tracker.events


@pytest.mark.parametrize("lost", [{"table_force": .25}, {"hand_forces": [0., 0.]}, {"bin_wall_force": .1}])
def test_stage_cannot_resume_after_dropping_box_on_the_way_to_waiting_receiver(lost):
    tracker = AtomTransferMetrics("stage", 0, 1, .05)
    measure(tracker, "donor_verify_lift", grasp_side=0, repeats=2)
    measure(tracker, "stage_transfer", grasp_side=0, **lost)
    measure(tracker, "stage_transfer", grasp_side=0, repeats=2, **STAGE_WAIT)
    assert tracker.stage_carry_interrupted and not tracker.stage_receiver_ready


@pytest.mark.parametrize("phase", ["verify_stage", "stage_donor_return_home"])
def test_stale_table_settle_cannot_authorize_grasp_after_unsafe_drift(phase):
    tracker = AtomTransferMetrics("stage", 0, 1, .05)
    carry_to_stage(tracker)
    measure(tracker, "stage_touchdown", grasp_side=0, bottom=.005)
    measure(tracker, "verify_stage", repeats=5, **ON_STAGE)
    assert tracker.can_regrasp_stage
    measure(tracker, phase, **(ON_STAGE | {"table_force": 0.}))
    measure(tracker, "receiver_close", grasp_side=1, **ON_STAGE)
    measure(tracker, "receiver_verify_lift", grasp_side=1, repeats=2)
    assert tracker.receiver_contact_before_stage_pickup and not tracker.receiver_grasped


def test_handoff_fallback_requires_measured_retreat_before_staging_and_allows_a_serial_donor_return():
    tracker = AtomTransferMetrics("handoff", 1, 0, .05)
    measure(tracker, "donor_lift", grasp_side=1, repeats=2)
    measure(tracker, "handoff_transfer", grasp_side=1, repeats=2)
    tracker.switch_to_stage()
    measure(tracker, "stage_transfer", grasp_side=1, repeats=2, **STAGE_WAIT)
    assert not tracker.stage_receiver_ready
    measure(tracker, "stage_receiver_retreat", grasp_side=1, repeats=2, **STAGE_WAIT)
    measure(tracker, "stage_transfer", grasp_side=1, repeats=2, **STAGE_WAIT)
    measure(tracker, "stage_touchdown", grasp_side=1, bottom=.005)
    measure(tracker, "verify_stage", repeats=5, **ON_STAGE)
    assert tracker.can_regrasp_stage and not tracker.donor_at_home
    measure(tracker, "stage_donor_return_home", **(ON_STAGE | {"stage_arms_clear": None,
                                                                "donor_home_joint_error_deg": 0.}))
    assert tracker.can_regrasp_stage and tracker.donor_at_home
    measure(tracker, "receiver_descend", grasp_side=0, **ON_STAGE)
    measure(tracker, "receiver_verify_lift", grasp_side=0, repeats=2)
    assert tracker.receiver_grasped


def test_direct_grasp_needs_all_three_digits_and_absence_of_support():
    tracker = AtomTransferMetrics("direct", None, 0, .05)
    weak = np.array([[.03, .03, .001], [0., 0., 0.]])
    measure(tracker, "verify_lift", grasp_side=0, repeats=3, digit_forces=weak)
    measure(tracker, "verify_lift", grasp_side=0, repeats=3, table_force=.10)
    assert not tracker.grasped
    measure(tracker, "verify_lift", grasp_side=0, repeats=2)
    assert tracker.grasped and tracker.receiver_grasped
    assert tracker.can_carry_donor
    measure(tracker, "verify_lift", grasp_side=0, table_force=.15)
    assert not tracker.can_carry_donor


def test_digit_contact_force_aggregation_preserves_each_digit_and_side():
    forces = np.column_stack((np.arange(-6, 6), np.zeros((12, 2))))
    groups = [(slice(0, 2), slice(2, 6)), (slice(6, 8), slice(8, 12))]
    np.testing.assert_equal(digit_contact_forces(forces, groups), [[11, 7, 3], [1, 5, 9]])


@pytest.mark.parametrize("donor", [0, 1])
@pytest.mark.parametrize("route", ["stage", "handoff"])
def test_final_stability_window_includes_actual_empty_donor_at_its_reset_posture(route, donor):
    tracker = AtomTransferMetrics(route, donor, 1 - donor, .05)
    # Isolate the final scoring transition after a physically confirmed transfer.
    tracker.receiver_grasped = tracker.over_goal = True
    if route == "stage":
        tracker.stage_touchdown = tracker.stage_settled = True
    floor = dict(bottom=.008, inside_bin=True, bin_floor_force=.25)
    for miss in ({"donor_home_joint_error_deg": 3.}, {"donor_home_opening_error_pct": 6.},
                 {"donor_home_joint_error_deg": None}, {"donor_home_opening_error_pct": None}):
        success, info = measure(tracker, "verify_place", repeats=5, **floor, **miss)
        assert not success and tracker.carton_settled and not tracker.donor_at_home
        assert info["placement_verified_s"] == 0. and "donor_returned_home" not in tracker.events
    assert not measure(tracker, "verify_place", repeats=4, **floor)[0]
    assert tracker.donor_at_home
    # A historical return event cannot compensate for a later drift.
    assert not measure(tracker, "verify_place", **floor, donor_home_opening_error_pct=8.)[0]
    assert not tracker.donor_at_home and "donor_returned_home" in tracker.events
    assert not measure(tracker, "verify_place", repeats=4, **floor)[0]
    assert measure(tracker, "verify_place", **floor)[0]


def test_direct_place_accepts_stable_carton_without_a_donor_return():
    tracker = AtomTransferMetrics("direct", None, 0, .05)
    tracker.over_goal = True
    success, info = measure(tracker, "verify_place", repeats=5, bottom=.008, inside_bin=True, bin_floor_force=.25,
                            donor_home_joint_error_deg=None, donor_home_opening_error_pct=None)
    assert success and info["donor_at_home"] is None
    assert "donor_returned_home" not in tracker.events


def test_donor_home_errors_compare_measured_joint_and_hand_channels_to_episode_reset():
    home = np.array([7., -18., 30., -6., 1., 9., -2., 83.])
    state = home + [1., -1.5, .1, .3, .2, .9, -1.1, -4.]
    assert donor_home_errors(state, home) == (1.5, 4.)
    state[1] = np.nan
    assert donor_home_errors(state, home) == (None, 4.)
    with pytest.raises(ValueError, match="seven"):
        donor_home_errors(np.ones(16), home)


def test_in_flight_switch_preserves_verified_lift_and_requires_new_stage_evidence():
    tracker = AtomTransferMetrics("handoff", 1, 0, .05)
    with pytest.raises(ValueError):
        tracker.switch_to_stage()
    measure(tracker, "donor_lift", grasp_side=1, repeats=2)
    measure(tracker, "handoff_transfer", grasp_side=1, repeats=2)
    tracker.switch_to_stage()
    assert tracker.route == "stage" and tracker.grasped
    assert not tracker.stage_settled and not tracker.receiver_grasped and not tracker.can_present
    assert tracker.events["pickup"] < tracker.events["handoff_to_stage"]
    assert not measure(tracker, "verify_place", repeats=5, bin_floor_force=.25,
                       rise=0., bottom=.008, inside_bin=True)[0]


def instrumented_env(route, donor):
    from types import SimpleNamespace
    import torch

    from simulation_rl_infra.envs.atom_medicine_env import AtomMedicineEnv

    env = object.__new__(AtomMedicineEnv)
    env.target, env.dt = 0, .05
    env.plan = SimpleNamespace(route=route, donor=donor, receiver=1 - donor, waypoint=np.zeros(3))
    env.metrics = AtomTransferMetrics(route, donor, 1 - donor, env.dt)
    env.arm_slices = [slice(0, 8), slice(8, 16)]
    env.initial = np.r_[np.array([5, 6, 7, 8, 9, 10, 11, 87.]), np.array([-7, -8, -9, -10, -11, -12, -13, 92.])]
    env.bin = SimpleNamespace(floor_thickness=.008, contains=lambda *args: True)
    env.bin_xy, env.tabletop, env.weights = np.zeros(2), SimpleNamespace(height=0.), [.25]
    env.dimensions, env.start_z = np.array([[.1, .06, .04]]), .02
    env.object_paths = ["/target"]
    links = torch.zeros((1, 6, 7))
    links[:, :, 0] = .2
    env.runtime = SimpleNamespace(bodies=SimpleNamespace(velocity=lambda _: torch.zeros((1, 6))),
                                  robot=SimpleNamespace(data=SimpleNamespace(body_link_pose_w=links)))
    forces = torch.zeros((1, 9, 3))
    env.contacts = [SimpleNamespace(get_normal_contact_force_matrix=lambda _: forces)]
    env.contact_groups = [(slice(0, 1), slice(1, 3)), (slice(3, 4), slice(4, 6))]
    env.hand_indices = env.hand_links = [[0, 1, 2], [3, 4, 5]]
    env.tick, env.measured_transfer = 0, {}
    return env, forces


@pytest.mark.parametrize("donor", [0, 1])
def test_env_measures_only_giving_arm_against_reset_after_handoff(donor):
    env, forces = instrumented_env("handoff", donor)
    env.metrics.receiver_grasped = env.metrics.over_goal = True
    forces[0, -3, 2] = .25  # bin floor supports the released carton
    # The supplied action is already the home command throughout. Move just the
    # measured donor state back to its actual (nonzero) reset pose to qualify.
    env.phases = [("verify_place", env.initial.copy())] * 10
    measured = env.initial.copy()
    obs = {"joint_state": measured[None], env.observation_key: np.array([[0., 0., .028, 0., 0., 0., 1.]])}
    giver = measured[env.arm_slices[donor]]
    measured[env.arm_slices[1 - donor]] += 8.  # receiver stays at its own placement pose
    giver[2] += 10.
    for _ in range(5):
        success, info = env._evaluate("verify_place", obs)
        assert not success and info["donor_home_joint_error_deg"] == pytest.approx(10.)
    giver[2] -= 10.
    for _ in range(5):
        success, info = env._evaluate("verify_place", obs)
    assert success and info["donor_at_home"] and info["donor_home_opening_error_pct"] == pytest.approx(0.)


@pytest.mark.parametrize("donor", [0, 1])
def test_env_opens_stage_pickup_from_observed_receiver_pose_and_measured_clearance(donor):
    env, forces = instrumented_env("stage", donor)
    carry_to_stage(env.metrics)
    measure(env.metrics, "stage_touchdown", grasp_side=donor, bottom=.005)
    state = env.initial.copy()
    receiver = env.arm_slices[1 - donor]
    env.plan.receiver_wait_action = np.r_[state[receiver][:7] + 12., 100.]
    state[env.arm_slices[donor]][0] += 18.
    forces[0, -1, 2] = .25  # the table alone carries the weight
    obs = {"joint_state": state[None], env.observation_key: np.array([[0., 0., .02, 0., 0., 0., 1.]])}
    commanded = state.copy()
    commanded[receiver] = env.plan.receiver_wait_action
    env.phases = [("verify_stage", commanded)] * 6
    clearance = .007
    env._stage_clearance = lambda *_: clearance
    for _ in range(5):
        _, info = env._evaluate("verify_stage", obs)
    assert info["receiver_wait_joint_error_deg"] == 12. and not info["can_regrasp_stage"]
    state[receiver] = env.plan.receiver_wait_action
    clearance = .005
    for _ in range(5):
        _, info = env._evaluate("verify_stage", obs)
    assert not info["stage_arms_clear"] and not info["can_regrasp_stage"]
    clearance = .007
    for _ in range(5):
        _, info = env._evaluate("verify_stage", obs)
    assert info["stage_arms_clear"] and info["can_regrasp_stage"] and not info["donor_at_home"]
