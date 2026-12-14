"""Measured contact gates for ATOM medicine sorting into the white bin."""
from __future__ import annotations

from math import ceil, isfinite

import numpy as np


CONTACT_N = .005
HOLD_S = .10
SETTLE_S = .25
JOINT_TOLERANCE_DEG = 2.
OPENING_TOLERANCE_PCT = 5.
SIDES = ("left", "right")


def digit_contact_forces(forces, contact_groups):
    """Sum link force magnitudes separately for each thumb, index and middle finger."""
    magnitudes = np.linalg.norm(forces, axis=1)
    result = []
    for thumb, fingers in contact_groups:
        index, middle = magnitudes[fingers].reshape(2, -1).sum(axis=1)
        result.append([magnitudes[thumb].sum(), index, middle])
    return np.asarray(result)


def arm_pose_errors(measured_arm, target_arm):
    """Compare an ATOM arm to a waypoint in degrees and hand opening percentage points."""
    measured, target = np.asarray(measured_arm), np.asarray(target_arm)
    if measured.shape != (8,) or target.shape != (8,):
        raise ValueError("Expected seven ATOM joint angles and one hand opening")
    delta = np.abs(measured - target)
    joint_error, opening_error = float(np.max(delta[:-1])), float(delta[-1])
    return (joint_error if isfinite(joint_error) else None,
            opening_error if isfinite(opening_error) else None)


donor_home_errors = arm_pose_errors


def _at_pose(joint_error_deg, opening_error_pct):
    return (joint_error_deg is not None and 0. <= joint_error_deg <= JOINT_TOLERANCE_DEG
            and opening_error_pct is not None and 0. <= opening_error_pct <= OPENING_TOLERANCE_PCT)


class AtomTransferMetrics:
    """Track ordered physical milestones and the live gate for the donor's release."""

    def __init__(self, route, donor, receiver, dt):
        if route not in ("direct", "handoff", "stage"):
            raise ValueError(f"Unknown ATOM transfer route: {route}")
        if receiver not in (0, 1) or donor not in (0, 1, None):
            raise ValueError("Arm indices must be 0 (left) or 1 (right)")
        if route != "direct" and (donor is None or donor == receiver):
            raise ValueError("A transfer requires two different arms")
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Physics timestep must be positive and finite")
        self.route, self.receiver = route, receiver
        self.donor = receiver if route == "direct" else donor
        self.dt = dt
        self.steps = 0
        self.peak_rise = 0.
        self.grasped = self.dual_grasp = self.can_release_donor = False
        self.stage_settled = self.receiver_grasped = self.over_goal = False
        self.carried_to_stage = self.stage_touchdown = False
        self.can_carry_donor = self.can_regrasp_stage = self.can_carry_receiver = False
        self.handoff_interrupted = False
        self.receiver_contact_before_handoff = False
        self.can_present = False
        self.receiver_ready = self.can_start_stage_transfer = self.stage_retreat_interrupted = False
        self.can_stage_wait_donor = self.stage_receiver_ready = self.stage_carry_interrupted = False
        self.receiver_contact_before_stage_pickup = self.stage_receiver_contact = False
        self._stage_wait_verified = self._stage_support_verified = self._stage_pickup_cleared = False
        self._verified_presentation = False
        self._stage_path_clear = True
        self.donor_at_home = self.carton_settled = False
        self._carton_stable_steps = 0
        self.events = {}
        self._consecutive = {}

    def switch_to_stage(self):
        """Retain the verified donor lift only while it still holds the carton alone."""
        if self.route != "handoff" or not self.can_present or self.dual_grasp or self.handoff_interrupted:
            raise ValueError("A supported transfer requires the donor to retain its verified airborne grasp")
        self.route = "stage"
        self._stage_path_clear = False
        self.can_present = False
        self.receiver_ready = False
        self.events["handoff_to_stage"] = self.steps

    def _hold(self, name, condition, duration):
        count = self._consecutive.get(name, 0) + 1 if condition else 0
        self._consecutive[name] = count
        if count < ceil(duration / self.dt):
            return False
        self.events.setdefault(name, self.steps)
        return True

    def update(self, phase, *, digit_forces, hand_forces, table_force, bin_floor_force, bin_wall_force,
               weight, rise, bottom, table_z, floor_z, place_error, inside_bin, stage_error, velocity,
               donor_clear=True, relift_rise=None, donor_home_joint_error_deg=None, donor_home_opening_error_pct=None,
               receiver_wait_joint_error_deg=None, receiver_wait_opening_error_pct=None, stage_arms_clear=None):
        """Consume one physics step. All contact forces are measured on the target carton.

        digit_forces is in left/right, thumb/index/middle order. hand_forces is the
        total link force magnitude per side including palms and inactive fingers.
        table_force and bin_floor_force are vertical components; bin_wall_force is
        the total wall contact magnitude. inside_bin checks the measured footprint.
        The receiver's waypoint errors refer to its open waiting pose on approach
        and its reset pose while withdrawing before a fallback tabletop transfer.
        stage_arms_clear checks measured arm geometry against the other arm and
        the supported carton before starting the receiving arm's pickup.
        """
        self.steps += 1
        self.peak_rise = max(self.peak_rise, rise)
        digits = np.asarray(digit_forces)
        hands = np.asarray(hand_forces)
        pinch = (digits > CONTACT_N).all(axis=1)
        donor_pinches, receiver_pinches = pinch[self.donor], pinch[self.receiver]
        hands_off = hands.sum() < CONTACT_N
        table_free = abs(table_force) < CONTACT_N
        bin_free = abs(bin_floor_force) < CONTACT_N and bin_wall_force < CONTACT_N
        airborne = table_free and bin_free
        still = np.linalg.norm(velocity[:3]) < .01 and np.linalg.norm(velocity[3:]) < .10
        solo_donor = donor_pinches and hands[1 - self.donor] < CONTACT_N
        solo_receiver = (receiver_pinches and hands[1 - self.receiver] < CONTACT_N
                         and (self.route == "direct" or donor_clear))

        first_lift = ("lift", "verify_lift") if self.route == "direct" else ("donor_lift", "donor_verify_lift")
        pickup = phase in first_lift and solo_donor and airborne and rise >= .06
        self.can_carry_donor = self._hold("pickup", pickup, HOLD_S)
        if self.can_carry_donor:
            self.grasped = True
            if self.route == "direct":
                self.receiver_grasped = True

        if self.route == "handoff":
            # Both arms can be moving to the exchange. The open receiving
            # hand must stay clear of the carried carton throughout this leg.
            if phase in ("handoff_carry_alone", "handoff_transfer", "receiver_approach") and hands[self.receiver] >= CONTACT_N:
                self.receiver_contact_before_handoff = True
                self.handoff_interrupted = True
                self.events.setdefault("receiver_contact_before_handoff", self.steps)
            # Dropping the carton or setting it down breaks an aerial handover even
            # if the receiver subsequently picks it up in the exchange region.
            lost_donor = not self.dual_grasp and hands[self.donor] < CONTACT_N
            awaiting_carry = not self.receiver_grasped or phase == "donor_return_home"
            if self.grasped and awaiting_carry and (not airborne or hands_off or lost_donor):
                self.handoff_interrupted = True
            presented = (phase in ("handoff_carry_alone", "handoff_transfer") and self.grasped and not self.handoff_interrupted
                         and solo_donor and airborne and rise >= .04)
            self.can_present = self._hold("presented", presented, HOLD_S)
            waiting = (phase == "handoff_transfer" and presented
                       and _at_pose(receiver_wait_joint_error_deg, receiver_wait_opening_error_pct))
            self.receiver_ready = self._hold("receiver_prepositioned", waiting, HOLD_S)
            if phase == "handoff_transfer":
                self._verified_presentation = self.receiver_ready
            overlap = (phase == "verify_dual_grasp" and self._verified_presentation and not self.handoff_interrupted
                       and airborne and donor_pinches and receiver_pinches)
            self.can_release_donor = self._hold("dual_grasp", overlap, HOLD_S)
            self.dual_grasp |= self.can_release_donor
            receiving = (phase in ("verify_receiver_hold", "donor_return_home") and self.dual_grasp
                         and not self.handoff_interrupted
                         and airborne and solo_receiver and rise >= .04)
            self.can_carry_receiver = self._hold("receiver_hold", receiving, HOLD_S)
            self.receiver_grasped |= self.can_carry_receiver
        elif self.route == "stage":
            waiting_at_pose = _at_pose(receiver_wait_joint_error_deg, receiver_wait_opening_error_pct)
            receiving_contact = hands[self.receiver] >= CONTACT_N
            if receiving_contact and not self.stage_receiver_contact:
                picking = phase in ("receiver_descend", "receiver_settle", "receiver_close", "receiver_squeeze")
                if self._stage_pickup_cleared and picking and not self.receiver_contact_before_stage_pickup:
                    self.stage_receiver_contact = True
                    self.events.setdefault("stage_receiver_first_contact", self.steps)
                else:
                    self.receiver_contact_before_stage_pickup = True
                    self.events.setdefault("receiver_contact_before_stage_pickup", self.steps)

            withdrawing = phase == "stage_receiver_retreat"
            if withdrawing and (not airborne or hands[self.donor] < CONTACT_N or receiving_contact):
                self.stage_retreat_interrupted = True
                self.events.setdefault("stage_retreat_interrupted", self.steps)
            receiver_parked = (withdrawing and self.grasped and not self.stage_retreat_interrupted
                               and solo_donor and airborne and rise >= .04
                               and waiting_at_pose)
            self.can_start_stage_transfer = self._hold("receiver_parked_for_stage", receiver_parked, HOLD_S)
            if withdrawing:
                self._stage_path_clear = self.can_start_stage_transfer
            carrying = phase in ("stage_carry_alone", "stage_transfer")
            if carrying and self.grasped and (not airborne or hands[self.donor] < CONTACT_N):
                self.stage_carry_interrupted = True
                self.events.setdefault("stage_carry_interrupted", self.steps)
            over_stage = (carrying and self.grasped and self._stage_path_clear and not self.stage_carry_interrupted
                          and not self.receiver_contact_before_stage_pickup and stage_error is not None
                          and stage_error <= .035 and airborne and solo_donor and bottom > table_z + .02)
            self.can_stage_wait_donor = self._hold("carried_to_stage", over_stage, HOLD_S)
            self.carried_to_stage |= self.can_stage_wait_donor
            self.stage_receiver_ready = self._hold("stage_receiver_prepositioned",
                                                   phase == "stage_transfer" and over_stage and waiting_at_pose, HOLD_S)
            if phase == "stage_transfer":
                self._stage_wait_verified = self.stage_receiver_ready
            donor_lowered = solo_donor and abs(bottom - table_z) <= .012
            donor_set_down = (abs(bottom - table_z) < .0015 and table_force > .05 * weight
                              and hands[self.donor] >= CONTACT_N and hands[self.receiver] < CONTACT_N)
            if (self._stage_wait_verified and not self.receiver_contact_before_stage_pickup
                    and phase in ("stage_lower", "stage_touchdown")
                    and stage_error is not None and stage_error <= .025 and bin_free
                    and (donor_lowered or donor_set_down)):
                self.stage_touchdown = True
                self.events.setdefault("stage_touchdown", self.steps)
            verifying = phase == "verify_stage"
            parking = phase == "stage_donor_return_home"
            clearance_verified = ((verifying and stage_arms_clear) or (parking and self._stage_support_verified))
            on_stage = (clearance_verified
                        and self.stage_touchdown and not self.receiver_contact_before_stage_pickup
                        and waiting_at_pose and stage_error is not None and stage_error <= .025
                        and donor_clear and hands_off and still and bin_free
                        and abs(bottom - table_z) < .0015 and abs(table_force - weight) < .25 * weight)
            self.can_regrasp_stage = self._hold("stage_settled", on_stage, SETTLE_S)
            if verifying:
                self._stage_support_verified = self.can_regrasp_stage
            if verifying or parking:
                self._stage_pickup_cleared = self.can_regrasp_stage
            self.stage_settled |= self.can_regrasp_stage
            height_above_stage = rise if relift_rise is None else relift_rise
            relift = (phase in ("receiver_lift", "receiver_verify_lift") and self._stage_pickup_cleared
                      and self.stage_receiver_contact and airborne and solo_receiver and height_above_stage >= .06)
            self.can_carry_receiver = self._hold("receiver_regrasp", relift, HOLD_S)
            self.receiver_grasped |= self.can_carry_receiver

        if (self.receiver_grasped and phase in ("transfer", "lower") and solo_receiver
                and inside_bin and airborne and rise >= .04):
            self.over_goal = True
            self.events.setdefault("carried_to_bin", self.steps)
        # The reset posture is already occupied at the start of an episode.
        # Credit returning there only after the carton has changed hands, or
        # after the donor has set it down and started parking during staging.
        returning = ((self.route == "handoff" and self.receiver_grasped)
                     or (self.route == "stage" and self.stage_touchdown
                         and (phase in ("stage_retreat", "stage_clear", "stage_park", "verify_stage")
                              or self.stage_settled)))
        self.donor_at_home = bool(returning and hands[self.donor] < CONTACT_N
                                  and _at_pose(donor_home_joint_error_deg, donor_home_opening_error_pct))
        if self.donor_at_home:
            self.events.setdefault("donor_returned_home", self.steps)
        settled = (self.over_goal and phase == "verify_place" and inside_bin and hands_off and table_free and still
                   and abs(bottom - floor_z) < .0015 and abs(bin_floor_force - weight) < .25 * weight)
        self._carton_stable_steps = self._carton_stable_steps + 1 if settled else 0
        self.carton_settled = self._carton_stable_steps >= ceil(SETTLE_S / self.dt)
        success = self._hold("placed", settled and (self.route == "direct" or self.donor_at_home), SETTLE_S)
        return success, {
            "rise_m": self.peak_rise, "stable_s": self._carton_stable_steps * self.dt,
            "placement_verified_s": self._consecutive["placed"] * self.dt,
            "donor_at_home": self.donor_at_home if self.route != "direct" else None,
            "donor_home_joint_error_deg": donor_home_joint_error_deg,
            "donor_home_opening_error_pct": donor_home_opening_error_pct,
            "grasped": self.grasped, "dual_grasp": self.dual_grasp, "can_release_donor": self.can_release_donor,
            "can_carry_donor": self.can_carry_donor, "can_regrasp_stage": self.can_regrasp_stage,
            "can_carry_receiver": self.can_carry_receiver,
            "handoff_interrupted": self.handoff_interrupted,
            "receiver_contact_before_handoff": self.receiver_contact_before_handoff,
            "receiver_ready": self.receiver_ready, "can_start_stage_transfer": self.can_start_stage_transfer,
            "stage_retreat_interrupted": self.stage_retreat_interrupted,
            "stage_carry_interrupted": self.stage_carry_interrupted,
            "can_stage_wait_donor": self.can_stage_wait_donor, "stage_receiver_ready": self.stage_receiver_ready,
            "receiver_contact_before_stage_pickup": self.receiver_contact_before_stage_pickup,
            "stage_arms_clear": stage_arms_clear, "stage_receiver_contact": self.stage_receiver_contact,
            "receiver_wait_joint_error_deg": receiver_wait_joint_error_deg,
            "receiver_wait_opening_error_pct": receiver_wait_opening_error_pct,
            "can_present": self.can_present, "stage_settled": self.stage_settled,
            "carried_to_stage": self.carried_to_stage, "stage_touchdown": self.stage_touchdown,
            "receiver_grasped": self.receiver_grasped, "carried_to_goal": self.over_goal,
            "place_error_m": float(place_error), "inside_bin": bool(inside_bin),
            "stage_error_m": None if stage_error is None else float(stage_error),
            "table_N": float(table_force), "bin_floor_N": float(bin_floor_force), "bin_wall_N": float(bin_wall_force),
            "digit_forces_N": {side: dict(zip(("thumb", "index", "middle"), values.tolist(), strict=True))
                               for side, values in zip(SIDES, digits, strict=True)},
            **dict(zip(("thumb_N", "index_N", "middle_N"), digits[self.donor].tolist(), strict=True)),
            "hand_forces_N": dict(zip(SIDES, hands.tolist(), strict=True)),
            "event_physics_steps": self.events.copy(),
        }
