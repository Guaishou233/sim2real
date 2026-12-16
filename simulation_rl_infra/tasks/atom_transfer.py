"""Plan the two ATOM hands together for direct, airborne and tabletop transfers."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from simulation_rl_infra.tasks.atom_clearance import arm_boxes, box_gap, checked_gap, static_boxes
from simulation_rl_infra.tasks.atom_reach import MAX_PINCH_WIDTH
from simulation_rl_infra.tasks.atom_motion import linear_grasps, path_cost, trajectory


@dataclass
class TransferPlan:
    route: str
    donor: int
    receiver: int
    waypoint: np.ndarray | None
    keyframes: list
    clearance_m: float
    receiver_strip_local: np.ndarray | None = None
    original_orientation: np.ndarray | None = None
    donor_home: np.ndarray | None = None
    donor_opening: float | None = None
    donor_home_opening: float = 100.
    receiver_wait_action: np.ndarray | None = None
    receiver_home: np.ndarray | None = None


def _pick(frames, side, path, grip, prefix=""):
    approach, grasp, lift = path
    for name, target, opening, duration in (
            ("approach", approach, 100, 1.8), ("descend", grasp, 100, .9),
            ("settle", grasp, 100, .3), ("close", grasp, grip, 1.25),
            ("squeeze", grasp, grip, .45), ("lift", lift, grip, 1.25),
            ("verify_lift", lift, grip, .45)):
        frames.append((prefix + name, side, target, opening, duration))


def _move(arm, source, destination, start_q, travel_z):
    """Solve intermediate pad positions with the existing in-hand orientation/offset."""
    high_source = np.r_[source[:2], travel_z]
    high_dest = np.r_[destination[:2], travel_z]
    path = []
    q = start_q
    previous = source
    for target in (high_source, high_dest, destination):
        count = int(np.ceil(np.linalg.norm(target - previous) / .055))
        if count:
            solution = arm._solve(np.linspace(previous, target, count + 1)[1:] + arm.grasp_offset,
                                  arm.grasp_tool, q, continuous=True)
            if solution is None:
                return None
            path.extend(solution)
            q = path[-1]
        previous = target
    return path or [q]


def _place(frames, arm, side, source_held, dest, q, grip, clearance_z, prefix=""):
    travel_z = max(source_held[2], dest[2] + .105, clearance_z)
    hover = np.r_[dest[:2], travel_z]
    transfer = _move(arm, source_held, hover, q, travel_z)
    if transfer is None:
        return False
    lower = _move(arm, hover, dest, transfer[-1], travel_z)
    if lower is None:
        return False
    frames.extend((prefix + "transfer", side, joint, grip, .60) for joint in transfer)
    frames.append((prefix + "transfer", side, transfer[-1], grip, .35))
    frames.extend((prefix + "lower", side, joint, grip, 1.25 / len(lower)) for joint in lower)
    frames.extend([(prefix + "touchdown", side, lower[-1], grip, .25),
                   (prefix + "release", side, lower[-1], 100, .80)])
    retreat = list(reversed([transfer[-1], *lower[:-1]]))
    frames.extend((prefix + "retreat", side, joint, 100, 1.1 / len(retreat)) for joint in retreat)
    return True


def _edge_grasps(pose, size, donor_origin, receiver_origin):
    """Reserve a separate thumb/index/middle contact strip at each end."""
    axes = Rotation.from_quat(pose[3:]).as_matrix()
    horizontal = [i for i in range(3) if i != np.argmax(abs(axes[2]))]
    pinch, long = sorted(horizontal, key=lambda i: size[i])
    # Index and middle pads are 18 mm apart transversely; include pad width
    # and an edge margin in each 36 mm contact strip.
    strip_half = .018
    shift = size[long] / 2 - strip_half
    if size[pinch] > MAX_PINCH_WIDTH or shift < strip_half + .003:
        return
    direction = axes[:, long].copy()
    direction[2] = 0.
    direction /= np.linalg.norm(direction)
    if (donor_origin - receiver_origin) @ direction < 0.:
        direction *= -1
    for sign in (1, -1):
        yield pinch, sign * shift * direction


def _exchange(donor, receiver, held, withdraw, reach, grip, approach_seconds=.35):
    return [
        ("receiver_approach", receiver, reach[0], 100, approach_seconds),
        ("receiver_descend", receiver, reach[1], 100, .9),
        ("receiver_close", receiver, reach[1], grip, 1.25),
        ("verify_dual_grasp", receiver, reach[1], grip, .45),
        ("donor_release", donor, held, 100, .85),
        ("donor_retreat", donor, withdraw, 100, .95),
        ("verify_receiver_hold", receiver, reach[1], grip, .45),
    ]


def _airborne(arms, parked, pose, size, dest, donor, receiver, waypoints, rim_z):
    giving, taking = arms[donor], arms[receiver]
    for pinch, offset in _edge_grasps(pose, size, giving.origin, taking.origin):
        outward = offset / np.linalg.norm(offset)
        # The O6 wrist camera and folded fingers extend past the palm. Spread
        # the wrists to opposite ends while keeping the pinch axes opposed.
        angle = np.deg2rad(30)
        separation = .065 * outward
        for donor_heading in (1, -1):
            pick = giving.grasp_plan(pose[:3], pose[3:], parked[donor], size, offset_w=offset,
                                     pinch_axis=pinch, heading_sign=donor_heading, splay=angle)
            if pick is None:
                continue
            for waypoint in waypoints:
                raised = pose[:3] + [0., 0., .105]
                carry = _move(giving, raised, waypoint, pick[-1], max(raised[2], waypoint[2]))
                if carry is None:
                    continue
                withdraw = giving._solve([waypoint + giving.grasp_offset + separation + [0., 0., .05]],
                                         giving.grasp_tool, carry[-1], continuous=True)
                if withdraw is None:
                    continue
                for receiver_heading in (1, -1):
                    reach = taking.grasp_plan(waypoint, pose[3:], parked[receiver], size, offset_w=-offset,
                                              pinch_axis=pinch, heading_sign=receiver_heading, splay=angle,
                                              approach_w=[0., 0., .05] - separation, lift=False)
                    if reach is None:
                        continue
                    dg, rg = giving.grasp_open_percent, taking.grasp_open_percent
                    frames = []
                    _pick(frames, donor, pick, dg, "donor_")
                    frames.extend(("handoff_transfer", donor, joint, dg, .60) for joint in carry)
                    frames.append(("handoff_transfer", donor, carry[-1], dg, .35))
                    frames.extend(_exchange(donor, receiver, carry[-1], withdraw[-1], reach, rg))
                    if _place(frames, taking, receiver, waypoint, dest, reach[1], rg, rim_z):
                        yield waypoint, frames


def _stage_legs(arms, donor, receiver, pose, size, dest, rim_z, waypoints, held_center,
                held_joints, grip, home, receiver_joints, pickup):
    for waypoint in waypoints:
        frames = list(pickup)
        if not _place(frames, arms[donor], donor, held_center, waypoint, held_joints, grip,
                      waypoint[2] + .105, "stage_"):
            continue
        # Open and lift clear before moving part-way back toward this arm's
        # own side. Save the remaining return for the receiver's pickup.
        retreat = frames[-1][2]
        clear = retreat + .45 * (home[:-1] - retreat)
        frames.extend([("stage_clear", donor, clear, 100., .9), ("verify_stage", donor, clear, 100., .65)])
        for _, suffix in _direct(arms[receiver], receiver_joints, np.r_[waypoint, pose[3:]],
                                 size, dest, receiver, rim_z, None, pick_prefix="receiver_"):
            yield waypoint, [*frames, *suffix]


def _staged(arms, parked, pose, size, dest, donor, receiver, waypoints, rim_z, donor_home):
    giving = arms[donor]
    for donor_heading in (1, -1):
        pick = giving.grasp_plan(pose[:3], pose[3:], parked[donor], size, heading_sign=donor_heading)
        if pick is None:
            continue
        pickup = []
        _pick(pickup, donor, pick, giving.grasp_open_percent, "donor_")
        yield from _stage_legs(arms, donor, receiver, pose, size, dest, rim_z, waypoints,
                               pose[:3] + [0., 0., .105], pick[-1], giving.grasp_open_percent,
                               donor_home, parked[receiver], pickup)


def _direct(arm, parked, pose, size, dest, receiver, rim_z, pickup_seed, *, pick_prefix=""):
    seeds = [parked] if pickup_seed is None else [np.asarray(pickup_seed), parked]
    contacts = [(None, None)]
    if pickup_seed is not None:
        # A slightly different landing can leave the centered hand grazing
        # the parked donor. Slide the receiving pinch ALONG the same faces,
        # keeping all three pads at least a half contact-strip from the ends.
        axes = Rotation.from_quat(pose[3:]).as_matrix()
        vertical = np.argmax(abs(axes[2]))
        pinch, long = sorted((i for i in range(3) if i != vertical), key=lambda i: size[i])
        shift = min(.012, size[long] / 2 - .018)
        if shift > .003:
            direction = axes[:, long].copy()
            direction[2] = 0.
            direction /= np.linalg.norm(direction)
            contacts.extend((sign * shift * direction, pinch) for sign in (1, -1))
    for seed in seeds:
        if seed.shape != parked.shape or not np.isfinite(seed).all():
            raise ValueError("Pickup IK seed must match the receiver's finite joint angles")
        for offset, pinch in contacts:
            for heading in (1, -1):
                pick = arm.grasp_plan(pose[:3], pose[3:], seed, size, heading_sign=heading,
                                      offset_w=offset, pinch_axis=pinch)
                if pick is None:
                    continue
                frames = []
                _pick(frames, receiver, pick, arm.grasp_open_percent, pick_prefix)
                if _place(frames, arm, receiver, pose[:3] + [0., 0., .105], dest, pick[-1],
                          arm.grasp_open_percent, rim_z):
                    yield None, frames


def _fixture_boxes(destination, size, orientation, inner, rim, wall, obstacles):
    boxes = [(p[:3], Rotation.from_quat(p[3:]).as_matrix(), s) for p, s in obstacles]
    if inner is not None:
        if rim is None:
            raise ValueError("bin_rim_z is required with bin_inner_xy")
        floor = destination[2] - abs(Rotation.from_quat(orientation).as_matrix()[2]) @ size / 2
        height = rim - floor
        if height <= 0:
            raise ValueError("Bin rim must be above its floor")
        for i in (0, 1):
            extent = np.r_[np.asarray(inner) + 2 * wall, height]
            extent[i] = wall
            for sign in (-1, 1):
                center = np.r_[destination[:2], floor + height / 2]
                center[i] += sign * (inner[i] + wall) / 2
                boxes.append((center, np.eye(3), extent))
    return boxes


def _handoff_home_variants(keyframes, donor_slice, home_action, *, start_phase="transfer", initial=None):
    """Return the empty hand during the receiver's carry, or first if paths conflict."""
    carry_start = next(i for i, (phase, _, _) in enumerate(keyframes) if phase == start_phase)
    prefix, placement = keyframes[:carry_start], keyframes[carry_start:]
    withdrawn = prefix[-1][1] if prefix else initial
    home_seconds = 1.5
    if sum(seconds for phase, _, seconds in placement if phase == start_phase) >= home_seconds:
        combined = prefix.copy()
        elapsed = 0.
        for phase, command, seconds in placement:
            elapsed += seconds
            command = command.copy()
            if elapsed < home_seconds:
                start = withdrawn[donor_slice]
                command[donor_slice] = start + (home_action - start) * (elapsed / home_seconds)
            else:
                command[donor_slice] = home_action
            combined.append((phase, command, seconds))
        yield combined
    if start_phase == "receiver_approach":
        # A tabletop pickup must overlap the donor's return. Try another
        # pickup pose if the coordinated path is obstructed.
        return

    parked = withdrawn.copy()
    parked[donor_slice] = home_action
    sequential = [*prefix, ("donor_return_home", parked, home_seconds)]
    for phase, command, seconds in placement:
        command = command.copy()
        command[donor_slice] = home_action
        sequential.append((phase, command, seconds))
    yield sequential


def _handoff_approach_variants(keyframes, receiver_slice, wait_action, *, carry_phase="handoff_transfer"):
    """Bring the open receiver to its waiting pose after the donor's verified lift."""
    start = next(i for i, (phase, _, _) in enumerate(keyframes) if phase == carry_phase)
    stop = next(i for i in range(start, len(keyframes)) if keyframes[i][0] != carry_phase)
    # The last donor keyframe is a stationary hold to settle the presentation.
    prefix = keyframes[:start]
    carry, hold = keyframes[start:stop - 1], keyframes[stop - 1]
    exchange = []
    for phase, command, seconds in keyframes[stop:]:
        if phase.startswith("stage_") or phase == "verify_stage":
            command = command.copy()
            command[receiver_slice] = wait_action
        exchange.append((phase, command, seconds))
    initial = prefix[-1][1][receiver_slice]
    wait_seconds = 1.8
    travel_seconds = sum(seconds for _, _, seconds in carry)
    combined = prefix.copy()
    elapsed = 0.
    for phase, command, seconds in carry:
        # On short carries slow both arms down together to respect the
        # receiver's approach time. Both follow the checked joint-space line.
        elapsed += seconds
        command = command.copy()
        command[receiver_slice] = initial + (wait_action - initial) * (elapsed / travel_seconds)
        combined.append((phase, command, seconds * max(1., wait_seconds / travel_seconds)))
    waiting = hold[1].copy()
    waiting[receiver_slice] = wait_action
    settled = (hold[0], waiting, hold[2])
    if travel_seconds:
        yield [*combined, settled, *exchange]

    if carry_phase == "stage_transfer":
        return
    # When the swept paths conflict, leave the receiver at home during the
    # donor's carry. Move it to the same waiting pose while the donor holds.
    donor_only = [("handoff_carry_alone", command, seconds) for _, command, seconds in (*carry, hold)]
    yield [*prefix, *donor_only, (hold[0], waiting, wait_seconds), settled, *exchange]


def _clear_pick_approach(arm, sl, initial, frames, pose, size):
    """Keep the entire open hand clear until intentional descent."""
    phase, goal, duration = frames[0]
    if phase not in ("approach", "donor_approach", "receiver_approach"):
        return frames
    model = arm_boxes(arm.side)
    target = [(pose[:3], Rotation.from_quat(pose[3:]).as_matrix(), size)]
    for raise_deg in (0., 8., 14., 20., 26., 32.):
        prefix = [frames[0]]
        if raise_deg:
            mid = .5 * (initial + goal)
            mid[sl][0] -= raise_deg
            prefix = [(phase, mid, duration / 2), (phase, goal, duration / 2)]
        points = trajectory(initial, prefix, 1/120)
        q = np.vstack([initial[sl], *(x[sl] for _, x in points)])
        geom, _ = model.world_boxes(q, arm.base_position, arm.rotation)
        if checked_gap(geom, static_boxes(target, len(q)), model.hulls, threshold=.006) >= .006:
            return [*prefix, *frames[1:]]
    return None


def _program(arms, slices, initial, frames, fixtures, pose, size, donor, receiver, tabletop=None,
             already_held=False, return_home=None, idle_home=None, receiver_wait=None, stage=False):
    keyframes = []
    current = initial.copy()
    for phase, side, q, grip, seconds in frames:
        command = current.copy()
        command[slices[side]] = [*q, grip]
        if idle_home is not None:
            command[slices[1 - receiver]] = idle_home
        keyframes.append((phase, command, seconds))
        current = command
    keyframes.append(("verify_place", current, 1.0))
    if not already_held and keyframes[0][0] in ("approach", "donor_approach", "receiver_approach"):
        picking = receiver if stage else donor
        keyframes = _clear_pick_approach(arms[picking], slices[picking], initial, keyframes, pose, size)
        if keyframes is None:
            return None
    approaches = ((keyframes,) if receiver_wait is None else _handoff_approach_variants(
        keyframes, slices[receiver], receiver_wait, carry_phase="stage_transfer" if stage else "handoff_transfer"))
    for approach in approaches:
        returns = ((approach,) if return_home is None else _handoff_home_variants(
            approach, slices[donor], return_home, start_phase="receiver_approach" if stage else "transfer", initial=initial))
        for candidate in returns:
            candidate = linear_grasps(arms, slices, initial, candidate, donor, receiver)
            if candidate is None:
                continue
            clearance = _trajectory_clearance(arms, slices, initial, candidate, fixtures, pose, size,
                                              donor, receiver, tabletop, already_held)
            if clearance is not None:
                return candidate, clearance
    return None


def _stage_wait_actions(arm, donor_arm, receiver_start, approach):
    for fraction in (.6, .4, .75, .25):
        yield np.r_[receiver_start[:-1] + fraction * (approach - receiver_start[:-1]), 100.]
    # A straight joint interpolation can block the donor's wrist as it withdraws.
    # Try a waiting pose toward the receiver's own side of the table instead.
    states = np.stack((receiver_start, np.r_[approach, 100.]))
    _, palms = arm_boxes(arm.side).world_boxes(states, arm.base_position, arm.rotation)
    start, end = palms[:, :3, 3] + palms[:, :3, :3] @ arm.pad
    lateral = arm.origin - donor_arm.origin
    lateral[2] = 0.
    lateral /= np.linalg.norm(lateral)
    rotations = Slerp([0., 1.], Rotation.from_matrix(palms[:, :3, :3]))
    for fraction in (.35, .55):
        waiting_pad = start + fraction * (end - start) + .10 * lateral
        path = arm._solve([waiting_pad], rotations(fraction), receiver_start[:-1])
        if path is not None:
            yield np.r_[path[0], 100.]


def _stage_program(arms, slices, initial, frames, fixtures, pose, size, donor, receiver, tabletop, waypoint,
                   donor_home, receiver_start, *, already_held=False):
    approach = next(q for phase, _, q, _, _ in frames if phase == "receiver_approach")
    for wait in _stage_wait_actions(arms[receiver], arms[donor], receiver_start, approach):
        program = _program(arms, slices, initial, frames, fixtures, pose, size, donor, receiver, tabletop,
                           already_held=already_held, return_home=donor_home, receiver_wait=wait, stage=True)
        if program is not None:
            keyframes, gap = program
            return TransferPlan("stage", donor, receiver, waypoint, keyframes, gap, receiver_wait_action=wait,
                                donor_home=donor_home[:-1].copy(), donor_home_opening=donor_home[-1],
                                receiver_home=receiver_start.copy())
    return None


def _trajectory_clearance(arms, slices, initial, keyframes, fixtures, pose, size, donor, receiver,
                          tabletop, already_held):
    """Sample the interpolated controller path, including all approach ticks."""
    samples = trajectory(initial, keyframes, 1/120, screen=True)
    phases = ["start", *(name for name, _ in samples)]
    joint_samples = np.vstack([initial, *(q for _, q in samples)])
    arm_geometry = []
    models = [arm_boxes(a.side) for a in arms]
    for arm, sl, model in zip(arms, slices, models, strict=True):
        commands = joint_samples[:, sl]
        if hasattr(arm, "lower"):
            radians = np.deg2rad(commands[:, :7])
            if np.any(radians < arm.lower - 1e-5) or np.any(radians > arm.upper + 1e-5):
                return None
        boxes, palm = model.world_boxes(commands, arm.base_position, arm.rotation)
        arm_geometry.append((boxes, palm))
        centers, axes, halves = boxes
        if not already_held and phases[1] in ("approach", "donor_approach", "receiver_approach"):
            approach = np.isin(phases, ("start", phases[1]))
            target = static_boxes([(pose[:3], Rotation.from_quat(pose[3:]).as_matrix(), size)], approach.sum())
            if checked_gap((centers[approach], axes[approach], halves), target, model.hulls, threshold=.006) < .006:
                return None
        if not model.clears_torso(boxes, arm.base_position, arm.rotation).all():
            return None
        if tabletop is not None:
            # Conservative XY envelope of the supporting surface. A grasp
            # permits fingertips to brush the worktop; keep the rigid wrist,
            # elbow, shoulder, cameras and palm above the slab.
            xy = tabletop.triangles_xy.reshape(-1, 2)
            slab = [(np.r_[.5 * (xy.min(0) + xy.max(0)), tabletop.height - .025],
                     np.eye(3), np.r_[np.ptp(xy, axis=0), .05])]
            solid = model.solid_arm
            relevant = (centers[:, solid], axes[:, solid], halves[solid])
            shapes = [model.hulls[i] for i in np.flatnonzero(solid)]
            if checked_gap(relevant, static_boxes(slab, len(joint_samples)), shapes) < .002:
                return None
    clearance = checked_gap(arm_geometry[0][0], arm_geometry[1][0], models[0].hulls, models[1].hulls, .006)
    if clearance < .006:
        return None
    if fixtures:
        fixed = static_boxes(fixtures, len(joint_samples))
        if any(checked_gap(boxes, fixed, model.hulls) < .002
               for (boxes, _), model in zip(arm_geometry, models, strict=True)):
            return None
    stage_regrasp = "receiver_approach" in phases and "verify_dual_grasp" not in phases
    if fixtures or "verify_receiver_hold" in phases or stage_regrasp:
        # Carry the carton using FK of the hand that physically picked it up.
        # Transfer ownership at the receiver's close, and release on supports.
        world_object = np.eye(4)
        world_object[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        world_object[:3, 3] = pose[:3]
        owner = donor if already_held else None
        local_object = np.linalg.inv(arm_geometry[donor][1][0]) @ world_object if already_held else None
        load_path = []
        for t, phase in enumerate(phases):
            if owner is not None:
                world_object = arm_geometry[owner][1][t] @ local_object
            grasp = {"close": receiver, "donor_close": donor, "receiver_close": receiver}.get(phase)
            if grasp is not None and owner != grasp:
                owner = grasp
                local_object = np.linalg.inv(arm_geometry[owner][1][t]) @ world_object
            if phase in ("release", "stage_release"):
                owner = None
            load_path.append(world_object)
        objects = np.asarray(load_path)
        carried = (objects[:, None, :3, 3], objects[:, None, :3, :3], size[None] / 2)
        if fixtures and box_gap(carried, fixed, threshold=.002) < .002:
            return None
        # The awaiting hand is still open. Screen its entire swept geometry
        # against the donor's moving load, including the final pose correction.
        if "verify_receiver_hold" in phases:
            waiting = np.isin(phases, ("handoff_carry_alone", "handoff_transfer", "receiver_approach"))
        elif stage_regrasp:
            waiting = np.arange(len(phases)) < phases.index("receiver_descend")
        else:
            waiting = None
        if waiting is not None and waiting.any():
            waiting[:-1] |= waiting[1:]  # Include the starting sample of each swept segment.
            centers, axes, halves = arm_geometry[receiver][0]
            if checked_gap((centers[waiting], axes[waiting], halves),
                           (carried[0][waiting], carried[1][waiting], carried[2]),
                           models[receiver].hulls, threshold=.006) < .006:
                return None
        if "verify_stage" in phases:
            pad_path = arm_geometry[receiver][1]
            pads = pad_path[:, :3, 3] + pad_path[:, :3, :3] @ arms[receiver].pad
            carry_start = next(i for i, p in enumerate(phases) if p in ("stage_transfer", "stage_carry_alone"))
            settled = phases.index("verify_stage")
            landing = objects[settled, :3, 3]
            if np.linalg.norm(pads[settled] - landing) >= np.linalg.norm(pads[carry_start-1] - landing) - .005:
                return None
        if "verify_receiver_hold" in phases or stage_regrasp:
            # Once separated, the empty hand must clear the moving carton as
            # well as the other arm, including during the return to rest.
            if stage_regrasp:
                start = phases.index("stage_clear") if "stage_clear" in phases else 0
            else:
                start = phases.index("verify_receiver_hold")
            centers, axes, halves = arm_geometry[donor][0]
            if checked_gap((centers[start:], axes[start:], halves),
                           (carried[0][start:], carried[1][start:], carried[2]), models[donor].hulls) < .002:
                return None
    return clearance


def plan_transfer(arms, arm_slices, initial, pose, size, destination, receiver, *,
                  handoff_centers=(), stage_centers=(), allow_direct=True, allow_handoff=True,
                  bin_rim_z=None, bin_inner_xy=None, bin_wall_thickness=.006, obstacles=(), tabletop=None,
                  pickup_seed=None, idle_home=None, returning_donor_home=None, home=None):
    """Choose the first feasible ordered route for this particular bin and receiver.

    All centers are world XYZ resting/held carton centers. Obstacles are
    (XYZ + XYZW pose, full XYZ dimensions) pairs of stationary distractors.
    A measured regrasp may warm-start IK from its nominal receiver approach
    and keep commanding the other hand's original episode home.
    Every candidate is still screened from the real initial arm states.
    """
    initial = np.asarray(initial, dtype=float)
    pose, size, destination = map(np.asarray, (pose, size, destination))
    donor = 1 - receiver
    parked = [initial[sl][:-1] for sl in arm_slices]
    donor_home = (initial if home is None else home)[arm_slices[donor]].copy()
    half_height = abs(Rotation.from_quat(pose[3:]).as_matrix()[2]) @ size / 2
    rim_z = destination[2] if bin_rim_z is None else bin_rim_z + half_height + .025
    fixtures = _fixture_boxes(destination, size, pose[3:], bin_inner_xy, bin_rim_z, bin_wall_thickness, obstacles)
    routes = []
    if allow_direct:
        routes.append(("direct", receiver, _direct(arms[receiver], parked[receiver], pose, size,
                                                   destination, receiver, rim_z, pickup_seed,
                                                   pick_prefix="receiver_" if returning_donor_home is not None else "")))
        if pickup_seed is None:
            # A locally valid grasp can force the elbow through the torso
            # later in the carry. Re-seed the full route, never the start state.
            sign = 1. if receiver == 0 else -1.
            alternative_seeds = (
                np.array([20., 25.*sign, 20.*sign, 0., -35.*sign, 15., -25.*sign]),
                np.array([0., 45.*sign, -20.*sign, -49., -20.*sign, 0., 0.]),
            )
            routes.append(("direct", receiver, (candidate for seed in alternative_seeds
                for candidate in _direct(arms[receiver], seed, pose, size, destination, receiver, rim_z, None))))
    exchange = tuple(np.asarray(p) for p in handoff_centers)
    if allow_handoff and exchange:
        routes.append(("handoff", donor, _airborne(arms, parked, pose, size, destination, donor,
                                                  receiver, exchange, rim_z)))
    stages = tuple(np.asarray(p) for p in stage_centers)
    if stages:
        routes.append(("stage", donor, _staged(arms, parked, pose, size, destination, donor,
                                              receiver, stages, rim_z, donor_home)))
    direct_proposed = False
    for priority, (route, first, candidates) in enumerate(routes):
        if priority and route == "direct" and not direct_proposed:
            continue
        best = None
        best_cost = np.inf
        for waypoint, frames in candidates:
            if route == "direct":
                direct_proposed = True
            if route == "stage":
                plan = _stage_program(arms, arm_slices, initial, frames, fixtures, pose, size, donor, receiver,
                                      tabletop, waypoint, donor_home, initial[arm_slices[receiver]])
                if plan is not None:
                    return plan
                continue
            wait_action = None
            if route == "handoff":
                wait_action = next(np.r_[q, grip] for phase, _, q, grip, _ in frames if phase == "receiver_approach")
            returning = returning_donor_home is not None
            program = _program(arms, arm_slices, initial, frames, fixtures, pose, size, donor if returning else first,
                               receiver, tabletop, return_home=donor_home if route == "handoff" else returning_donor_home,
                               idle_home=idle_home if route == "direct" else None, receiver_wait=wait_action,
                               stage=returning)
            if program is not None:
                keyframes, gap = program
                plan = TransferPlan(route, first, receiver, waypoint, keyframes, gap)
                if route == "handoff":
                    strip = arms[receiver].grasp_offset.copy()
                    strip[2] = 0.
                    plan.receiver_strip_local = Rotation.from_quat(pose[3:]).inv().apply(strip)
                    plan.original_orientation = pose[3:].copy()
                    plan.donor_home = donor_home[:-1].copy()
                    plan.donor_opening = arms[donor].grasp_open_percent
                    plan.donor_home_opening = donor_home[-1]
                    plan.receiver_wait_action = wait_action
                    plan.receiver_home = initial[arm_slices[receiver]].copy()
                if not keyframes or returning:
                    return plan
                score = path_cost(arms, arm_slices, initial, keyframes, gap)
                if best is not None:
                    return plan if score < best_cost else best
                best, best_cost = plan, score
        if best is not None:
            return best
    return None


def _measured_pad(arm, state):
    arm._update_frame()
    _, palms = arm_boxes(arm.side).world_boxes(state[None], arm.base_position, arm.rotation)
    tool = Rotation.from_matrix(palms[0, :3, :3])
    return tool, palms[0, :3, 3] + tool.apply(arm.pad)


def plan_handoff_reception(arms, arm_slices, state, measured_pose, size, destination, original_plan, *,
                           bin_rim_z, bin_inner_xy, tabletop=None, obstacles=(), bin_wall_thickness=.006):
    """Re-fit the reserved receiver grip to a carton still held in the donor's hand."""
    plan = original_plan
    state, pose, size, dest = map(np.asarray, (state, measured_pose, size, destination))
    rotation = Rotation.from_quat(pose[3:])
    if (plan.route != "handoff" or plan.receiver_strip_local is None
            or plan.donor_home is None or plan.donor_opening is None or
            np.linalg.norm(pose[:3] - plan.waypoint) > .050 or
            (rotation * Rotation.from_quat(plan.original_orientation).inv()).magnitude() > np.deg2rad(25)):
        return None
    donor, receiver = plan.donor, plan.receiver
    giving, taking = arms[donor], arms[receiver]
    giving_state, taking_state = state[arm_slices[donor]], state[arm_slices[receiver]]
    donor_tool, donor_pad = _measured_pad(giving, giving_state)
    strip = rotation.apply(plan.receiver_strip_local)
    # Keep this same longitudinal end, even if the box has shifted in the donor hand.
    receiver_out = strip.copy()
    receiver_out[2] = 0.
    receiver_out /= np.linalg.norm(receiver_out)
    axes = rotation.as_matrix()
    vertical = np.argmax(abs(axes[2]))
    pinch = min((i for i in range(3) if i != vertical), key=lambda i: size[i])
    withdrawn = giving._solve([donor_pad - .065 * receiver_out + [0., 0., .05]],
                              donor_tool, giving_state[:-1], continuous=True)
    if withdrawn is None:
        return None
    carry_height = bin_rim_z + abs(axes[2]) @ size / 2 + .025
    fixtures = _fixture_boxes(dest, size, pose[3:], bin_inner_xy, bin_rim_z, bin_wall_thickness, obstacles)
    # If slip pushes a wrist onto a joint limit, try moving only the
    # pre-contact waypoint. Keep the final grip strip and opposing faces.
    for heading, shift in ((1, 0.), (-1, 0.), (1, .007), (-1, .007),
                           (1, .014), (-1, .014), (1, -.008), (-1, -.008)):
        approach = .065 * receiver_out + [0., 0., .05]
        if shift:
            approach += shift * (taking.rotation.apply([0., 1., 0.]) - [0., 0., 1.])
        reach = taking.grasp_plan(pose[:3], pose[3:], taking_state[:-1], size, offset_w=strip,
                                  pinch_axis=pinch, heading_sign=heading, splay=np.deg2rad(30),
                                  approach_w=approach, lift=False)
        if (reach is None or np.max(abs(reach[0] - taking_state[:-1])) > 45.
                or np.max(abs(reach[1] - reach[0])) > 60.):
            continue
        grip = taking.grasp_open_percent
        # Preserve the loaded servo target across the measured-pose replan.
        frames = [("receiver_approach", donor, giving_state[:-1], plan.donor_opening, .008)]
        # The waiting hand normally needs only a short correction for carton slip.
        # Smoothstep peak speed is 1.5 times its average segment speed.
        approach_seconds = max(.30, float(np.max(np.abs(reach[0] - taking_state[:-1]))) / 45.)
        frames.extend(_exchange(donor, receiver, giving_state[:-1], withdrawn[-1], reach, grip, approach_seconds))
        if _place(frames, taking, receiver, pose[:3], dest, reach[1], grip, carry_height):
            program = _program(arms, arm_slices, state, frames, fixtures, pose, size, donor, receiver,
                               tabletop=tabletop, already_held=True,
                               return_home=np.r_[plan.donor_home, plan.donor_home_opening])
            if program is not None:
                return program
    return None

def plan_held_staging(arms, arm_slices, state, measured_pose, size, destination, original_plan, *,
                      stage_centers, bin_rim_z, bin_inner_xy, tabletop=None, obstacles=(), bin_wall_thickness=.006):
    """Redirect a physically held carton onto the table before the receiver engages.

    The caller must verify live donor grip, absence of support and receiver contact,
    and the presentation phase. Start from the measured joint and carton poses.
    """
    plan = original_plan
    if plan.route != "handoff" or plan.donor_home is None or plan.donor_opening is None:
        return None
    state, pose, size, dest = map(np.asarray, (state, measured_pose, size, destination))
    donor, receiver = plan.donor, plan.receiver
    giving = arms[donor]
    giving_state, taking_state = state[arm_slices[donor]], state[arm_slices[receiver]]
    tool, pad_center = _measured_pad(giving, giving_state)
    # The measured palm–carton transform reflects any slip during presentation.
    # Maintain its orientation and offset until the carton touches the table.
    giving.grasp_tool = tool
    giving.grasp_offset = pad_center - pose[:3]
    half_height = abs(Rotation.from_quat(pose[3:]).as_matrix()[2]) @ size / 2
    nominal_height = abs(Rotation.from_quat(plan.original_orientation).as_matrix()[2]) @ size / 2
    height_change = half_height - nominal_height
    dest = dest + [0., 0., height_change]
    waypoints = [np.r_[point[:2], tabletop.height + half_height if tabletop is not None
                       else point[2] + height_change] for point in stage_centers]
    fixtures = _fixture_boxes(dest, size, pose[3:], bin_inner_xy, bin_rim_z, bin_wall_thickness, obstacles)
    # Reinstate the loaded tendon setpoint rather than commanding the measured
    # jaw opening, which would relax the squeeze at the start of the carry.
    # Earlier plans kept the receiver parked throughout presentation and did
    # not save its initial pose. Verify that same measured parking pose.
    home = taking_state.copy() if plan.receiver_home is None else plan.receiver_home
    holding = [("stage_receiver_retreat", donor, giving_state[:-1], plan.donor_opening, .008)]
    if plan.receiver_home is not None:
        holding.append(("stage_receiver_retreat", receiver, home[:-1], home[-1], 1.8))
    holding.append(("stage_receiver_retreat", receiver, home[:-1], home[-1], .35))
    candidates = _stage_legs(arms, donor, receiver, pose, size, dest, bin_rim_z + half_height + .025,
                             waypoints, pose[:3], giving_state[:-1], plan.donor_opening,
                             np.r_[plan.donor_home, plan.donor_home_opening], home[:-1], holding)
    for point, frames in candidates:
        result = _stage_program(arms, arm_slices, state, frames, fixtures, pose, size, donor, receiver,
                                tabletop, point, np.r_[plan.donor_home, plan.donor_home_opening], home,
                                already_held=True)
        if result is not None:
            return result
    return None


def pickup_retreat(arms, slices, state, pose, size, destination, plan, history, *,
                   bin_rim_z, bin_inner_xy, tabletop, obstacles):
    """Back out along the just-executed open-hand stroke, then reobserve."""
    moving = history[-1][0].removeprefix("donor_")
    phase = "approach" if moving == "approach" else "descend"
    path = [q for name, q in history if name.removeprefix("donor_") == phase]
    if not path:
        return None
    # In descent, retrace to hover. For a premature sweep, back out only
    # partway. Never command the carton or infer a successful contact.
    count = len(path) if phase == "descend" else min(len(path), 72)
    commands = path[-count:][::-1]
    knots = commands[::16] + [commands[-1]]
    frames = [("pickup_retreat", q, .95 / len(knots)) for q in knots]
    frames.append(("pickup_recheck", knots[-1], .30))
    for arm in arms:
        arm._update_frame()
    fixtures = _fixture_boxes(destination, size, pose[3:], bin_inner_xy, bin_rim_z, .006, obstacles)
    gap = _trajectory_clearance(arms, slices, state, frames, fixtures, pose, size,
                                plan.donor, plan.receiver, tabletop, False)
    return frames if gap is not None else None
