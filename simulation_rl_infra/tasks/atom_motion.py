"""ATOM joint paths. Use the same curve for geometry validation and playback."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from .atom_clearance import arm_boxes

# Per-joint limits for the scripted reference (deg/s, deg/s², deg/s³).
LIMITS = np.array([100., 360., 5000.])
ARM = np.r_[0:7, 8:15]


def _progress(u, ramp):
    """Integral of a raised-cosine velocity ramp, cruise and symmetric braking."""
    edge = np.minimum(u, 1. - u)
    s = np.where(edge < ramp, .5 * (edge - ramp / np.pi * np.sin(np.pi * edge / ramp)),
                 edge - .5 * ramp) / (1. - ramp)
    return np.where(u > .5, 1. - s, s)


@lru_cache(maxsize=1)
def joint_bounds():
    """Authored joint limits in action order, including both tendon channels."""
    from pxr import Usd
    from simulation_rl_infra.robots import get_robot_asset

    asset = get_robot_asset("atom_bi")
    stage = Usd.Stage.Open(asset.urdf_or_usd_path)
    joints = stage.GetDefaultPrim().GetChild("Physics")
    result = []
    for side in ("left", "right"):
        for name in getattr(asset, side + "_arm_joints"):
            prim = joints.GetChild(name)
            result.append([prim.GetAttribute("physics:" + limit + "Limit").Get()
                           for limit in ("lower", "upper")])
        result.append([0., 100.])
    return np.array(result).T


def _bounded_curve(knots, points, s, channel):
    """Use a C2 monotone Hermite curve only where a cubic leaves a joint limit."""
    values = CubicSpline(knots, points, axis=0, bc_type="natural")(s)
    lo, hi = joint_bounds()[:, channel]
    outside = np.any((values < lo - 1e-6) | (values > hi + 1e-6), axis=0)
    for col in np.flatnonzero(outside):
        y = points[:, col]
        slope = np.diff(y) / np.diff(knots)
        a, b = slope[:-1], slope[1:]
        # The harmonic mean is bounded by 2 times either secant. With
        # zero knot accelerations all six Bezier controls stay ordered.
        inner = np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=a * b > 0.)
        tangent = np.r_[slope[0], inner, slope[-1]]
        data = np.column_stack([y, tangent, np.zeros_like(y)])
        values[:, col] = BPoly.from_derivatives(knots, data)(s)
    return values


def _block(points, seconds, dt):
    delta = np.diff(points, axis=0)
    # Chord length prevents a tiny vertical correction taking as long as a
    # full carry segment. Keep repeated endpoints as deliberate holds outside.
    spans = np.linalg.norm(delta, axis=1)
    steps = max(1, int(np.ceil(seconds / dt)))
    if not np.any(spans):
        return np.broadcast_to(points[-1], (steps, points.shape[1])).copy()
    knots = np.r_[0., np.cumsum(spans)] / spans.sum()
    ramp = min(.5, max(.16, .6 / seconds))
    while True:
        u = np.linspace(0., 1., steps + 1)
        q = _bounded_curve(knots, points, _progress(u, ramp), slice(None))
        q[0], q[-1] = points[0], points[-1]
        # Do not overshoot a parked hand or change grip on a loaded hand.
        for begin in (0, 8):
            still = np.flatnonzero(np.any(delta[:, begin:begin+8], axis=1))
            if len(still) and still[-1] + 1 < len(spans):
                end = still[-1] + 1
                seg = slice(begin, begin + 8)
                sub = knots[end] * _progress(np.minimum(u / knots[end], 1.), ramp)
                q[:, seg] = _bounded_curve(knots[:end+1], points[:end+1, seg], sub, seg)
                q[u >= knots[end], seg] = points[-1, seg]
        if not np.any(delta[:, ARM]):
            return q[1:]
        # Include stationary boundary samples when measuring the discrete
        # reference derivatives. Retiming does not change the geometric curve.
        v = np.pad(q[:, ARM], ((2, 2), (0, 0)), mode="edge")
        scale = 1.
        for order, bound in enumerate(LIMITS, 1):
            v = np.diff(v, axis=0) / dt
            scale = max(scale, (np.abs(v).max() / bound) ** (1 / order))
        if scale <= 1.00001:
            return q[1:]
        steps = int(np.ceil(steps * scale * 1.01))


def trajectory(initial, keyframes, dt, *, screen=False):
    """One time law per uninterrupted move. Split at gates and stationary holds."""
    current = np.asarray(initial, dtype=float)
    out = []
    i = 0
    while i < len(keyframes):
        phase, end, duration = keyframes[i]
        i += 1
        points = [current, end]
        if np.max(np.abs(current - end)) > 1.e-5 and duration > .01:
            while i < len(keyframes):
                name, goal, seconds = keyframes[i]
                if name != phase or np.max(np.abs(goal - points[-1])) <= 1.e-5 or seconds <= .01:
                    break
                points.append(goal)
                duration += seconds
                i += 1
        samples = _block(np.asarray(points, dtype=float), duration, dt)
        if screen:
            # Keep all approach and descent ticks. Else sample at <= 2°
            # accumulated motion, always retaining the phase endpoint.
            if not phase.endswith(("approach", "descend")):
                travel = np.abs(np.diff(samples, axis=0, prepend=current[None])).max(axis=1).cumsum()
                ids = np.r_[np.flatnonzero(np.diff(np.floor(travel / 1.5))) + 1, len(samples)-1]
                samples = samples[np.unique(ids)]
        out.extend((phase, q) for q in samples)
        current = np.asarray(points[-1])
    return out


def palms(arm, actions):
    return arm_boxes(arm.side).world_boxes(actions, arm.base_position, arm.rotation)[1]


def _line(arm, start, goal):
    """Correct intermediate joints onto a line in pad space, fixing both ends."""
    frames = palms(arm, np.stack([start, goal]))
    tips = frames[:, :3, 3] + frames[:, :3, :3] @ arm.pad
    n = max(1, int(np.ceil(np.linalg.norm(tips[1] - tips[0]) / .010)))
    if n <= 1:
        return np.empty((0, 7))
    u = np.arange(1, n) / n
    orient = Slerp([0, 1], Rotation.from_matrix(frames[:, :3, :3]))(u)
    target = np.linspace(*tips, n + 1)[1:-1] - orient.apply(arm.pad)
    local = arm.rotation.inv()
    pos = local.apply(target - arm.base_position)
    rot = (local * orient).as_matrix()
    q = np.linspace(start[:7], goal[:7], n + 1)[1:-1]
    return arm.refine_line(q, pos, rot)


def linear_grasps(arms, slices, initial, frames, donor, receiver):
    """Refine only loaded / near-contact strokes; no extra stop at IK knots."""
    result = []
    current = initial
    for phase, goal, seconds in frames:
        if phase in ("descend", "lift", "donor_descend", "donor_lift", "receiver_descend", "receiver_lift"):
            side = receiver if phase.startswith("receiver") else donor
            sl = slices[side]
            delta = np.abs(goal[sl][:7] - current[sl][:7]).max()
            if delta > 60.:
                return None
            if delta > 5.:
                path = _line(arms[side], current[sl], goal[sl])
                if path is None:
                    return None
                seconds /= len(path) + 1
                for j, q in enumerate(path, 1):
                    command = current + (goal-current) * (j / (len(path) + 1))
                    command[sl][:7] = q
                    result.append((phase, command, seconds))
        result.append((phase, goal, seconds))
        current = goal
    return result


def path_cost(arms, slices, initial, frames, gap):
    """Compare complete feasible programs, including both arms and retreats."""
    samples = trajectory(initial, frames, 1/120, screen=True)
    q = np.vstack([initial, *(a for _, a in samples)])
    cost = .001 / max(.006, gap)
    for arm, sl in zip(arms, slices, strict=True):
        moves = np.abs(np.diff(q[:, sl][:, :7], axis=0))
        if not moves.any():
            continue
        fk = palms(arm, q[:, sl])
        rot = Rotation.from_matrix(fk[:, :3, :3])
        angle = (rot[1:] * rot[:-1].inv()).magnitude().sum()
        travel = np.linalg.norm(np.diff(fk[:, :3, 3], axis=0), axis=1).sum()
        cost += travel + .07 * angle + .00065 * moves.sum() + .001 * moves.sum(axis=0).max()
    return cost
