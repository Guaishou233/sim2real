"""Plan a top-down pick and place once at reset, in Piper's absolute joint-action units."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from simulation_rl_infra.paths import piper_asset_dir


# link6's +Z runs from the wrist toward the tips. The opposing finger pads
# straddle this point in the single Piper USD at zero jaw opening.
PAD_CENTER_Z_M = 0.125
# Center of the opposing pads sits 28.5 mm below the top of a nominal 93 mm box.
PAD_DEPTH_BELOW_TOP_M = 0.0285
NOMINAL_SIZE_XYZ_M = (0.093, 0.176, 0.045)
NOMINAL_QUAT_XYZW = (0., np.sqrt(0.5), 0., np.sqrt(0.5))


@dataclass(frozen=True)
class PickPlacePlan:
    actions: np.ndarray
    phases: tuple[str, ...]
    offset_xy_m: np.ndarray
    alignment_point_w: np.ndarray
    tcp_targets_w: np.ndarray
    tcp_target_quats_xyzw: np.ndarray
    phase_progress: np.ndarray


@lru_cache(maxsize=1)
def _piper_joints():
    urdf = ElementTree.parse(piper_asset_dir() / "piper_gripper.urdf")
    origins, axes, lower, upper = [], [], [], []
    for index in range(1, 7):
        joint = urdf.find(f"joint[@name='joint{index}']")
        origin = joint.find("origin").attrib
        transform = np.eye(4)
        angles = np.fromstring(origin["rpy"], sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
        transform[:3, 3] = np.fromstring(origin["xyz"], sep=" ")
        origins.append(transform)
        axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
        limit = joint.find("limit").attrib
        lower.append(float(limit["lower"]))
        upper.append(float(limit["upper"]))
    return origins, np.asarray(axes), np.asarray(lower), np.asarray(upper)


def _pad_pose(q):
    origins, axes, _, _ = _piper_joints()
    # The IK solver evaluates one pose; trajectory recording evaluates a batch.
    q = np.asarray(q)
    rotvecs = axes * q[..., None]
    rotations = Rotation.from_rotvec(rotvecs.reshape(-1, 3)).as_matrix().reshape(*q.shape, 3, 3)
    frame = np.broadcast_to(np.eye(4), (*q.shape[:-1], 4, 4))
    for index, origin in enumerate(origins):
        frame = frame @ origin
        rotation = frame[..., :3, :3] @ rotations[..., index, :, :]
        frame[..., :3, :3] = rotation
    frame[..., :3, 3] += frame[..., :3, 2] * PAD_CENTER_Z_M
    return frame


def planned_tcp_poses(actions, *, base_position_w, base_quat_xyzw):
    """World pad-center XYZ and xyzw for commanded joint angles, including older replays."""
    actions = np.asarray(actions, dtype=float)
    if actions.ndim != 2 or actions.shape[1] != 7 or not actions.size or not np.isfinite(actions).all():
        raise ValueError("expected a finite, nonempty Nx7 array of Piper joint actions")
    pose = _pad_pose(np.deg2rad(actions[:, :6]))
    base = Rotation.from_quat(base_quat_xyzw)
    xyz = base.apply(pose[:, :3, 3]) + np.asarray(base_position_w)
    quat = (base * Rotation.from_matrix(pose[:, :3, :3])).as_quat()
    return xyz, quat


def _box_grasp_frame(size, quat):
    """Find the narrow horizontal box axis in the settled USD pose."""
    from simulation_rl_infra.robots import get_robot_asset

    size = np.asarray(size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("object_size_xyz_m must contain three positive local dimensions")
    axes = Rotation.from_quat(quat).as_matrix()
    upright = np.argmax(np.abs(axes[2]))
    short_axis = min((i for i in range(3) if i != upright), key=lambda i: size[i])
    narrow = axes[:2, short_axis].copy()
    narrow /= np.linalg.norm(narrow)
    # Opposed jaws have a 180 degree symmetry. Keep the same wrist branch across
    # equivalent CAD orientations (the nominal box's narrow axis points along +X).
    if narrow[0] < 0:
        narrow *= -1
    along = np.array([-narrow[1], narrow[0]])
    horizontal = np.column_stack([narrow, along])
    width = np.abs(narrow @ axes[:2]) @ size
    height = np.abs(axes[2]) @ size
    gripper = get_robot_asset("piper_uni")
    aperture = sum(abs(gripper.gripper_open[name] - closed) for name, closed in gripper.gripper_close.items())
    if width >= aperture:
        raise ValueError(f"Box width {width:.4f} m exceeds the open jaw aperture {aperture:.4f} m")
    down = np.diag([-1., 1., -1.])
    down[:2, :2] = horizontal @ down[:2, :2]
    return horizontal, down, height


def _solve_ik(pad_position, pad_rotation, previous_q):
    def residual(q):
        pose = _pad_pose(q)
        angular = Rotation.from_matrix(pad_rotation.T @ pose[:3, :3]).as_rotvec()
        return np.r_[pose[:3, 3] - pad_position, 0.15 * angular]

    _, _, lower, upper = _piper_joints()
    result = least_squares(residual, np.clip(previous_q, lower, upper), bounds=(lower, upper))
    error_m = np.linalg.norm(result.fun[:3])
    error_deg = np.rad2deg(np.linalg.norm(result.fun[3:]) / 0.15)
    if error_m > 0.002 or error_deg > 1.5:
        raise ValueError(f"Piper cannot reach pad target {pad_position.round(4)} in base frame "
                         f"(position error {error_m:.4f} m, orientation error {error_deg:.2f} deg)")
    return result.x


def plan_pick_place(*, initial_action, object_position_w, goal_position_w, base_position_w,
                    base_quat_xyzw, dt: float, seed: int, alignment_radius_m: float = 0.06,
                    object_quat_xyzw=NOMINAL_QUAT_XYZW, object_size_xyz_m=NOMINAL_SIZE_XYZ_M,
                    bin_rim_top_w_m: float = 0.256) -> PickPlacePlan:
    """Sample an XY point and return a complete plan without reading future observations.

    The pickup and release inputs denote box centers in world meters. The goal
    stays fixed across offsets. Actions are ordered joint1..6 (degrees), jaw
    opening (0..100). Object dimensions are lengths of the local USD axes,
    before rotation. Keep the starting box yaw throughout transport.
    """
    if not np.isfinite(bin_rim_top_w_m):
        raise ValueError("bin_rim_top_w_m must be finite")
    if not np.isfinite([dt, alignment_radius_m]).all() or dt <= 0 or alignment_radius_m < 0:
        raise ValueError("dt must be positive and alignment_radius_m nonnegative")
    initial = np.asarray(initial_action, dtype=float)
    positions = np.asarray([object_position_w, goal_position_w, base_position_w], dtype=float)
    if (initial.shape != (7,) or positions.shape != (3, 3)
            or not np.isfinite(initial).all() or not np.isfinite(positions).all()):
        raise ValueError("expected a finite 7D initial action and three finite XYZ positions")
    obj, goal, base = positions
    base_inverse = Rotation.from_quat(base_quat_xyzw).inv()
    horizontal, wrist_world, height = _box_grasp_frame(object_size_xyz_m, object_quat_xyzw)
    down = base_inverse.as_matrix() @ wrist_world

    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    radius = alignment_radius_m * np.sqrt(rng.uniform())
    offset = horizontal @ (radius * np.array([np.cos(angle), np.sin(angle)]))
    # In the supported size range the pads enter the sides by the same depth
    # from the upper face. For shorter boxes stay at or above the center.
    bite = max(0., height / 2 - PAD_DEPTH_BELOW_TOP_M)
    alignment = obj + np.r_[offset, bite]
    release = goal + [0., 0., bite + 0.024]
    # Near the reach limit joint4 cannot keep the jaws vertical at the preferred
    # height. Preflight both hover poses and retain at least 16 mm over the rim.
    q_initial = np.deg2rad(initial[:6])
    for margin in (0.028, 0.016):
        travel_z = max(bin_rim_top_w_m + height / 2 + bite + margin,
                       alignment[2] + 0.055, release[2] + 0.045)
        above_pick = np.r_[alignment[:2], travel_z]
        above_goal = np.r_[goal[:2], travel_z]
        try:
            approach_q = _solve_ik(base_inverse.apply(above_pick - base), down, q_initial)
            _solve_ik(base_inverse.apply(above_goal - base), down, approach_q)
            break
        except ValueError:
            if margin == 0.016:
                raise

    # In each moving phase, solve intermediate Cartesian samples so the jaws
    # descend and lift along a vertical line and keep the long box level.
    segments = (
        ("approach", above_pick, 100., 1.65),
        ("descend", alignment, 100., 0.90),
        ("close", alignment, 0., 0.60),
        ("lift", above_pick, 0., 0.90),
        ("transfer", above_goal, 0., 1.85),
        ("lower", release, 0., 0.85),
        ("release", release, 100., 0.50),
        ("retreat", above_goal, 100., 0.80),
        ("settle", above_goal, 100., 0.60),
    )
    actions, phases, progress = [], [], []
    q = q_initial
    jaw = initial[6]
    previous_point = None
    for phase, point, opening, seconds in segments:
        knots = [q]
        if previous_point is None:
            q = approach_q
            knots.append(q)
            path = []
        else:
            distance = np.linalg.norm(point - previous_point)
            count = int(np.ceil(distance / 0.025))
            path = np.linspace(previous_point, point, count + 1)[1:]
        for intermediate in path:
            local = base_inverse.apply(intermediate - base)
            q = _solve_ik(local, down, q)
            knots.append(q)
        frames = max(1, round(seconds / dt))
        t = np.arange(1, frames + 1) / frames
        blend = t * t * (3 - 2 * t)
        joint_deg = np.rad2deg(knots)
        coordinates = np.linspace(0., 1., len(knots))
        arm = [np.interp(blend, coordinates, column) for column in joint_deg.T]
        actions.append(np.column_stack([*arm, jaw + blend * (opening - jaw)]))
        phases.extend([phase] * frames)
        progress.append(t)
        previous_point, jaw = point, opening
    actions = np.concatenate(actions).astype(np.float32)
    xyz, quat = planned_tcp_poses(actions, base_position_w=base, base_quat_xyzw=base_quat_xyzw)
    return PickPlacePlan(actions, tuple(phases), offset, alignment, xyz, quat, np.concatenate(progress))
