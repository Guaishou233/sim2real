"""Broad/narrow phase collision clearance from ATOM's authored link colliders."""
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


def _collider_bounds(body, cache):
    import coal
    from pxr import UsdGeom, UsdPhysics

    for geom in body.GetChildren():
        if not (geom.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(geom).GetCollisionEnabledAttr().Get()):
            continue
        if geom.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(geom).GetPointsAttr().Get())
        elif geom.IsA(UsdGeom.Cube):
            points = np.array(list(product((-1, 1), repeat=3))) * UsdGeom.Cube(geom).GetSizeAttr().Get() / 2
        else:
            raise ValueError(f"Unsupported ATOM collider {geom.GetPath()}")
        matrix = np.array(cache.ComputeRelativeTransform(geom, body)[0])
        points = points @ matrix[:3, :3] + matrix[3, :3]
        lo, hi = points.min(axis=0), points.max(axis=0)
        center = (lo + hi) / 2
        vertices = coal.StdVec_Vec3s()
        vertices.extend(np.unique(points - center, axis=0))
        yield center, (hi - lo) / 2, coal.Convex.convexHull(vertices, True, "Qt")


class ArmBoxes:
    """Replay the USD joint tree and enclose each collider in its link-local bounds."""

    def __init__(self, stage, asset, side):
        from pxr import Usd, UsdGeom, UsdPhysics

        root = stage.GetDefaultPrim()
        joints = list(root.GetChild("Physics").GetChildren())
        names = getattr(asset, f"{side}_arm_joints")
        prefix = "lh_" if side == "left" else "rh_"
        # Joint input = coefficients @ [commanded angles (degrees), opening (%), 1].
        from simulation_rl_infra.robots.action_adapter import GripperVia
        active = asset.gripper_command(side, "open")
        self.via = GripperVia.build([(k, asset.gripper_close[k], o) for k, o in active.items()],
                                    asset.gripper_via, asset.gripper_via_start) if asset.gripper_via else None
        residual = {} if self.via is None else self.via.residual.copy()
        self.hand_offsets = []
        coeff = {}
        for i, name in enumerate(names):
            coeff[name] = np.eye(9)[i] * np.pi / 180
        for name, value in asset.default_joint_pose.items():
            coeff.setdefault(name, np.eye(9)[-1] * value)
        for name, closed in asset.gripper_close.items():
            coeff[name] = np.eye(9)[-1] * closed + np.eye(9)[-2] * (asset.gripper_open[name] - closed) / 100
        self.segments = []
        self.bounds = []
        self.collider_link_names = []
        self.distal = []
        self.solid_arm = []
        self.hulls = []
        links = {"body_yaw_link": 0}
        todo = [p for p in joints if p.IsA(UsdPhysics.Joint) and p.GetName().startswith((prefix, side + "_"))]
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        while todo:
            pending = []
            for prim in todo:
                joint = UsdPhysics.Joint(prim)
                parent, = joint.GetBody0Rel().GetTargets()
                if parent.name not in links:
                    pending.append(prim)
                    continue
                child, = joint.GetBody1Rel().GetTargets()
                # The wheel and leg chains are outside this arm's subtree.
                if parent.name == "body_yaw_link" and prim.GetName() != names[0]:
                    continue
                origin = np.eye(4)
                quat = joint.GetLocalRot0Attr().Get()
                origin[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
                origin[:3, 3] = joint.GetLocalPos0Attr().Get()
                child_frame = np.eye(4)
                quat = joint.GetLocalRot1Attr().Get()
                child_frame[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
                child_frame[:3, 3] = joint.GetLocalPos1Attr().Get()
                axis = np.zeros(3)
                command = np.zeros(9)
                if not prim.IsA(UsdPhysics.FixedJoint):
                    axis["XYZ".index(prim.GetAttribute("physics:axis").Get())] = 1.
                    mimic = prim.GetRelationship("newton:mimicJoint").GetTargets()
                    if mimic:
                        scale = prim.GetAttribute("newton:mimicCoef1").Get()
                        command = coeff[mimic[0].name] * scale
                        residual[prim.GetName()] = residual.get(mimic[0].name, 0.) * scale
                    else:
                        command = coeff[prim.GetName()]
                link_id = len(self.segments) + 1
                self.hand_offsets.append(residual.get(prim.GetName(), 0.))
                self.segments.append((links[parent.name], origin, axis, command, np.linalg.inv(child_frame)))
                links[child.name] = link_id
                body = stage.GetPrimAtPath(child)
                for center, half, hull in _collider_bounds(body, cache):
                    self.bounds.append((link_id, center, half))
                    self.collider_link_names.append(child.name)
                    self.hulls.append(hull)
                    self.distal.append(not child.name.startswith(f"{side}_shoulder"))
                    self.solid_arm.append(child.name.startswith(side + "_") or
                                          child.name in (f"{prefix}falan", f"{prefix}hand_base_link"))
            if len(pending) == len(todo):
                break
            todo = pending
        if not self.bounds or f"{prefix}pinky_distal" not in links:
            raise ValueError(f"Incomplete {side} ATOM collider tree")
        base = next(p for p in stage.Traverse() if p.GetName() == "body_yaw_link")
        self.torso = tuple(_collider_bounds(base, cache))
        self.palm_id = links[f"{prefix}hand_base_link"]
        self.ids = np.array([x[0] for x in self.bounds])
        self.centers = np.array([x[1] for x in self.bounds])
        self.half = np.array([x[2] for x in self.bounds])

    def palm_jacobian(self, radians):
        """Local FK and geometric Jacobian for the seven actuated arm joints."""
        ids = []
        link = self.palm_id
        while link:
            ids.append(link - 1)
            link = self.segments[link - 1][0]
        frame = np.tile(np.eye(4), (len(radians), 1, 1))
        origins, axes = [], []
        for i in reversed(ids):
            _, origin, axis, cmd, child = self.segments[i]
            frame = frame @ origin
            if axis.any():
                assert np.argmax(np.abs(cmd)) == len(axes)
                origins.append(frame[:, :3, 3])
                angles = radians[:, len(axes)]
                axes.append(frame[:, :3, :3] @ axis)
                motion = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
                frame[:, :3, :3] = frame[:, :3, :3] @ motion
            frame = frame @ child
        axes = np.stack(axes, axis=1)
        tangent = np.cross(axes, frame[:, None, :3, 3] - np.stack(origins, axis=1))
        jac = np.concatenate([tangent, axes], axis=2).transpose(0, 2, 1)
        return frame, jac

    def world_boxes(self, actions, position, rotation):
        inputs = np.column_stack([actions, np.ones(len(actions))])
        world = np.tile(np.eye(4), (len(inputs), 1, 1))
        world[:, :3, :3] = rotation.as_matrix()
        world[:, :3, 3] = position
        frames = [world]
        weight = self.via.weight(inputs[:, 7] / 100.) if self.via else 0.
        for (parent, origin, axis, command, child_inverse), delta in zip(self.segments, self.hand_offsets, strict=True):
            frame = frames[parent] @ origin
            if np.any(axis):
                angles = inputs @ command + weight * delta
                motion = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
                frame[:, :3, :3] = frame[:, :3, :3] @ motion
            frames.append(frame @ child_inverse)
        poses = np.stack(frames, axis=1)[:, self.ids]
        axes = poses[:, :, :3, :3]
        centers = poses[:, :, :3, 3] + (axes @ self.centers[..., None])[..., 0]
        return (centers, axes, self.half), frames[self.palm_id]

    def measured_world_boxes(self, body_link_pose_w, body_names):
        """Place each authored collider at its own measured PhysX link pose (XYZ + XYZW)."""
        by_name = {name: i for i, name in enumerate(body_names)}
        poses = np.asarray(body_link_pose_w)[[by_name[name] for name in self.collider_link_names]]
        axes = Rotation.from_quat(poses[:, 3:]).as_matrix()
        centers = poses[:, :3] + (axes @ self.centers[..., None])[..., 0]
        return centers[None], axes[None], self.half

    def clears_torso(self, boxes, position, rotation, gap=.002):
        """Use exact convex hulls where an oriented bounding box touches the trunk."""
        import coal

        centers, axes, halves = boxes
        body = static_boxes([(position + rotation.apply(c), rotation.as_matrix(), 2 * h)
                             for c, h, _ in self.torso], len(centers))
        safe = np.ones(len(centers), dtype=bool)
        distal_ids = np.flatnonzero(self.distal)
        broad = box_gap((centers[:, distal_ids], axes[:, distal_ids], halves[distal_ids]), body,
                        threshold=gap, all_pairs=True)
        body_xf = [coal.Transform3s(rot, pos) for pos, rot in zip(body[0][0], body[1][0], strict=True)]
        request = coal.DistanceRequest()
        request.enable_signed_distance = False
        for t, i, j in zip(*np.where(broad < gap), strict=True):
            if safe[t]:
                k = distal_ids[i]
                xf = coal.Transform3s(axes[t, k], centers[t, k])
                d = coal.distance(self.hulls[k], xf, self.torso[j][2], body_xf[j],
                                  request, coal.DistanceResult())
                safe[t] = d >= gap
        return safe


@lru_cache(maxsize=2)
def arm_boxes(side):
    from pxr import Usd
    from simulation_rl_infra.robots import get_robot_asset

    asset = get_robot_asset("atom_bi")
    return ArmBoxes(Usd.Stage.Open(asset.urdf_or_usd_path), asset, side)


def box_gap(a, b, threshold=.006, *, all_pairs=False):
    """Conservative separation lower bound at all samples; negative denotes penetration."""
    ac, aa, ah = a
    bc, ba, bh = b
    delta = bc[:, None] - ac[:, :, None]
    aext = (abs(aa) @ ah[..., None])[..., 0]
    bext = (abs(ba) @ bh[..., None])[..., 0]
    gaps = (abs(delta) - aext[:, :, None] - bext[:, None]).max(axis=-1)
    # A separating world axis suffices for most pairs. Refine the rest with
    # the fifteen OBB separating axes, including edge-to-edge cases.
    t, i, j = np.where(gaps < threshold)
    if len(t):
        left = aa[t, i].swapaxes(-1, -2)
        right = ba[t, j].swapaxes(-1, -2)
        cross = np.cross(left[:, :, None], right[:, None]).reshape(-1, 9, 3)
        axes = np.concatenate([left, right, cross], axis=1)
        norm = np.linalg.norm(axes, axis=-1)
        axes /= np.maximum(norm[..., None], 1e-12)
        distance = abs(np.einsum("nik,nk->ni", axes, delta[t, i, j]))
        radius_a = (abs(axes @ aa[t, i]) @ ah[i, :, None])[..., 0]
        radius_b = (abs(axes @ ba[t, j]) @ bh[j, :, None])[..., 0]
        separators = np.where(norm > 1e-8, distance - radius_a - radius_b, -np.inf)
        gaps[t, i, j] = np.maximum(gaps[t, i, j], separators.max(axis=1))
    return gaps if all_pairs else float(gaps.min())


def static_boxes(items, samples):
    centers, rotations, sizes = zip(*items, strict=True)
    return (np.broadcast_to(centers, (samples, len(items), 3)),
            np.broadcast_to(rotations, (samples, len(items), 3, 3)),
            np.asarray(sizes) / 2)


def checked_gap(a, b, a_hulls, b_hulls=None, threshold=.002):
    """Refine close bounding boxes against the authored convex colliders."""
    import coal

    gaps = box_gap(a, b, threshold=threshold, all_pairs=True)
    candidates = np.argwhere(gaps < threshold)
    if len(candidates):
        if b_hulls is None:
            b_hulls = [coal.Box(*(2 * half)) for half in b[2]]
        request = coal.DistanceRequest()
        request.enable_signed_distance = False
        for t, i, j in candidates:
            a_tf = coal.Transform3s(a[1][t, i], a[0][t, i])
            b_tf = coal.Transform3s(b[1][t, j], b[0][t, j])
            distance = coal.distance(a_hulls[i], a_tf, b_hulls[j], b_tf, request, coal.DistanceResult())
            if distance < threshold:
                return distance
            gaps[t, i, j] = distance
    return float(gaps.min())
