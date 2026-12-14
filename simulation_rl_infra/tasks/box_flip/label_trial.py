"""Place and score one labeled parcel in a frozen-policy trial."""
import math

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch


LABEL_UP_ANGLE_DEG = 30
LABEL_UP_MIN_Z = math.cos(math.radians(LABEL_UP_ANGLE_DEG))
JITTER_M = 0.05
EDGE_MARGIN_M = 0.005
MIN_BELT_WEIGHT_FRACTION = 0.5
BELT_CONTACT_TOLERANCE_M = 0.002
# Intrinsic carton face at the top, with the roll or pitch that puts it there.
START_FACES = (("+Z", "x", 0), ("-Z", "x", 180), ("+Y", "x", 90),
               ("-Y", "x", -90), ("-X", "y", 90))


def _collision_bounds(body, cache):
    bounds = [cache.ComputeRelativeBound(p, body).ComputeAlignedRange()
              for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
              if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    if not bounds:
        raise ValueError(f"No collision bounds for {body.GetPath()}")
    return np.min([b.GetMin() for b in bounds], axis=0), np.max([b.GetMax() for b in bounds], axis=0)


def _plate_frame(runtime, surface):
    cube = UsdGeom.Cube(runtime.sim.stage.GetPrimAtPath(surface.proxy_path))
    transform = np.asarray(cube.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    axes = transform[:2, :2].copy()
    widths = np.linalg.norm(axes, axis=1)
    axes /= widths[:, None]
    return transform[3, :2], axes, widths * (cube.GetSizeAttr().Get() / 2)


def _infeed_plate(runtime, anchor):
    """Find the belt under the authored spawn, using its oriented collision cube."""
    candidates = []
    for surface in runtime.conveyor_surfaces:
        origin, axes, half = _plate_frame(runtime, surface)
        offset = axes @ (anchor[:2] - origin)
        if np.all(np.abs(offset) < half):
            candidates.append((surface, origin, axes, half, offset))
    if not candidates:
        raise ValueError(f"No infeed plate under the authored carton spawn {anchor}")
    return min(candidates, key=lambda plate: abs(anchor[2] - plate[0].top_z))


def sample_placement(seed, plate, half_size):
    surface, origin, axes, plate_half, anchor = plate
    rng = np.random.default_rng(None if seed is None else int(seed) % (1 << 64))
    face, axis, degrees = START_FACES[rng.integers(len(START_FACES))]
    yaw = rng.uniform(-180, 180)
    rotation = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler(axis, degrees, degrees=True)
    matrix = rotation.as_matrix()
    footprint = np.abs(axes @ matrix[:2]) @ half_size
    available = plate_half - footprint - EDGE_MARGIN_M
    low = np.maximum(-available, anchor - JITTER_M)
    high = np.minimum(available, anchor + JITTER_M)
    if np.any(low >= high):
        raise ValueError(f"Randomized carton does not fit on {surface.prim_path} near its spawn")
    xy = rng.uniform(low, high)
    bottom_to_center = np.abs(matrix[2]) @ half_size
    center = np.r_[origin + xy @ axes, surface.top_z + bottom_to_center]
    placement = dict(belt=surface.prim_path, initial_top_face=face, yaw_deg=yaw,
                     along_m=xy[0] - anchor[0], across_m=xy[1] - anchor[1],
                     edge_clearance_m=float(np.min(plate_half - np.abs(xy) - footprint)))
    return center, rotation, placement


def line_placement(trial, plate, half_size, marker_xyz):
    """Release at marker height with the carton's local Y axis along belt travel."""
    surface, origin, axes, plate_half, _ = plate
    offset = float(trial["offset_m"])
    face = trial["top_face"]
    heading = trial["heading_sign"]
    if not math.isfinite(offset) or heading not in (-1, 1) or face not in ("+X", "-X", "+Z", "-Z"):
        raise ValueError(f"Invalid line placement {trial}")
    flow = np.asarray(surface.velocity, dtype=float)
    flow /= np.linalg.norm(flow)
    up = np.array([0., 0., 1.])
    across = np.cross(up, flow)
    y_axis = heading * flow
    if face.endswith("Z"):
        z_axis = up if face == "+Z" else -up
        x_axis = np.cross(y_axis, z_axis)
    else:
        x_axis = up if face == "+X" else -up
        z_axis = np.cross(x_axis, y_axis)
    matrix = np.column_stack((x_axis, y_axis, z_axis))
    center = marker_xyz + offset * across
    footprint = np.abs(axes @ matrix[:2]) @ half_size
    clearance = np.min(plate_half - np.abs(axes @ (center[:2] - origin)) - footprint)
    gap = center[2] - np.abs(matrix[2]) @ half_size - surface.top_z
    if clearance < 0 or gap < 0:
        raise ValueError(f"Carton starts outside or below infeed at {trial}, clearance={clearance}, gap={gap}")
    placement = dict(offset_m=offset, top_face=face, heading_sign=heading, belt=surface.prim_path,
                     flow_direction_world=flow.tolist(), across_direction_world=across.tolist(),
                     marker_xyz_m=marker_xyz.tolist(), box_size_local_xyz_m=(2 * half_size).tolist(),
                     edge_clearance_m=float(clearance), release_bottom_gap_m=float(gap),
                     requested_center_xyz_m=center.tolist())
    return center, Rotation.from_matrix(matrix), placement


class _VolumeLabel:
    """Track a waybill on the authored boundary triangles of a volume deformable."""

    def __init__(self, mesh, view, reference):
        indices = np.asarray(mesh.GetPrim().GetAttribute("simrl:labelTriangles").Get())
        if indices.ndim != 2 or indices.shape[1] != 3 or not len(indices):
            raise ValueError(f"Missing label triangles on {mesh.GetPath()}")
        self.triangles = torch.as_tensor(indices.copy(), dtype=torch.long, device=reference.device)
        self.view = view
        patch = np.asarray(mesh.GetPointsAttr().Get())[indices]
        normal = np.cross(patch[:, 1] - patch[:, 0], patch[:, 2] - patch[:, 0]).sum(0)
        self.rest_normal = reference.new_tensor(normal / np.linalg.norm(normal))

    def orientation(self, body_quat, at_spawn):
        import warp as wp
        from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
        from torch.nn.functional import normalize

        axes = matrix_from_quat(body_quat)
        if at_spawn:
            normal = axes @ self.rest_normal
        else:
            patch = wp.to_torch(self.view.get_collision_nodal_positions())[:, self.triangles]
            normal = normalize(torch.cross(patch[:, :, 1] - patch[:, :, 0],
                                           patch[:, :, 2] - patch[:, :, 0], dim=-1).sum(1))
        # Report a frame whose +X is the measured label normal, as expected by the reward.
        tangent = axes[:, :, 2]
        tangent = torch.where((tangent * normal).sum(1, keepdim=True).abs() > .95, axes[:, :, 0], tangent)
        y = normalize(torch.cross(tangent, normal, dim=-1))
        return quat_from_matrix(torch.stack((normal, y, torch.cross(normal, y, dim=-1)), dim=2))


class LabelFaceTrial:
    def __init__(self, env):
        if env.num_envs != 1 or len(env.box_suffixes) != 1:
            raise ValueError("Label-face trials require one parcel in one environment")
        self.runtime = env.runtime
        self.bodies = env.runtime.bodies
        stage = env.runtime.sim.stage
        root = env.runtime.env_roots[0]
        box, = env.box_suffixes
        self.box = box
        prim = stage.GetPrimAtPath(root + box)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "guide", "proxy", "render"], False, True)
        mesh_rotation = Rotation.identity()
        mesh_origin = np.zeros(3)
        self.item = None
        owner = prim
        while owner and str(owner.GetPath()) != root:
            if owner.GetAttribute("simrl:taskParcel").Get():
                self.item = owner.GetVariantSet("item").GetVariantSelection() or owner.GetName()
                self.spawn_point = str(owner.GetParent().GetPath())
                break
            owner = owner.GetParent()
        self.volume_label = None
        self.label_normal_local = [1, 0, 0]
        if box in self.bodies.deformables:
            collision = stage.GetPrimAtPath(self.bodies.assets[box].root_view.collision_mesh_prim_paths[0])
            if collision.IsA(UsdGeom.TetMesh):
                self.volume_label = _VolumeLabel(UsdGeom.TetMesh(collision), self.bodies.assets[box].root_view,
                                                 self.bodies.initial_poses)
                self.label_normal_local = [0, 1, 0]
                center = np.zeros(3)
            else:
                mesh, = [p for p in Usd.PrimRange(prim) if "OmniPhysicsSurfaceDeformableSimAPI"
                         in p.GetPrimTypeInfo().GetAppliedAPISchemas()]
                transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(mesh, prim)
                mesh_rotation = Rotation.from_matrix(np.asarray(transform.ExtractRotationMatrix()).T)
                mesh_origin = np.asarray(transform.ExtractTranslation())
                points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
                rest_offset = mesh.GetAttribute("physxCollision:restOffset").Get() or 0.
                low, high = points.min(0) - rest_offset, points.max(0) + rest_offset
        else:
            low, high = _collision_bounds(prim, cache)
        if self.volume_label is None:
            self.half_size = (high - low) / 2
            center = mesh_origin + mesh_rotation.apply((low + high) / 2)
        self.frames = {box: (center, mesh_rotation)}
        for suffix in env.runtime.parcel_supports.get(box, ()):
            # The backing's centered cuboid and attachment anchors share the carton's intrinsic axes.
            low, high = _collision_bounds(stage.GetPrimAtPath(root + suffix), cache)
            self.frames[suffix] = ((low + high) / 2, Rotation.identity())
        reference = self.bodies.initial_poses
        self.local_center = reference.new_tensor(center).reshape(1, 3)
        self.local_quat = reference.new_tensor(mesh_rotation.as_quat()).reshape(1, 4)
        self.indices = {suffix: list(self.bodies.assets).index(suffix) for suffix in self.frames}
        anchor = reference[self.indices[box], :3].cpu().numpy()
        self.plate = _infeed_plate(self.runtime, anchor) if self.item is None else None
        named = {s.prim_path: s for s in self.runtime.conveyor_surfaces}
        targets = [named[f"{root}/{path}"] for path in env.reward_tracker.cfg.target_belt_paths]
        self.target_proxies = [s.proxy_path for s in targets]
        # The right conveyor has two parallel strips with a narrow seam between them.
        corners = []
        for s in targets:
            origin, axes, half = _plate_frame(self.runtime, s)
            corners.extend(origin + (np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * half) @ axes)
        self.target_planes = reference.new_tensor(ConvexHull(corners).equations)
        self.target_top = min(s.top_z for s in targets)
        self.support_view = None
        if box not in self.bodies.deformables:
            self.rigid_half_size = reference.new_tensor(self.half_size)
            self.support_view = self.runtime.physics_sim_view.create_rigid_contact_view(root + box, self.target_proxies)
            if self.support_view.sensor_count != 1 or self.support_view.filter_count != len(targets):
                raise RuntimeError(f"Missing target belt contact pairs for {root + box}")
            mass, = self.bodies.assets[box].root_view.get_masses().numpy().reshape(-1)
            self.mass_kg = float(mass)
            self.support_threshold_n = float(mass) * abs(self.runtime.sim.cfg.gravity[2]) * MIN_BELT_WEIGHT_FRACTION
            if self.support_threshold_n <= 0:
                raise ValueError("Target belt scoring requires positive parcel weight")

    def target_support(self, poses, contacts):
        from .contacts import _normal_forces

        center = poses[..., :3]
        # Check the oriented conveyor footprint, including the seam when both strips carry the box.
        inside = ((center[..., :2] @ self.target_planes[:, :2].T + self.target_planes[:, 2])
                  <= 1.e-5).all(-1) & (center[..., 2] > self.target_top)
        flags = {"target_belt_center_over": inside}
        if self.support_view is not None:
            # A pair force can outlive its contact for a physics report after separation.
            # Require the lowest point of the measured oriented box to reach the belt.
            x, y, z, w = poses[..., 3:].unbind(-1)
            vertical = torch.stack((2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), dim=-1)
            gap = center[..., 2] - vertical.abs() @ self.rigid_half_size - self.target_top
            upward = _normal_forces(self.support_view, contacts.dt)[..., 2].sum(-1).reshape_as(inside)
            flags["target_belt_up_force_N"] = upward
            flags["target_belt_bottom_gap_m"] = gap
            supported = (upward >= self.support_threshold_n) & (gap <= BELT_CONTACT_TOLERANCE_M)
        else:
            supported = contacts.surfaces[0].supported_by_plates(self.target_proxies)
        flags["target_belt_support"] = inside & supported
        return flags

    def reset(self, seed, line_trial=None):
        if line_trial is not None:
            if (self.item != "box_21" or not np.allclose(2 * self.half_size, (.11, .21, .14), atol=1e-5)
                    or not math.isclose(self.mass_kg, .06, abs_tol=1e-5)):
                raise ValueError("Box-line trials require the rigid 21 × 11 × 14 cm, 60 g carton")
            marker = self.runtime.sim.stage.GetPrimAtPath(self.spawn_point)
            # Table-drop scenes have a separate infeed anchor for explicit cross-belt trials.
            infeed = marker.GetRelationship("simrl:lineTrialPoint")
            if infeed:
                target, = infeed.GetForwardedTargets()
                marker = self.runtime.sim.stage.GetPrimAtPath(target)
            marker_xyz = np.array(UsdGeom.Xformable(marker).ComputeLocalToWorldTransform(0).ExtractTranslation())
            plate = _infeed_plate(self.runtime, marker_xyz)
            center, orientation, placement = line_placement(line_trial, plate, self.half_size, marker_xyz)
            placement.update(item=self.item, spawn_point=str(marker.GetPath()), mass_kg=self.mass_kg)
        elif self.item is not None:
            return dict(item=self.item, spawn_point=self.spawn_point)
        else:
            center, orientation, placement = sample_placement(seed, self.plate, self.half_size)
        poses = self.bodies.initial_poses.clone()
        selected = torch.zeros(len(poses), dtype=torch.bool, device=poses.device)
        for suffix, (local_center, local_orientation) in self.frames.items():
            rotation = orientation * local_orientation.inv()
            pose = np.r_[center - rotation.apply(local_center), rotation.as_quat()]
            index = self.indices[suffix]
            poses[index] = poses.new_tensor(pose)
            selected[index] = True
        self.bodies.write(selected, poses=poses, velocities=poses.new_zeros((len(poses), 6)))
        self.runtime.scene.update(0.0)
        if line_trial is not None:
            measured = self.pose(at_spawn=True)[0].cpu().numpy()
            if (not np.allclose(center, measured[:3], atol=1e-5, rtol=0)
                    or abs(float(orientation.as_quat() @ measured[3:])) < 1 - 1e-6):
                raise RuntimeError(f"Carton release did not reach requested pose: {measured}")
        return placement

    def pose(self, *, at_spawn=False):
        from isaaclab.utils.math import quat_apply, quat_mul

        body = self.bodies.pose(self.box)
        if self.volume_label is not None:
            quat = self.volume_label.orientation(body[:, 3:], at_spawn)
            return torch.cat((body[:, :3], quat), dim=-1)
        center = body[:, :3] + quat_apply(body[:, 3:], self.local_center)
        return torch.cat((center, quat_mul(body[:, 3:], self.local_quat)), dim=-1)
