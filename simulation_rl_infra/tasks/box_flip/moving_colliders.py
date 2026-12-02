"""Deformed parcel triangles against GPU-resident articulation and conveyor poses."""
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from simulation_rl_infra.sim_tensors import as_torch


def _transform(points, matrix):
    return np.asarray(points) @ matrix[:3, :3] + matrix[3, :3]


def _hull_vertices(stage, shape):
    from omni.physx import get_physx_cooking_interface
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
    from pxr import PhysicsSchemaTools, UsdGeom, UsdPhysics, UsdUtils

    if shape.IsA(UsdGeom.Mesh):
        approximation = UsdPhysics.MeshCollisionAPI(shape).GetApproximationAttr().Get()
        if approximation in ("convexDecomposition", "convexHull"):
            hulls = []

            def receive(result, convexes):
                if result == PhysxCollisionRepresentationResult.RESULT_VALID:
                    hulls.extend(np.array([tuple(v) for v in part.vertices]) for part in convexes)

            get_physx_cooking_interface().request_convex_collision_representation(
                stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt(),
                collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(shape.GetPath())),
                run_asynchronously=False, on_result=receive)
            if not hulls:
                raise RuntimeError(f"Cannot read PhysX convex collision geometry for {shape.GetPath()}")
            return hulls
    # Bounding primitive for the remaining analytic shapes.
    geom = UsdGeom.Boundable(shape)
    limits = geom.ComputeExtentFromPlugins(geom, 0)
    if not limits:
        raise ValueError(f"Cannot bound robot collider {shape.GetPath()}")
    return [np.array(list(product(*np.asarray(limits).T)))]


def _intersects(triangles, planes, margin):
    """Clip candidate triangles to a convex hull expanded by the distance tolerance."""
    distances = triangles @ planes[:, :3].T + planes[:, 3] - margin
    if (distances <= 0).all(axis=2).any():
        return True
    candidates = (distances.min(axis=1) <= 0).all(axis=1)
    for polygon, distances in zip(triangles[candidates], distances[candidates]):
        for plane in planes[(distances > 0).any(axis=0)]:
            signed = polygon @ plane[:3] + plane[3] - margin
            inside = signed <= 0
            if not np.any(inside):
                break
            if inside.all():
                continue
            clipped = []
            for i in range(len(polygon)):
                if inside[i] != inside[i - 1]:
                    t = signed[i - 1] / (signed[i - 1] - signed[i])
                    clipped.append(polygon[i - 1] + t * (polygon[i] - polygon[i - 1]))
                if inside[i]:
                    clipped.append(polygon[i])
            polygon = np.asarray(clipped)
        else:
            return True
    return False


def _sdf_intersects(triangles, distance, margin):
    """Test triangle interiors against a cooked field, including narrow finger contacts."""
    while len(triangles):
        centers = triangles.mean(axis=1)
        gaps = distance(centers)
        if (gaps <= margin).any():
            return True
        radii = np.linalg.norm(triangles - centers[:, None, :], axis=2).max(axis=1)
        # Discard triangles beyond the reach of the interpolated field. Refine
        # possible contacts to 0.25 mm, below the shell monitor's 1 mm tolerance.
        near = triangles[(gaps - margin <= np.sqrt(3) * radii) & (radii > 0.00025)]
        a, b, c = near.transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        triangles = np.concatenate([np.stack(vertices, axis=1) for vertices in
                                    ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return False


class _SdfCollider:
    """Query PhysX in the unscaled mesh frame and return distances in link-frame metres."""

    def __init__(self, runtime, prim, matrix):
        self.view = runtime.physics_sim_view.create_sdf_shape_view(str(prim.GetPath()), 2048)
        if self.view.count != 1:
            raise RuntimeError(f"Missing cooked PhysX SDF for {prim.GetPath()}")
        self.device = runtime.device
        self.inverse = np.linalg.inv(matrix)
        # Exact for a uniformly scaled collider (including all LEMO meshes).
        # The shortest principal scale gives a conservative gap for stretched meshes.
        self.scale = np.linalg.svd(matrix[:3, :3], compute_uv=False).min()

    def distance(self, points):
        import warp as wp

        local = _transform(points, self.inverse)
        capacity = self.view.max_num_points
        samples = np.zeros((1, capacity, 3), dtype=np.float32)
        distances = np.empty(len(local))
        for start in range(0, len(local), capacity):
            batch = local[start:start + capacity]
            samples[0, :len(batch)] = batch
            tensor = wp.array(samples, dtype=wp.float32, device=self.device)
            result = self.view.get_sdf_and_gradients(tensor).numpy()
            distances[start:start + len(batch)] = result[0, :len(batch), 3] * self.scale
        if not np.isfinite(distances).all():
            raise RuntimeError(f"Nonfinite SDF distance on {self.view.object_paths}")
        return distances


class MovingColliders:
    """Cache shape geometry in link coordinates; obtain current poses from the solver."""

    def __init__(self, runtime, env_index, belts):
        from pxr import Usd, UsdGeom, UsdPhysics

        self.index = env_index
        stage = runtime.sim.stage
        xforms = UsdGeom.XformCache()
        self.links = []
        for robot in runtime.robots.values():
            for i, path in enumerate(robot.root_view.link_paths[env_index]):
                parent = stage.GetPrimAtPath(path)
                shapes = []
                descendants = iter(Usd.PrimRange(parent, Usd.TraverseInstanceProxies()))
                for prim in descendants:
                    if prim != parent and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        descendants.PruneChildren()
                        continue
                    api = UsdPhysics.CollisionAPI(prim)
                    if not api or not api.GetCollisionEnabledAttr().Get():
                        continue
                    matrix = np.asarray(xforms.ComputeRelativeTransform(prim, parent)[0])
                    mesh_api = UsdPhysics.MeshCollisionAPI(prim)
                    if mesh_api and mesh_api.GetApproximationAttr().Get() == "sdf":
                        local = _transform(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()), matrix)
                        shapes.append((local.min(0), local.max(0), _SdfCollider(runtime, prim, matrix)))
                        continue
                    for verts in _hull_vertices(stage, prim):
                        local = _transform(verts, matrix)
                        planes = np.unique(ConvexHull(local).equations.round(9), axis=0)
                        shapes.append((local.min(0), local.max(0), planes))
                if shapes:
                    low = np.min([s[0] for s in shapes], axis=0)
                    high = np.max([s[1] for s in shapes], axis=0)
                    self.links.append((robot, i, path, low, high, shapes))
        self.plates = []
        self.rollers = []
        for body in runtime.scene.rigid_objects.values():
            path = body.root_view.prim_paths[env_index]
            if path in belts:
                prim = stage.GetPrimAtPath(path)
                if prim.IsA(UsdGeom.Capsule):
                    capsule = UsdGeom.Capsule(prim)
                    if capsule.GetAxisAttr().Get() != "Y":
                        raise ValueError(f"expected a transverse discharge roller at {path}")
                    self.rollers.append((body, path, capsule.GetRadiusAttr().Get(),
                                         capsule.GetHeightAttr().Get() / 2))
                    continue
                if not prim.IsA(UsdGeom.Cube):
                    raise ValueError(f"expected a box conveyor proxy at {path}")
                scale = np.linalg.norm(np.asarray(xforms.GetLocalToWorldTransform(prim))[:3, :3], axis=1)
                half_size = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) * scale / 2
                self.plates.append((body, path, half_size))
        if len(self.plates) + len(self.rollers) != len(belts):
            raise ValueError("not all conveyor proxies are bound to live rigid bodies")

    def near_link(self, nodes, faces, margin, only_link=None):
        poses = {}
        for robot, i, path, low, high, shapes in self.links:
            if only_link is not None and path != only_link:
                continue
            if robot not in poses:
                poses[robot] = as_torch(robot.data.body_link_pose_w)[self.index].cpu().numpy()
            pose = poses[robot][i]
            local = (nodes - pose[:3]) @ Rotation.from_quat(pose[3:]).as_matrix()
            if np.any(local.max(0) < low - margin) or np.any(local.min(0) > high + margin):
                continue
            triangles = local[faces]
            tri_low, tri_high = triangles.min(1), triangles.max(1)
            for box_low, box_high, shape in shapes:
                candidates = ((tri_low <= box_high + margin) & (tri_high >= box_low - margin)).all(axis=1)
                if candidates.any():
                    patch = triangles[candidates]
                    if isinstance(shape, _SdfCollider):
                        if _sdf_intersects(patch, shape.distance, margin):
                            return True
                    elif _intersects(patch, shape, margin):
                        return True
        return False

    def belt_contact(self, nodes, gaps, tolerance):
        for body, path, radius, half_length in self.rollers:
            pose = as_torch(body.data.root_link_pose_w)[self.index].cpu().numpy()
            local = (nodes - pose[:3]) @ Rotation.from_quat(pose[3:]).as_matrix()
            local[:, 1] -= local[:, 1].clip(-half_length, half_length)
            separation = np.linalg.norm(local, axis=1) - radius
            if (np.abs(separation - gaps[path]) <= tolerance).any():
                return True
        return any(len(points) for points in self.plate_top_points(nodes, gaps, tolerance))

    def plate_top_points(self, nodes, gaps, tolerance, paths=None):
        for body, path, size in self.plates:
            if paths is not None and path not in paths:
                continue
            pose = as_torch(body.data.root_link_pose_w)[self.index].cpu().numpy()
            rotation = Rotation.from_quat(pose[3:]).as_matrix()
            normal = rotation[:, 2]
            if normal[2] <= 0.7:
                continue
            local = (nodes - pose[:3]) @ rotation
            vertical_gap = (local[:, 2] - size[2]) / normal[2]
            on_plane = np.abs(vertical_gap - gaps[path]) <= tolerance
            # Intersection with the moving top rectangle, including its yaw.
            xy = local[on_plane, :2] - vertical_gap[on_plane, None] * rotation[2, :2]
            yield nodes[on_plane][(np.abs(xy) <= size[:2]).all(axis=1), :2]
