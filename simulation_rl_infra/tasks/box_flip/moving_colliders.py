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
    # Bounding primitive also conservatively covers unhandled mesh/SDF profiles.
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
                    for verts in _hull_vertices(stage, prim):
                        local = _transform(verts, matrix)
                        planes = np.unique(ConvexHull(local).equations.round(9), axis=0)
                        shapes.append((local.min(0), local.max(0), planes))
                if shapes:
                    low = np.min([s[0] for s in shapes], axis=0)
                    high = np.max([s[1] for s in shapes], axis=0)
                    self.links.append((robot, i, path, low, high, shapes))
        self.plates = []
        for body in runtime.scene.rigid_objects.values():
            path = body.root_view.prim_paths[env_index]
            if path in belts:
                prim = stage.GetPrimAtPath(path)
                if not prim.IsA(UsdGeom.Cube):
                    raise ValueError(f"expected a box conveyor proxy at {path}")
                scale = np.linalg.norm(np.asarray(xforms.GetLocalToWorldTransform(prim))[:3, :3], axis=1)
                half_size = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) * scale / 2
                self.plates.append((body, path, half_size))
        if len(self.plates) != len(belts):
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
            for box_low, box_high, planes in shapes:
                candidates = ((tri_low <= box_high + margin) & (tri_high >= box_low - margin)).all(axis=1)
                if candidates.any() and _intersects(triangles[candidates], planes, margin):
                    return True
        return False

    def belt_contact(self, nodes, gaps, tolerance):
        for body, path, size in self.plates:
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
            if (np.abs(xy) <= size[:2]).all(axis=1).any():
                return True
        return False
