"""Geometric support and release estimates for PhysX surfaces without pair force reports."""
from __future__ import annotations

import numpy as np

from simulation_rl_infra.sim_tensors import as_torch


# Added to the authored rest separation, in metres. This is a distance tolerance,
# not a conversion from penetration to force.
GAP_TOLERANCE_M = 0.001


def _rest_offset(prim):
    attr = prim.GetAttribute("physxCollision:restOffset")
    value = attr.Get() if attr else None
    # Unauthored/default rest offsets on rigid shapes resolve to zero in PhysX.
    return float(value) if value is not None and np.isfinite(value) else 0.0


def surrounds_center(points_xy, center_xy):
    """A non-degenerate contact footprint must enclose the projected box center."""
    if len(points_xy) < 3:
        return False
    relative = np.asarray(points_xy) - center_xy
    relative = relative[np.linalg.norm(relative, axis=1) > 1e-6]
    if len(relative) < 3:
        return False
    angles = np.sort(np.arctan2(relative[:, 1], relative[:, 0]))
    gaps = np.diff(angles, append=angles[0] + 2 * np.pi)
    return bool(gaps.max() < np.pi - 1e-5)


class SurfaceContacts:
    """Check a deformed shell against the live rigid collision geometry in its scene."""

    volume = False

    def __init__(self, runtime, suffix, env_index, links, belts, landing):
        from pxr import UsdGeom

        from omni.physx import get_physx_scene_query_interface

        from .moving_colliders import MovingColliders

        stage = runtime.sim.stage
        self.moving = MovingColliders(runtime, env_index, belts)
        self.query = get_physx_scene_query_interface()
        self.asset = asset = runtime.bodies.assets[suffix]
        supports = runtime.parcel_supports.get(suffix, ())
        self.backing_assets = [runtime.bodies.assets[path] for path in supports]
        self.backing_paths = {runtime.env_roots[env_index] + path for path in supports}
        self.index = env_index
        self.links = set(links)
        self.belts = set(belts)
        self.landing = set(landing)
        view = asset.root_view
        self.shell_path = view.collision_mesh_prim_paths[env_index]
        shell_rest = _rest_offset(stage.GetPrimAtPath(self.shell_path))
        self.gaps = {path: shell_rest + _rest_offset(stage.GetPrimAtPath(path))
                     for path in self.belts | self.landing}
        self.ray_length = max(self.gaps.values()) + 2 * GAP_TOLERANCE_M
        self.shell_margin = max(shell_rest, 0.0) + GAP_TOLERANCE_M
        collision = stage.GetPrimAtPath(self.shell_path)
        self.volume = collision.IsA(UsdGeom.TetMesh)
        if self.volume:
            mesh = UsdGeom.TetMesh(collision)
            self.faces = np.asarray(mesh.GetSurfaceFaceVertexIndicesAttr().Get())
            self.surface_ids = np.unique(self.faces)
            nodes = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            elements = np.asarray(mesh.GetTetVertexIndicesAttr().Get())
            tetrahedra = nodes[elements]
            measures = np.abs(np.linalg.det(tetrahedra[:, 1:] - tetrahedra[:, :1])) / 6
        else:
            self.faces = view.get_simulation_element_indices().numpy()[env_index]
            nodes = runtime.bodies.deformables[suffix].initial_state[env_index, :, :3].cpu().numpy()
            elements = self.faces
            triangles = nodes[elements]
            measures = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                               triangles[:, 2] - triangles[:, 0]), axis=1) / 2
        # Uniform density in the volume, or uniform areal density for a sheet.
        if measures.sum() <= 0:
            raise ValueError(f"Empty deformable contact mesh for {self.shell_path}")
        per_node = np.repeat(measures / (elements.shape[1] * measures.sum()), elements.shape[1])
        self.node_weights = np.bincount(elements.ravel(), weights=per_node, minlength=len(nodes))

    def _nodes(self):
        if self.volume:
            return self.asset.root_view.get_collision_nodal_positions().numpy()[self.index]
        return as_torch(self.asset.data.nodal_pos_w)[self.index].cpu().numpy()

    def _support_at(self, node):
        # Find the nearest physical surface below this node. An intervening
        # collider blocks a ray even if the nominated worktop is also in range.
        nearest = np.inf
        support = None

        def report(hit):
            nonlocal nearest, support
            if hit.rigid_body in self.backing_paths:
                # This shape belongs to the parcel itself. Its GPU-driven motion
                # also makes CPU queries unreliable as a test for intervening cargo.
                return True
            if hit.rigid_body in self.links or hit.rigid_body in self.belts or hit.collision in self.belts:
                # GPU-resident moving shapes may have stale CPU scene-query poses.
                return True
            if hit.collision != self.shell_path and hit.distance < nearest:
                nearest = hit.distance
                path = hit.collision if hit.collision in self.gaps else hit.rigid_body
                gap = self.gaps.get(path)
                separation = hit.distance - GAP_TOLERANCE_M
                support = path if (gap is not None and hit.normal[2] > 0.7 and
                                   abs(separation - gap) <= GAP_TOLERANCE_M) else None
            return True

        origin = (float(node[0]), float(node[1]), float(node[2]) + GAP_TOLERANCE_M)
        self.query.raycast_all(origin, (0., 0., -1.), self.ray_length, report)
        return support

    def _near_supports(self, nodes):
        """Cull distant nodes at once before casting the short vertical rays."""
        low, high = nodes.min(axis=0), nodes.max(axis=0)
        low[2] -= self.ray_length
        high[2] += GAP_TOLERANCE_M
        found = False

        def report(hit):
            nonlocal found
            found = hit.collision in self.landing or hit.rigid_body in self.landing
            return not found

        self.query.overlap_box(tuple((high - low) / 2 + 1e-6), tuple((low + high) / 2),
                               (0., 0., 0., 1.), report, False)
        return found

    def supported_by_plates(self, paths):
        nodes = self._nodes()
        surface = nodes[self.surface_ids] if self.volume else nodes
        patches = list(self.moving.plate_top_points(surface, self.gaps, GAP_TOLERANCE_M, paths))
        if not patches:
            return False
        points = np.concatenate(patches)
        return (surrounds_center(points, self.node_weights @ nodes[:, :2]) and
                all(surrounds_center(points, as_torch(b.data.root_com_pose_w)[self.index, :2].cpu().numpy())
                    for b in self.backing_assets))

    def read(self):
        nodes = self._nodes()
        if not np.isfinite(nodes).all():
            raise RuntimeError(f"nonfinite surface nodes while scoring {self.shell_path}")
        robot = self.moving.near_link(nodes, self.faces, self.shell_margin)
        surface = nodes[self.surface_ids] if self.volume else nodes
        belt = self.moving.belt_contact(surface, self.gaps, GAP_TOLERANCE_M)
        worktop_points = []
        # Surface contact alone does not establish a landing. Require the
        # projected center inside the footprint supported by the named worktop.
        height_order = np.argsort(surface[:, 2])
        for start in range(0, len(surface), 32):
            patch = surface[height_order[start:start + 32]]
            if not self._near_supports(patch):
                continue
            for node in patch:
                if self._support_at(node) in self.landing:
                    worktop_points.append(node[:2])
        center_xy = self.node_weights @ nodes[:, :2]
        supported = surrounds_center(worktop_points, center_xy)
        if supported:
            # Enclosing each component COM also encloses the combined COM. A
            # rigid backing force gives no information about this support area.
            backing_centers = (as_torch(body.data.root_com_pose_w)[self.index, :2].cpu().numpy()
                               for body in self.backing_assets)
            supported = all(surrounds_center(worktop_points, center) for center in backing_centers)
        return robot, belt, bool(worktop_points), supported
