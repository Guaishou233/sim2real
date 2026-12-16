"""Extract a world-space support surface and project the TCP workspace."""
from dataclasses import dataclass

import numpy as np

SQUARE_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])


def _in_triangles(points, triangles):
    """Barycentric XY containment, broadcast over points and triangles."""
    a, b, c = np.moveaxis(triangles, -2, 0)
    ab, ac = b - a, c - a
    dx, dy = np.moveaxis(points - a, -1, 0)
    det = ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0]
    valid = np.abs(det) > 1e-12
    denom = np.where(valid, det, 1.)
    u = (dx * ac[..., 1] - dy * ac[..., 0]) / denom
    v = (ab[..., 0] * dy - ab[..., 1] * dx) / denom
    return valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)


@dataclass
class Tabletop:
    height: float
    triangles_xy: np.ndarray

    @classmethod
    def from_cube(cls, prim):
        """Use the same box as PhysX, including its scale and the scene's placement."""
        from pxr import Usd, UsdGeom, UsdPhysics

        cube = UsdGeom.Cube(prim)
        if not cube or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("工作台需要盒形碰撞体")
        world = np.array(cube.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        local = np.column_stack((SQUARE_CORNERS, np.ones(4))) * (cube.GetSizeAttr().Get() / 2)
        corners = local @ world[:3, :3] + world[3, :3]
        if np.ptp(corners[:, 2]) > 1e-5 or world[2, 2] <= 0:
            raise ValueError("工作台碰撞体的顶面必须水平朝上")
        return cls(float(corners[0, 2]), corners[[[0, 1, 2], [0, 2, 3]], :2])

    @classmethod
    def from_mesh(cls, prim, marker=None):
        from pxr import Usd, UsdGeom

        mesh = UsdGeom.Mesh(prim)
        if not mesh or not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError("工作台需要原场景的三角网格")
        world = np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices = np.asarray(mesh.GetPointsAttr().Get()) @ world[:3, :3] + world[3, :3]
        faces = vertices[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
        horizontal = faces[np.ptp(faces[:, :, 2], axis=1) < .0001]
        levels = np.mean(horizontal[:, :, 2], axis=1)
        if marker is None:
            # The broad, upward-facing plane is the working surface. The mesh
            # also includes a raised lip, leg joints and the slab's underside.
            areas = np.cross(horizontal[:, 1] - horizontal[:, 0], horizontal[:, 2] - horizontal[:, 0])[:, 2]
            areas *= np.sign(np.linalg.det(world[:3, :3]))
            if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                areas *= -1
            upward = np.flatnonzero(areas > 1e-12)
            if not len(upward):
                raise ValueError("工作台网格缺少朝上的水平支撑面")
            ordered = upward[np.argsort(levels[upward])]
            groups = np.split(ordered, np.flatnonzero(np.diff(levels[ordered]) > .0001) + 1)
            selected = max(groups, key=lambda g: (areas[g].sum(), levels[g].mean()))
            height = float(np.average(levels[selected], weights=areas[selected]))
            return cls(height, horizontal[selected, :, :2])
        under_marker = _in_triangles(marker[:2], horizontal[:, :, :2])
        if not under_marker.any():
            raise ValueError("objectpoint 下方缺少水平台面")
        height = float(levels[under_marker].max())
        surface = horizontal[np.abs(levels - height) < .0001]
        return cls(height, surface[:, :, :2])

    def contains(self, points):
        """2-D triangle membership preserves the worktop outline and its cutouts."""
        return _in_triangles(np.asarray(points)[..., None, :], self.triangles_xy).any(axis=-1)

    def project(self, samples_by_arm, pitch=.025):
        """Assign above-table samples to common XY cells. Bits 1/2 denote left/right."""
        cells_by_arm = [np.unique(np.floor(p[p[:, 2] >= self.height, :2] / pitch).astype(int), axis=0)
                        for p in samples_by_arm]
        sizes = [len(cells) for cells in cells_by_arm]
        keys, inverse = np.unique(np.concatenate(cells_by_arm), axis=0, return_inverse=True)
        mask = np.zeros(len(keys), dtype=np.uint8)
        np.bitwise_or.at(mask, inverse, np.repeat([1, 2], sizes).astype(np.uint8))
        centers = (keys + .5) * pitch
        corners = centers[:, None, :] + .5 * pitch * SQUARE_CORNERS
        on_surface = self.contains(corners).all(axis=1)
        xy = corners[on_surface]
        z = np.full((*xy.shape[:2], 1), self.height + .0002)
        return np.concatenate([xy, z], axis=2), mask[on_surface]


def cube_bottom_height(poses, sizes):
    """Lowest corner of each box, given its scalar edge or three local dimensions."""
    from scipy.spatial.transform import Rotation

    axes_z = Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2, :]
    dimensions = np.asarray(sizes)
    if dimensions.ndim == 1:
        dimensions = dimensions[:, None]
    return poses[:, 2] - .5 * np.sum(dimensions * np.abs(axes_z), axis=1)
