"""Move the ATOM sorting bin at reset and check its footprint against actual cartons."""
import numpy as np
from scipy.spatial.transform import Rotation

from simulation_rl_infra.tasks.lemo_tabletop import SQUARE_CORNERS


def _half_extents_xy(pose, size):
    """Project all eight corners, including a carton's measured roll and pitch."""
    axes = Rotation.from_quat(np.asarray(pose)[..., 3:]).as_matrix()
    return (np.abs(axes[..., :2, :]) @ (np.asarray(size)[..., None] / 2))[..., 0]


class MedicineBin:
    def __init__(self, runtime, name="WhiteBin"):
        import torch
        import warp as wp
        from pxr import Usd, UsdGeom

        root = runtime.sim.stage.GetPrimAtPath(runtime.scene_root + "/" + name)
        if not root:
            raise ValueError("The ATOM scene is missing its white bin")
        self.floor_path = str(root.GetPath().AppendChild("Floor"))
        self.walls_path = str(root.GetPath().AppendChild("Walls"))
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

        def extent(path):
            prim = root.GetPrimAtPath(path)
            return bounds.ComputeRelativeBound(prim, root).ComputeAlignedRange()

        floor = extent("Floor/Base")
        self.outer_xy = np.array(floor.GetSize())[:2]
        self.floor_thickness = float(floor.GetMax()[2])
        self.rim_height = float(extent("Walls/North").GetMax()[2])
        self.inner_xy = np.array([
            extent("Walls/East").GetMin()[0] - extent("Walls/West").GetMax()[0],
            extent("Walls/North").GetMin()[1] - extent("Walls/South").GetMax()[1],
        ])
        paths = [self.floor_path, self.walls_path]
        self.view = runtime.physics_sim_view.create_rigid_body_view(paths)
        if sorted(self.view.prim_paths) != sorted(paths):
            raise RuntimeError("Could not bind the ATOM bin floor and walls")
        self._parked = wp.to_torch(self.view.get_transforms()).clone()
        self._indices = wp.from_torch(torch.arange(len(paths), device=self._parked.device, dtype=torch.int32))

    def _move(self, poses):
        import warp as wp

        # Teleport both halves in one write before stepping. Each kinematic
        # body stays at that pose without a swept movement across the table.
        self.view.set_transforms(wp.from_torch(poses), self._indices)

    def park(self):
        """Clear the previous episode's bin before the next set of cartons settles."""
        self._move(self._parked)

    def place(self, xy, table_height):
        poses = self._parked.clone()
        poses[:, :3] = poses.new_tensor([*xy, table_height])
        self._move(poses)

    def contains(self, xy, pose_xyzw, size):
        """Whether the entire horizontal projection fits within the four interior faces."""
        dist = np.abs(np.asarray(pose_xyzw)[:2] - xy)
        return bool(np.all(dist + _half_extents_xy(pose_xyzw, size) <= self.inner_xy / 2))

    def clear_of(self, xy, pose, size, clearance=.03):
        """Keep the bin's outer footprint clear of a carton and its approach margin."""
        separation = np.abs(np.asarray(pose)[:2] - xy) - self.outer_xy / 2 - _half_extents_xy(pose, size)
        return bool(np.any(separation > clearance))

    def candidates(self, rng, tabletop, projection, side, poses, sizes, *, attempts=160):
        """Yield distinct placement proposals in the releasing arm's projected cells.

        The route planner still has to verify the actual loaded descent and open-hand
        retreat before accepting a proposal. Axis-aligned carton envelopes here
        conservatively exclude locations near the initial grasp and the distractors.
        """
        corners, masks = projection
        cells = np.flatnonzero(masks & (1 << side))
        if not cells.size:
            return
        half_sizes = _half_extents_xy(poses, sizes)
        carton_xy = np.asarray(poses)[:, :2]
        footprint = SQUARE_CORNERS * (self.outer_xy / 2 + .005)
        for cell in rng.choice(cells, size=attempts):
            tile = corners[cell, :, :2]
            xy = rng.uniform(tile.min(axis=0), tile.max(axis=0))
            if not tabletop.contains(xy + footprint).all():
                continue
            gap = np.abs(carton_xy - xy) - self.outer_xy / 2 - half_sizes
            if (gap > .03).any(axis=1).all():
                yield xy
