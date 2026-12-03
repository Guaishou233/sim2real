"""Whole-parcel frame fitted to the live nodes of an Isaac Lab deformable body."""

import numpy as np
import torch

from simulation_rl_infra.sim_tensors import as_torch


def authored_deformable_state(root, xforms):
    """Read the explicit simulation mesh before PhysX integrates its first step."""
    from pxr import Usd, UsdGeom

    simulation_apis = {"OmniPhysicsSurfaceDeformableSimAPI", "OmniPhysicsVolumeDeformableSimAPI"}
    meshes = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
              if simulation_apis.intersection(p.GetPrimTypeInfo().GetAppliedAPISchemas())]
    if len(meshes) != 1:
        raise ValueError(f"形变物品 {root.GetPath()} 需要一个已定义的模拟网格")
    mesh = UsdGeom.PointBased(meshes[0])
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    transform = np.asarray(xforms.GetLocalToWorldTransform(meshes[0]))
    # USD matrices use row vectors and store translation in the last row.
    world = points @ transform[:3, :3] + transform[3, :3]
    velocities = mesh.GetVelocitiesAttr().Get()
    speeds = np.zeros_like(world) if not velocities else np.asarray(velocities) @ transform[:3, :3]
    return np.concatenate((world, speeds), axis=1)


class DeformableFrame:
    def __init__(self, asset, initial_pose, initial_state):
        from isaaclab.utils.math import matrix_from_quat

        self.asset = asset
        self.initial_state = initial_state
        if self.initial_state.shape != as_torch(asset.data.default_nodal_state_w).shape:
            raise ValueError("形变纸箱物理节点数与 USD 模拟网格不一致")
        # Recover the original USD frame, including any offset between the body
        # prim and the mesh centroid. Nodes and default states are in world space.
        self.rest_local = ((self.initial_state[..., :3] - initial_pose[:, None, :3])
                           @ matrix_from_quat(initial_pose[:, 3:]))
        self.rest_mean = self.rest_local.mean(dim=1, keepdim=True)
        self.rest_centered = self.rest_local - self.rest_mean

    def _fit(self):
        nodes = as_torch(self.asset.data.nodal_pos_w)
        mean = nodes.mean(dim=1, keepdim=True)
        covariance = (nodes - mean).transpose(1, 2) @ self.rest_centered
        # Kabsch fit with a proper rotation. A locally crushed corner may bend
        # through its rest plane without changing the parcel's global handedness.
        u, _, vh = torch.linalg.svd(covariance)
        sign = torch.linalg.det(u @ vh).sign()
        u = torch.cat((u[..., :2], u[..., 2:] * sign[:, None, None]), dim=-1)
        rotation = u @ vh
        origin = mean - self.rest_mean @ rotation.transpose(1, 2)
        return origin.squeeze(1), rotation

    def pose(self):
        from isaaclab.utils.math import quat_from_matrix

        origin, rotation = self._fit()
        return torch.cat((origin, quat_from_matrix(rotation)), dim=-1)

    def displacements(self):
        """World-space node displacement after removing the fitted rigid motion (m)."""
        origin, rotation = self._fit()
        fitted = self.rest_local @ rotation.transpose(1, 2) + origin[:, None]
        return as_torch(self.asset.data.nodal_pos_w) - fitted

    def velocity(self):
        """Translation of the node centroid and least-squares angular velocity."""
        nodes = as_torch(self.asset.data.nodal_pos_w)
        velocities = as_torch(self.asset.data.nodal_vel_w)
        offsets = nodes - nodes.mean(dim=1, keepdim=True)
        linear = velocities.mean(dim=1, keepdim=True)
        moments = offsets.transpose(1, 2) @ offsets
        identity = torch.eye(3, device=nodes.device, dtype=nodes.dtype)
        inertia = moments.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None] * identity - moments
        momentum = torch.cross(offsets, velocities - linear, dim=-1).sum(1)
        angular = torch.linalg.solve(inertia, momentum.unsqueeze(-1)).squeeze(-1)
        return torch.cat((linear.squeeze(1), angular), dim=1)

    def reset(self, env_ids):
        rows = slice(None) if env_ids is None else env_ids
        if env_ids is not None:
            # The indexed writer marks the whole cache current. Refresh unselected
            # rows first so another environment can read its latest physics state.
            _ = self.asset.data.nodal_state_w
        self.asset.write_nodal_state_to_sim_index(self.initial_state[rows], env_ids=env_ids)

    def write(self, ids, poses, velocities):
        from isaaclab.utils.math import matrix_from_quat

        nodes = as_torch(self.asset.data.nodal_pos_w)[ids]
        if poses is not None:
            origin, rotation = self._fit()
            local = (nodes - origin[ids, None]) @ rotation[ids]
            nodes = local @ matrix_from_quat(poses[:, 3:]).transpose(1, 2) + poses[:, None, :3]
            self.asset.write_nodal_pos_to_sim_index(nodes, env_ids=ids)
        if velocities is not None:
            _ = self.asset.data.nodal_vel_w
            offsets = nodes - nodes.mean(dim=1, keepdim=True)
            nodal_velocity = velocities[:, None, :3] + torch.cross(
                velocities[:, None, 3:].expand_as(offsets), offsets, dim=-1,
            )
            self.asset.write_nodal_velocity_to_sim_index(nodal_velocity, env_ids=ids)
