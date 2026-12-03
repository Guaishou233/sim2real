"""Bind the dynamic bodies already present in the task USD to Isaac Lab assets."""
from __future__ import annotations

import torch

from simulation_rl_infra.sim_tensors import as_torch
from .read import dynamic_body_prims, is_deformable_body


def configure_rigid_bodies(cfg, usd_path):
    from isaaclab.assets import DeformableObjectCfg, RigidObjectCfg
    from pxr import Usd

    source = Usd.Stage.Open(str(usd_path))
    root = source.GetDefaultPrim()
    if not root:
        raise ValueError(f"场景缺少 defaultPrim: {usd_path}")
    bindings = {}
    supports = {}
    for prim in dynamic_body_prims(root, include_deformables=True):
        suffix = str(prim.GetPath())[len(str(root.GetPath())):]
        if is_deformable_body(prim):
            asset_type, prefix = DeformableObjectCfg, "usd_deformable"
        else:
            asset_type, prefix = RigidObjectCfg, "usd_body"
        name = f"{prefix}_{len(bindings)}"
        setattr(cfg, name, asset_type(prim_path=cfg.stage.prim_path + suffix, spawn=None))
        bindings[suffix] = name
        owner = prim.GetRelationship("simrl:parcelOwner")
        if owner:
            targets = owner.GetTargets()
            if (len(targets) != 1 or not targets[0].HasPrefix(root.GetPath())
                    or not is_deformable_body(source.GetPrimAtPath(targets[0]))):
                raise ValueError(f"Parcel support {prim.GetPath()} must reference one deformable body in its scene")
            owner_suffix = str(targets[0])[len(str(root.GetPath())):]
            supports.setdefault(owner_suffix, []).append(suffix)
    return bindings, {owner: tuple(members) for owner, members in supports.items()}


class SceneRigidBodies:
    """USD dynamic bodies, with world poses batched in environment order."""

    def __init__(self, scene, bindings, roots, stage, device):
        import numpy as np
        from pxr import Usd, UsdGeom
        from .deformable_frame import authored_deformable_state

        self.assets = {suffix: scene[name] for suffix, name in bindings.items()}
        self.deformables = {}
        self.num_envs = len(roots)
        self.paths = [root + suffix for suffix in bindings for root in roots]
        poses = []
        xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        self._initial_nodes = {
            suffix: torch.as_tensor(np.stack([
                authored_deformable_state(stage.GetPrimAtPath(root + suffix), xforms) for root in roots
            ]), device=device, dtype=torch.float32)
            for suffix, name in bindings.items() if name in scene.deformable_objects
        }
        for path in self.paths:
            matrix = xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
            quat = matrix.RemoveScaleShear().ExtractRotationQuat()
            poses.append((*matrix.ExtractTranslation(), *quat.GetImaginary(), quat.GetReal()))
        self.initial_poses = torch.tensor(poses, device=device, dtype=torch.float32).reshape(-1, 7)

    def validate(self):
        from .deformable_frame import DeformableFrame

        for i, (suffix, asset) in enumerate(self.assets.items()):
            if not asset.is_initialized or asset.num_instances != self.num_envs:
                raise RuntimeError(f"场景刚体 {suffix} 未在全部 {self.num_envs} 个环境中绑定")
            if suffix in self._initial_nodes and suffix not in self.deformables:
                group = slice(i * self.num_envs, (i + 1) * self.num_envs)
                self.deformables[suffix] = DeformableFrame(asset, self.initial_poses[group], self._initial_nodes[suffix])

    def pose(self, suffix):
        if suffix in self.deformables:
            return self.deformables[suffix].pose()
        return as_torch(self.assets[suffix].data.root_link_pose_w)

    def velocity(self, suffix):
        if suffix in self.deformables:
            return self.deformables[suffix].velocity()
        return as_torch(self.assets[suffix].data.root_com_vel_w)

    def poses(self):
        return torch.cat([self.pose(suffix) for suffix in self.assets])

    def velocities(self):
        return torch.cat([self.velocity(suffix) for suffix in self.assets])

    def write(self, mask, *, poses=None, velocities=None):
        """Only selected instances receive writes. Public index setters take compact rows."""
        for index, (suffix, asset) in enumerate(self.assets.items()):
            group = slice(index * self.num_envs, (index + 1) * self.num_envs)
            ids = mask[group].nonzero().flatten()
            if not ids.numel():
                continue
            pose = poses[group][ids] if poses is not None else None
            velocity = velocities[group][ids] if velocities is not None else None
            if suffix in self.deformables:
                self.deformables[suffix].write(ids, pose, velocity)
                continue
            if pose is not None:
                asset.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
            if velocity is not None:
                asset.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)

    def reset(self, env_ids=None, *, suffixes=None):
        selection = slice(None) if env_ids is None else env_ids
        for i, (suffix, asset) in enumerate(self.assets.items()):
            if suffixes is not None and suffix not in suffixes:
                continue
            pose = self.initial_poses[i * self.num_envs:(i + 1) * self.num_envs][selection]
            if not len(pose):
                continue
            if suffix in self.deformables:
                self.deformables[suffix].reset(env_ids)
                continue
            asset.reset(env_ids=env_ids)
            asset.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            asset.write_root_com_velocity_to_sim_index(
                root_velocity=pose.new_zeros((len(pose), 6)), env_ids=env_ids)
