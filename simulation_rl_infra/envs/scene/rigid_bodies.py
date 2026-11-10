"""Bind the dynamic bodies already present in the task USD to Isaac Lab assets."""
from __future__ import annotations

import torch

from simulation_rl_infra.sim_tensors import as_torch
from .read import dynamic_body_prims
from .scene_cfg import scene_asset_expr


def configure_rigid_bodies(cfg, usd_path):
    from isaaclab.assets import RigidObjectCfg
    from pxr import Usd

    source = Usd.Stage.Open(str(usd_path))
    root = source.GetDefaultPrim()
    if not root:
        raise ValueError(f"场景缺少 defaultPrim: {usd_path}")
    bindings = {}
    for prim in dynamic_body_prims(root):
        suffix = str(prim.GetPath())[len(str(root.GetPath())):]
        name = f"usd_body_{len(bindings)}"
        setattr(cfg, name, RigidObjectCfg(prim_path=scene_asset_expr() + suffix, spawn=None))
        bindings[suffix] = name
    return bindings


class SceneRigidBodies:
    """One RigidObject per USD body, with instances batched in environment order."""

    def __init__(self, scene, bindings, roots, stage, device):
        from pxr import Usd, UsdGeom

        self.assets = {suffix: scene[name] for suffix, name in bindings.items()}
        self.num_envs = len(roots)
        self.paths = [root + suffix for suffix in bindings for root in roots]
        poses = []
        xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        for path in self.paths:
            matrix = xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
            quat = matrix.RemoveScaleShear().ExtractRotationQuat()
            poses.append((*matrix.ExtractTranslation(), *quat.GetImaginary(), quat.GetReal()))
        self.initial_poses = torch.tensor(poses, device=device, dtype=torch.float32).reshape(-1, 7)

    def validate(self):
        for suffix, asset in self.assets.items():
            if not asset.is_initialized or asset.num_instances != self.num_envs:
                raise RuntimeError(f"场景刚体 {suffix} 未在全部 {self.num_envs} 个环境中绑定")

    def poses(self):
        return torch.cat([as_torch(asset.data.root_link_pose_w) for asset in self.assets.values()])

    def velocities(self):
        return torch.cat([as_torch(asset.data.root_com_vel_w) for asset in self.assets.values()])

    def write(self, mask, *, poses=None, velocities=None):
        """Only selected instances receive writes. Public index setters take compact rows."""
        for index, asset in enumerate(self.assets.values()):
            group = slice(index * self.num_envs, (index + 1) * self.num_envs)
            ids = mask[group].nonzero().flatten()
            if not ids.numel():
                continue
            if poses is not None:
                asset.write_root_link_pose_to_sim_index(root_pose=poses[group][ids], env_ids=ids)
            if velocities is not None:
                asset.write_root_com_velocity_to_sim_index(root_velocity=velocities[group][ids], env_ids=ids)

    def reset(self, env_ids=None, *, suffixes=None):
        selection = slice(None) if env_ids is None else env_ids
        for i, (suffix, asset) in enumerate(self.assets.items()):
            if suffixes is not None and suffix not in suffixes:
                continue
            pose = self.initial_poses[i * self.num_envs:(i + 1) * self.num_envs][selection]
            if not len(pose):
                continue
            asset.reset(env_ids=env_ids)
            asset.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            asset.write_root_com_velocity_to_sim_index(
                root_velocity=pose.new_zeros((len(pose), 6)), env_ids=env_ids)
