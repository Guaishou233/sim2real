"""Configurable joint-action boundary, independent of policy, task and simulator imports.

Each configured arm contributes [joints..., gripper]. Robot names select runtime
articulations; asset_side selects an arm within an asset (including a bimanual one).
Units, zero offsets and directions belong here, never in the policy network.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch

from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.sim_tensors import as_torch


def default_joint_config(spawns) -> dict:
    """Derive the joint layout from scene assets when no explicit layout is supplied."""
    arms = []
    for spawn in spawns:
        if spawn.control == "none":
            continue
        if spawn.control != "joint":
            raise ValueError(f"unsupported robot control {spawn.control!r}; configure joint targets")
        asset = get_robot_asset(spawn.asset_id)
        arms.extend({"robot": spawn.name, "asset_side": side}
                    for side in ("left", "right") if asset.arm_joints(side))
    return {"mode": "absolute", "units": "degrees", "gripper_range": [0, 100],
            "max_step_radians": 0.15, "arms": arms}


@dataclass(frozen=True)
class GripperVia:
    """Interpolate through a resting hand without changing the mean encoder fraction."""
    start: float
    fraction: float
    residual: dict[str, float]

    @classmethod
    def build(cls, endpoints, via, start):
        fractions = [(via[k] - c) / (o - c) for k, c, o in endpoints]
        if not 0 <= start < min(fractions) <= max(fractions) < 1:
            raise ValueError("Intermediate gripper pose must lie between the linear range and full opening")
        mean = sum(fractions) / len(fractions)
        return cls(start, mean, {k: via[k] - (c + mean * (o - c)) for k, c, o in endpoints})

    def weight(self, fraction):
        up = (fraction - self.start) / (self.fraction - self.start)
        down = (1. - fraction) / (1. - self.fraction)
        return up.clip(0, 1) * down.clip(0, 1)


@dataclass(frozen=True)
class ArmBinding:
    robot: str
    joints: tuple[str, ...]
    gripper: tuple[tuple[str, float, float], ...]  # name, closed, open
    signs: tuple[float, ...]
    offsets: tuple[float, ...]  # simulator radians
    via: GripperVia | None = None


class JointActionSpec:
    def __init__(self, config: dict, spawns) -> None:
        self.mode = config.get("mode", "absolute")
        self.units = config.get("units", "degrees")
        self.gripper_range = tuple(float(v) for v in config.get("gripper_range", [0, 100]))
        self.max_step = config.get("max_step_radians")
        if self.mode not in {"absolute", "default_offset"} or self.units not in {"degrees", "radians"}:
            raise ValueError("action adapter requires absolute/default_offset and degrees/radians")
        if len(self.gripper_range) != 2 or self.gripper_range[1] <= self.gripper_range[0]:
            raise ValueError("gripper_range must be [closed, open] with closed < open")
        if self.max_step is not None and float(self.max_step) <= 0:
            raise ValueError("max_step_radians must be positive")
        by_name = {s.name: s for s in spawns}
        self.arms = []
        occupied = set()
        for item in config.get("arms", []):
            name = item["robot"]
            if name not in by_name:
                raise ValueError(f"action arm {name!r} not in scene robots {list(by_name)}")
            asset = get_robot_asset(by_name[name].asset_id)
            side = item.get("asset_side", asset.active_side)
            if side not in {"left", "right"}:
                raise ValueError(f"invalid asset_side: {side}")
            joints = tuple(item.get("joints") or asset.arm_joints(side))
            opened, closed = asset.gripper_command(side, "open"), asset.gripper_command(side, "close")
            grip = item.get("gripper") or {k: [closed[k], opened[k]] for k in opened}
            gripper = tuple((k, float(v[0]), float(v[1])) for k, v in grip.items())
            signs = tuple(float(v) for v in item.get("signs", [1] * len(joints)))
            offsets = tuple(float(v) for v in item.get("offsets_radians", [0] * len(joints)))
            if not joints or not gripper or len(signs) != len(joints) or len(offsets) != len(joints):
                raise ValueError(f"incomplete joint/gripper calibration for {name}/{side}")
            if any(v not in {-1, 1} for v in signs) or any(c == o for _, c, o in gripper):
                raise ValueError("joint signs must be +/-1 and gripper endpoints must differ")
            keys = [(name, j) for j in joints] + [(name, j) for j, _, _ in gripper]
            if len(set(keys)) != len(keys) or occupied.intersection(keys):
                raise ValueError("action bindings must not command the same joint twice")
            occupied.update(keys)
            via = None
            if "gripper_via" in item:
                via = GripperVia.build(gripper, item["gripper_via"], item["gripper_via_start"])
            elif not item.get("gripper") and asset.gripper_via:
                via = GripperVia.build(gripper, asset.gripper_via, asset.gripper_via_start)
            self.arms.append(ArmBinding(name, joints, gripper, signs, offsets, via))
        if not self.arms:
            raise ValueError("action_adapter.arms must select at least one arm")
        self.action_dim = sum(len(a.joints) + 1 for a in self.arms)
        if int(config.get("action_dim", self.action_dim)) != self.action_dim:
            raise ValueError("declared action_dim does not match configured arms")
        offset = 0
        self.gripper_indices = []
        for arm in self.arms:
            offset += len(arm.joints)
            self.gripper_indices.append(offset)
            offset += 1

    def to_config(self) -> dict:
        """Canonical action metadata for trajectories and model calibration."""
        return {
            "action_dim": self.action_dim, "mode": self.mode, "units": self.units,
            "gripper_range": list(self.gripper_range), "max_step_radians": self.max_step,
            "arms": [{"robot": arm.robot, "joints": list(arm.joints),
                      "signs": list(arm.signs), "offsets_radians": list(arm.offsets),
                      **({"gripper_via_start": arm.via.start,
                         "gripper_via": {k: c + arm.via.fraction * (o - c) + arm.via.residual[k]
                                         for k, c, o in arm.gripper}} if arm.via else {}),
                     "gripper": {name: [closed, opened] for name, closed, opened in arm.gripper}}
                     for arm in self.arms],
        }

    def bind(self, robots: dict[str, Any]) -> JointActionAdapter:
        return JointActionAdapter(self, robots)


class JointActionAdapter:
    def __init__(self, spec: JointActionSpec, robots: dict[str, Any]) -> None:
        self.spec, self.robots = spec, robots
        self.targets = {}
        self.indices = []
        self.grippers = []
        occupied = set()
        for arm in spec.arms:
            robot = robots[arm.robot]
            names = list(robot.joint_names)
            gripper = []
            for expression, closed, opened in arm.gripper:
                matches = [expression] if expression in names else [j for j in names if re.fullmatch(expression, j)]
                if not matches:
                    raise ValueError(f"missing gripper joints on {arm.robot}: {expression}")
                gripper.extend((j, closed, opened) for j in matches)
            required = list(arm.joints) + [j for j, _, _ in gripper]
            missing = set(required) - set(names)
            if missing:
                raise ValueError(f"missing joints on {arm.robot}: {sorted(missing)}")
            keys = [(arm.robot, j) for j in required]
            if len(set(keys)) != len(keys) or occupied.intersection(keys):
                raise ValueError("resolved action bindings command the same joint twice")
            occupied.update(keys)
            if arm.robot not in self.targets:
                self.targets[arm.robot] = as_torch(robot.data.default_joint_pos).clone()
            self.indices.append(([names.index(j) for j in arm.joints], [names.index(j) for j, _, _ in gripper]))
            self.grippers.append(gripper)

    def reset(self, env_ids=None) -> None:
        for name, target in self.targets.items():
            robot = self.robots[name]
            defaults = as_torch(robot.data.default_joint_pos)
            if env_ids is None:
                target.copy_(defaults)
                robot.set_joint_position_target(target)
            else:
                selected = defaults[env_ids]
                target[env_ids] = selected
                robot.set_joint_position_target(selected, env_ids=env_ids)

    def apply(self, actions) -> None:
        sample = next(iter(self.targets.values()))
        a = torch.as_tensor(actions, device=sample.device, dtype=sample.dtype)
        if a.ndim == 1:
            a = a.unsqueeze(0)
        if a.shape != (sample.shape[0], self.spec.action_dim) or not torch.isfinite(a).all():
            raise ValueError(f"expected finite actions ({sample.shape[0]}, {self.spec.action_dim}), got {tuple(a.shape)}")
        lo, hi = self.spec.gripper_range
        offset = 0
        for arm, (ids, grips), gripper in zip(self.spec.arms, self.indices, self.grippers):
            robot, target = self.robots[arm.robot], self.targets[arm.robot]
            q = a[:, offset:offset + len(ids)]
            if self.spec.units == "degrees":
                q = torch.deg2rad(q)
            q = q * q.new_tensor(arm.signs) + q.new_tensor(arm.offsets)
            if self.spec.mode == "default_offset":
                q = q + as_torch(robot.data.default_joint_pos)[:, ids]
            if self.spec.max_step is not None:
                previous = target[:, ids]
                q = previous + (q - previous).clamp(-float(self.spec.max_step), float(self.spec.max_step))
            target[:, ids] = q
            fraction = ((a[:, offset + len(ids)] - lo) / (hi - lo)).clamp(0, 1)
            weight = arm.via.weight(fraction) if arm.via else None
            for index, (name, closed, opened) in zip(grips, gripper):
                value = closed + fraction * (opened - closed)
                if arm.via:
                    value = value + weight * arm.via.residual[name]
                target[:, index] = value
            offset += len(ids) + 1
        for name, target in self.targets.items():
            robot = self.robots[name]
            limits = as_torch(robot.data.soft_joint_pos_limits)
            target.copy_(torch.maximum(torch.minimum(target, limits[..., 1]), limits[..., 0]))
            robot.set_joint_position_target(target)

    def observe(self) -> torch.Tensor:
        return self._policy_units({name: as_torch(self.robots[name].data.joint_pos) for name in self.targets})

    def commanded(self) -> torch.Tensor:
        """Last applied targets after step and asset limits, in the same units as observe()."""
        return self._policy_units(self.targets)

    def _policy_units(self, positions) -> torch.Tensor:
        parts = []
        lo, hi = self.spec.gripper_range
        for arm, (ids, grips), gripper in zip(self.spec.arms, self.indices, self.grippers):
            robot = self.robots[arm.robot]
            measured = positions[arm.robot]
            q = measured[:, ids]
            if self.spec.mode == "default_offset":
                q = q - as_torch(robot.data.default_joint_pos)[:, ids]
            q = (q - q.new_tensor(arm.offsets)) * q.new_tensor(arm.signs)
            if self.spec.units == "degrees":
                q = torch.rad2deg(q)
            fractions = [(measured[:, i] - c) / (o - c)
                         for i, (_, c, o) in zip(grips, gripper)]
            g = torch.stack(fractions, -1).mean(-1, keepdim=True).clamp(0, 1)
            parts.extend([q, lo + (hi - lo) * g])
        return torch.cat(parts, -1)
