"""Collect successful independent PhysX rollouts, including all robot bodies for USD replay."""

import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

from simulation_rl_infra.envs import build_scripted_cfg
from simulation_rl_infra.envs.atom_medicine_env import AtomMedicineEnv
from simulation_rl_infra.envs.lemo_reach_env import LayoutError
from simulation_rl_infra.sim_tensors import as_torch
from simulation_rl_infra.tasks.atom_bin import MedicineBin
from simulation_rl_infra.tasks.atom_medicines import Medicine
from simulation_rl_infra.tasks.atom_reach import AtomReachArm
from simulation_rl_infra.tasks.lemo_tabletop import SQUARE_CORNERS

from .layout import BIN_SIZES, CHANGES, dump, propose


class FamilyEnv(AtomMedicineEnv):
    max_layout_attempts = 1

    def arm_type(self, runtime, asset, side, binding):
        return AtomReachArm(runtime, asset, side, binding, ik_device=self.ik_device)

    def _open(self):
        super()._open()
        if self.runtime.device == "cpu":
            self.runtime.sim.set_setting("/physics/disableContactProcessing", False)
        if abs(self.dt - 1 / 120) > 1e-8:
            raise ValueError("Expected 120 Hz")
        self.bins = {"WhiteBin": self.bin, "BlueBin": MedicineBin(self.runtime, "BlueBin")}
        self.caches = {k: {} for k in self.bins}
        for k, b in self.bins.items():
            np.testing.assert_allclose(b.outer_xy, BIN_SIZES[k], atol=1e-6)
        print("TABLE", self.tabletop.triangles_xy, "SHOULDERS", [a.origin for a in self.arms])

    def _select_objects(self):
        self.bin.park()
        key = self.row["bin"]
        self.bin, self.contact_cache = self.bins[key], self.caches[key]
        self.filters[-3:-1] = [self.bin.floor_path, self.bin.walls_path]
        items = {m.product_id: m for m in self.catalog}
        selected = [items[k] for k in self.row["ids"]]
        self.object_paths = [item.suffix for item in selected]
        self.dimensions = np.array([item.size_m for item in selected])
        self.names = [item.name for item in selected]

    def _randomize(self):
        xy = np.array(self.row["bin_xy"])
        if not self.tabletop.contains(xy + SQUARE_CORNERS * (self.bin.outer_xy / 2 + 0.005)).all():
            return False
        poses = []
        for (x, y, yaw), size in zip(self.row["poses"], self.dimensions, strict=True):
            rot = Rotation.from_euler("z", yaw)
            pose = np.r_[x, y, self.tabletop.height + size[2] / 2, rot.as_quat()]
            if not self._fits_table(pose[:2], rot, size) or not self.bin.clear_of(xy, pose, size):
                return False
            for j, other in enumerate(poses):
                if np.linalg.norm(pose[:2] - other[:2]) < (
                    0.5 * (np.linalg.norm(size[:2]) + np.linalg.norm(self.dimensions[j, :2])) + 0.018
                ):
                    return False
            poses.append(pose)
        bodies = self.runtime.bodies
        for path, pose in zip(self.object_paths, poses, strict=True):
            bodies.assets[path].write_root_link_pose_to_sim_index(
                root_pose=bodies.pose(path).new_tensor(pose[None])
            )
        self.spawn_poses = np.stack(poses)
        return True

    def _plan_selected(self, obs):
        super()._plan_selected(
            obs, index=0, bin_candidates=[np.asarray(self.row["bin_xy"])], required_route=self.row.get("route","direct")
        )


def record(env, out, seed):
    start = time.monotonic()
    try:
        obs, _ = env.reset(seed=seed, options={"place_hand":env.row.get("placement_arm","left")})
    except LayoutError as e:
        return str(e)
    robot = env.runtime.robot
    cmd = robot.actuators.target_command
    position, velocity, effort = cmd.position.torch, cmd.velocity.torch, cmd.effort.torch
    controls, actions, phases, links, joints, poses, forces = [], [], [], [], [], [], []
    initial = obs["medicine_poses"].copy()
    while env.runtime.sim.is_running():
        action = env.next_action().copy()
        obs, _, success, timeout, info = env.step(action)
        actions.append(action)
        phases.append(info["phase"])
        controls.append(np.stack([t[0].cpu().numpy() for t in (position, velocity, effort)]))
        if env.tick % 4 == 0:
            poses.append(obs["medicine_poses"].copy())
            links.append(as_torch(robot.data.body_link_pose_w)[0].cpu().numpy().copy())
            joints.append(as_torch(robot.data.joint_pos)[0].cpu().numpy().copy())
            forces.append(env.contacts[0].get_normal_contact_force_matrix(env.dt).numpy()[0].copy())
        if timeout:
            print("LAST", info)
            return info["failure_reason"]
        if success:
            if info["route"] != env.row.get("route","direct"):
                return "route_changed"
            break
    else:
        raise RuntimeError("Physics interrupted")
    shift = np.linalg.norm(np.array(poses)[:, 1:, :3] - initial[1:, :3], axis=2).max()
    if shift > 0.001:
        return "background moved"
    if np.ptp(np.asarray(controls)[:, 0], axis=0).max() < 0.01:
        raise ValueError("Missing target commands")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "raw.npz",
        joint_names=robot.joint_names,
        link_names=robot.body_names,
        links=links,
        controls=controls,
        actions=actions,
        phases=phases,
        joints=joints,
        poses=poses,
        forces=forces,
        filters=env.filters,
        bin_pose=env.route_metadata["bin_pose_world"],
        initial=initial,
    )
    dump(
        out / "record.json",
        {
            "layout": env.row,
            "seed": seed,
            "success": True,
            "outcome": info,
            "route_metadata":env.route_metadata,
            "physics_device": env.runtime.device,
            "steps": env.tick,
            "seconds": time.monotonic() - start,
            "background_drift_m": shift,
        },
    )
    print("ACCEPT", out, env.tick, "steps", round(time.monotonic() - start, 2), "s")
    return None


def run(work, groups, cpu=False):
    cfg = json.loads((work / "config.json").read_text())
    task = build_scripted_cfg("atom_medicine", usd_path=str(work / "physics.usda"))
    env = FamilyEnv(task, physics_device="cpu" if cpu else None)
    env.ik_device = task.device
    keys = sorted({k for g in cfg["groups"] for k in g["ids"]})
    env.catalog = [Medicine(k, cfg["models"][k]["name_zh"], tuple(cfg["models"][k]["size_m"])) for k in keys]
    try:
        for group in cfg["groups"]:
            n = group["group"]
            if groups and n not in groups:
                continue
            accepted = []
            for v, change in enumerate(CHANGES):
                out = work / f"S{n:02}" / f"R{v:02}"
                if not (out / "record.json").exists():
                    fixed = group.get("episodes")
                    for attempt in range(1 if fixed or (v == 0 and "route" in group) else 60):
                        seed = cfg["seed"] + n * 10000 + v * 100 + attempt
                        if fixed:
                            env.row, seed = fixed[v]["layout"], fixed[v]["seed"]
                        else:
                            env.row = propose(
                                group,
                                v,
                                np.random.default_rng(seed),
                                accepted[0] if v else None,
                                accepted[1:],
                            )
                        print(
                            "TRY",
                            n,
                            change,
                            attempt,
                            np.round(env.row["poses"][0], 3),
                            np.round(env.row["bin_xy"], 3),
                            flush=True,
                        )
                        reason = record(env, out, seed)
                        if reason is None:
                            break
                        print("REJECT", seed, reason, flush=True)
                    else:
                        raise RuntimeError(f"No successful sample for {n} {change}")
                accepted.append(json.loads((out / "record.json").read_text())["layout"])
    finally:
        env.close()
