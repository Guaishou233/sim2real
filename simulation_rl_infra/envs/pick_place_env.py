"""Single-arm scripted pick and place with measured PhysX outcomes."""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np

from simulation_rl_infra.envs.scene import PhysicsChoice, SceneRuntime, TaskSceneSpec, as_env_ids, load_task_config
from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config
from simulation_rl_infra.sim_tensors import as_torch
from simulation_rl_infra.tasks.pick_place.replay import PickPlaceObserver, PickPlaceReplay


def _robot_usd_digest(usd_path):
    """Articulation geometry and drives can live in layers referenced by the entry USD."""
    from pxr import Usd

    entry = Path(usd_path).resolve()
    stage = Usd.Stage.Open(str(entry))
    digest = hashlib.sha256()
    for path in sorted(Path(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath):
        digest.update(os.path.relpath(path, entry.parent).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class PickPlaceEnv:
    """One fixed program per reset. States collected during execution only affect the label."""

    def __init__(self, cfg):
        if cfg.robot_asset_id != "piper_uni" or cfg.num_envs != 1 or cfg.physics_backend != "physx":
            raise ValueError("pick_place requires one piper_uni and the PhysX contact backend")
        self.cfg = cfg
        self.num_envs = 1
        self.settings = load_task_config(cfg.task_name, cfg.robot)["pick_place"]
        default_spec = JointActionSpec(default_joint_config(cfg.robot_spawns), cfg.robot_spawns)
        self.action_spec = default_spec
        if cfg.action_adapter:
            layout = JointActionSpec(cfg.action_adapter, cfg.robot_spawns)
            if (layout.arms != default_spec.arms or layout.units != default_spec.units
                    or layout.mode != default_spec.mode or layout.gripper_range != default_spec.gripper_range):
                raise ValueError("The Piper script requires the asset's six absolute joint angles in degrees and 0–100 opening")
            self.action_spec = layout
        self.scene_spec = TaskSceneSpec(
            task=cfg.task_name, robot=cfg.robot, usd_path=cfg.usd_path, asset_name=cfg.scene_asset_name,
            physics=PhysicsChoice(cfg.physics_backend, cfg.physics_parser), robot_prim_path=cfg.robot_prim_path,
            robot_spawn=cfg.robot_spawn, robot_spawns=cfg.robot_spawns,
        )
        self.runtime = None
        self.episode_dir = None
        self.vision = None
        self.next_seed = int(cfg.seed or 0)
        self.action_space = gym.spaces.Box(-np.inf, np.inf, shape=(1, 7), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({"policy": gym.spaces.Dict({
            "joint_state": self.action_space,
            "object_pose_xyzw": gym.spaces.Box(-np.inf, np.inf, shape=(1, 7), dtype=np.float32),
        })})
        self.observer = self.action_adapter = self.record = None
        self.scene_digest = hashlib.sha256(Path(cfg.usd_path).read_bytes()).hexdigest()
        self.asset = get_robot_asset(cfg.robot_asset_id)

    def _open_episode(self, seed, options, source):
        """A fresh PhysX scene cooks the sampled dimensions before creating rigid-body views."""
        from simulation_rl_infra.tasks.pick_place.randomization import read_nominal_geometry, write_episode_scene

        self.close()
        self.episode_dir = TemporaryDirectory(prefix="piper-pick-place-")
        metadata = source["metadata"] if source else {}
        randomized = metadata.get("box_randomized", False) if source else not options.get("fixed_box", False)
        path = self.cfg.usd_path
        if randomized:
            path = Path(self.episode_dir.name) / "episode.usda"
            geometry = write_episode_scene(self.cfg.usd_path, path, self.settings, seed=seed,
                                           recorded=metadata["object_variant"] if source else None)
        else:
            geometry = read_nominal_geometry(path, self.settings)
        record_cameras = bool(options.get("rgbd", False))
        mounted = metadata.get("physical_camera_rig", False) if source else True
        physics_asset = self.asset.camera_rig_usd if mounted else self.asset.urdf_or_usd_path
        robot_digest = _robot_usd_digest(physics_asset)
        if source and (metadata["scene_sha256"] != self.scene_digest or metadata["robot_usd_sha256"] != robot_digest):
            raise ValueError("Replay scene or robot physics asset differs from the recording")

        self.runtime = SceneRuntime(replace(self.scene_spec, usd_path=str(path)), device=self.cfg.device)
        robot = getattr(self.runtime.scene_cfg, self.runtime.robot_spawn.name)
        # V1 rollouts used the bare arm. Their optional camera views carry only optics.
        robot.spawn.usd_path = self.asset.camera_optics_usd if record_cameras and not mounted else physics_asset
        self.runtime.scene_cfg.stage.spawn.activate_contact_sensors = True
        if record_cameras:
            from simulation_rl_infra.tasks.pick_place.vision import install_pick_place_camera

            install_pick_place_camera(self.runtime)
        self.runtime.reset()
        self.action_adapter = self.action_spec.bind(self.runtime.robots)
        self.action_adapter.reset()
        self.observer = PickPlaceObserver(self.runtime, self.action_adapter, self.settings["object_path"],
                                         self.settings["finger_body_names"], self.settings["support_paths"],
                                         self.settings["pick_support_paths"])
        self.dt = float(self.runtime.sim.get_physics_dt())
        # Measure the actual settled pose before planning. After this the action sequence is fixed.
        self.runtime.step(max(1, round(0.4 / self.dt)))
        if record_cameras:
            from simulation_rl_infra.tasks.pick_place.vision import PickPlaceVision

            self.vision = PickPlaceVision(self.runtime, stride=options.get("camera_stride", 3),
                                          object_path=self.settings["object_path"])
        return {
            "scene": Path(self.cfg.usd_path).name, "scene_sha256": self.scene_digest, "robot_usd_sha256": robot_digest,
            "physical_camera_rig": mounted, "object_variant": geometry, "box_randomized": randomized,
            "object_path": self.settings["object_path"], "goal_path": self.settings["goal_path"],
            "physics_backend": self.cfg.physics_backend, "physics_dt_s": self.dt, "settling_steps": round(0.4 / self.dt),
            "state_schema": self.observer.schema,
        }

    def reset(self, env_ids=None, *, seed=None, options=None):
        from pxr import Usd, UsdGeom
        from simulation_rl_infra.tasks.pick_place.policy import plan_pick_place, planned_tcp_poses

        selected = as_env_ids(env_ids, self.num_envs)
        if self.record is not None and selected is not None and 0 not in selected:
            steps = self.record.episode.steps
            state = steps[-1].observation if steps else self.record.initial_state
            return self._obs(state), {}
        options = options or {}
        source = options.get("replay")
        seed = int(source["seed"] if source else (self.next_seed if seed is None else seed))
        if source and not source["metrics"]["completed"]:
            raise ValueError("Replay requires a complete recorded episode")
        metadata = self._open_episode(seed, options, source)
        state = self.observer.read()
        marker_path = self.runtime.remap(self.settings["goal_path"])
        marker = self.runtime.sim.stage.GetPrimAtPath(marker_path)
        if not marker or not marker.IsA(UsdGeom.Xformable):
            raise ValueError(f"Missing place target in scene: {marker_path}")
        transform = UsdGeom.Xformable(marker).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        goal = list(transform.ExtractTranslation())
        rotation = transform.RemoveScaleShear().ExtractRotationQuat()
        metadata["goal_pose_xyzw"] = [*goal, *rotation.GetImaginary(), rotation.GetReal()]
        base = as_torch(self.runtime.robot.data.root_link_pose_w)[0].tolist()
        metadata["base_pose_xyzw"] = base
        metadata["gravity_w_m_s2"] = list(self.runtime.sim.cfg.gravity)
        config = self.action_spec.to_config()
        if source is None:
            radius = options.get("alignment_radius_m", 0.06)
            plan = plan_pick_place(
                initial_action=state["joint_state"], object_position_w=state["object_pose_xyzw"][:3],
                object_quat_xyzw=state["object_pose_xyzw"][3:], object_size_xyz_m=metadata["object_variant"]["size_local_xyz_m"],
                goal_position_w=goal, base_position_w=base[:3], base_quat_xyzw=base[3:],
                dt=self.dt, seed=seed, alignment_radius_m=radius,
            )
            self.actions, self.phases = plan.actions, plan.phases
            self.tcp_positions, self.tcp_rotations = plan.tcp_targets_w, plan.tcp_target_quats_xyzw
            self.phase_progress = plan.phase_progress
            metadata.update(alignment_radius_m=radius, alignment_point_w=plan.alignment_point_w.tolist(),
                            offset_xy_m=plan.offset_xy_m.tolist())
        else:
            if (source["action_config"] != config or not math.isclose(self.dt, source["control_dt"])
                    or not np.allclose(goal, source["goal_xyz"])):
                raise ValueError("Replay goal, timestep or action calibration differs from the recording")
            metadata.update({k: source["metadata"][k] for k in ("alignment_radius_m", "alignment_point_w", "offset_xy_m")})
            if "replay_path" in options:
                metadata["replay_of"] = str(options["replay_path"])
            self.actions = [s["action"] for s in source["steps"]]
            self.phases = [s["info"]["phase"] for s in source["steps"]]
            self.phase_progress = []
            for _, group in groupby(self.phases):
                count = sum(1 for _ in group)
                self.phase_progress.extend(i / count for i in range(1, count + 1))
            self.tcp_positions, self.tcp_rotations = planned_tcp_poses(self.actions, base_position_w=base[:3], base_quat_xyzw=base[3:])
        self.record = PickPlaceReplay(seed=seed, initial_state=state, goal_xyz=goal, action_config=config,
                                     control_dt=self.dt, metadata=metadata, instruction=self.cfg.default_instruction,
                                     env_id="pick_place", robot_asset_id=self.cfg.robot_asset_id, vision=self.vision)
        self.tick = 0
        self.next_seed = seed + 1
        return self._obs(state), {"state": state}

    @staticmethod
    def _obs(state):
        return {"policy": {k: np.asarray([state[k]], dtype=np.float32) for k in ("joint_state", "object_pose_xyzw")}}

    def step(self, action):
        if self.record is None or self.tick >= len(self.phases):
            raise RuntimeError("reset before starting the next pick_place episode")
        self.action_adapter.apply(action)
        self.runtime.step()
        state = self.observer.read()
        raw_action = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
        planned = {"tcp_position_w_m": self.tcp_positions[self.tick].tolist(),
                   "tcp_orientation_xyzw": self.tcp_rotations[self.tick].tolist(),
                   "phase_progress": float(self.phase_progress[self.tick])}
        self.record.append(self.phases[self.tick], raw_action.reshape(-1), state, planned=planned)
        self.tick += 1
        done = self.tick == len(self.phases)
        success = done and self.record.result()["success"]
        return self._obs(state), np.array([float(success)]), np.array([done]), np.array([False]), {"success": [success]}

    def close(self):
        if self.vision is not None:
            self.vision.close()
            self.vision = None
        self.observer = self.action_adapter = self.record = None
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        if self.episode_dir is not None:
            self.episode_dir.cleanup()
            self.episode_dir = None
