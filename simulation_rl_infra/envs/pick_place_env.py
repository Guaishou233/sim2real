"""Single-arm scripted pick and place with measured PhysX outcomes."""
from __future__ import annotations

import hashlib
import json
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

    def _pair_fingerprints(self):
        return {
            "scene_sha256": self.scene_digest,
            "scene_layers_sha256": _robot_usd_digest(self.cfg.usd_path),
            "robot_usd_sha256": _robot_usd_digest(self.asset.camera_rig_usd),
            "config_sha256": hashlib.sha256(json.dumps(self.settings, sort_keys=True).encode()).hexdigest(),
        }

    def prepare_pair_scene(self, scene_path, scene_index, seed, *, margin_center_mm=0):
        """Freeze geometry once and measure the open finger links before the scan.

        Calibration executes only the unchanged 99-step approach. Every actual
        sample subsequently rebuilds the same initial USD and runs all 519 steps.
        """
        from simulation_rl_infra.tasks.pick_place.randomization import write_episode_scene
        from simulation_rl_infra.tasks.pick_place.policy import box_grasp_geometry, calibrated_approach_offset

        path = Path(scene_path)
        expected = dict(scene_id=f"scene_{scene_index:03d}", scene_seed=int(seed), pair_scene_version=3,
                        margin_center_mm=int(margin_center_mm),
                        **self._pair_fingerprints())
        if path.exists():
            scene = json.loads(path.read_text(encoding="utf-8"))
            if any(scene.get(key, 0 if key == "margin_center_mm" else None) != value
                   for key, value in expected.items()):
                raise ValueError(f"Pair scene seed/assets/config differ from {path}")
            return scene
        with TemporaryDirectory(prefix="piper-pair-scene-") as tmp:
            geometry = write_episode_scene(self.cfg.usd_path, Path(tmp) / "scene.usda", self.settings, seed=seed)
        rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(2,)))
        scene = dict(expected, object_variant=geometry,
                     off_l_mm=float(rng.uniform(-10., 10.)), s=1 if scene_index % 2 == 0 else -1,
                     camera_stride=3, expected_steps=519, physics_dt_s=1 / 60)
        try:
            probes = []
            for target in ((0., 0.), (.025, 0.), (-.025, 0.), (0., .040), (0., -.040)):
                self.reset(seed=seed, options={"object_variant": geometry, "alignment_radius_m": 0.,
                                              "calibration_offset_cl_m": target, "rgbd": False})
                if not probes:
                    scene["settled_pose_xyzw"] = self.record.initial_state["object_pose_xyzw"]
                for action, phase in zip(self.actions, self.phases):
                    if phase != "approach":
                        break
                    self.step(action)
                state = self.record.episode.steps[-1].observation
                fingers = np.asarray(state["finger_link_poses_xyzw"], dtype=float)[:, :3]
                half_spacing = float(np.linalg.norm(fingers[0] - fingers[1]) / 2)
                grasp = box_grasp_geometry(geometry["size_local_xyz_m"], state["object_pose_xyzw"][3:])
                measured_cl = ((fingers[:, :2].mean(axis=0) - np.asarray(state["object_pose_xyzw"][:2]))
                               @ grasp["horizontal_axes_w"])
                if self.tick != 99 or len(self.actions) != 519 or not np.isclose(self.dt, 1 / 60):
                    raise ValueError("Pair data requires the original 60 Hz / 519-step program")
                if not 0.03 < half_spacing < 0.05:
                    raise ValueError(f"Unexpected measured Piper open finger half-spacing: {half_spacing}")
                probes.append(dict(target_cl_m=list(target), measured_cl_m=measured_cl.tolist(),
                                   G_m=half_spacing, finger_poses_xyzw=state["finger_link_poses_xyzw"],
                                   box_pose_xyzw=state["object_pose_xyzw"]))
            measured = np.asarray([probe["measured_cl_m"] for probe in probes])
            response = np.column_stack(((measured[1] - measured[2]) / .050,
                                        (measured[3] - measured[4]) / .080))
            bias = measured[0]
            centered_correction = calibrated_approach_offset([0., 0.], response_cl=response, bias_cl_m=bias)
            scene.update(gripper_half_spacing_m=probes[0]["G_m"], gripper_calibration_tick=99,
                         gripper_calibration_finger_poses_xyzw=probes[0]["finger_poses_xyzw"],
                         approach_calibration_probes=probes,
                         approach_response_cl=response.tolist(), approach_bias_cl_m=bias.tolist(),
                         approach_compensation_cl_m=centered_correction.tolist(),
                         compensation_definition="Five fixed tick-99 probes measure the affine response "
                                                 "of the finger midpoint to approach targets in box CL axes. "
                                                 "Only the approach waypoint is corrected; descend/lift/place "
                                                 "retain their nominal box-frame targets.")
        finally:
            self.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Refuse to replace an existing scene; all runs must read this same record.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(scene, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        return json.loads(path.read_text(encoding="utf-8"))

    def _open_episode(self, seed, options, source):
        """A fresh PhysX scene cooks the sampled dimensions before creating rigid-body views."""
        from simulation_rl_infra.tasks.pick_place.randomization import read_nominal_geometry, write_episode_scene

        self.close()
        self.episode_dir = TemporaryDirectory(prefix="piper-pick-place-")
        metadata = source["metadata"] if source else {}
        pair_scene = options.get("pair_scene")
        pair_run = options.get("pair_run") or {}
        recorded = (metadata["object_variant"] if source else
                    pair_scene["object_variant"] if pair_scene else options.get("object_variant"))
        if pair_scene and any(pair_scene.get(k) != v for k, v in self._pair_fingerprints().items()):
            raise ValueError("Pair scene assets/config differ from the frozen scene.json")
        randomized = metadata.get("box_randomized", False) if source else not options.get("fixed_box", False)
        path = self.cfg.usd_path
        if randomized:
            path = Path(self.episode_dir.name) / "episode.usda"
            geometry = write_episode_scene(self.cfg.usd_path, path, self.settings, seed=seed,
                                           recorded=recorded,
                                           friction_scale=None if source else pair_run.get("friction_scale", 1.),
                                           mass_scale=None if source else pair_run.get("mass_scale", 1.))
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
        source = options.get("replay") or options.get("pair_reference")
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
        pair = None
        if source is None:
            radius = options.get("alignment_radius_m", 0.06)
            extra = {}
            if options.get("calibration_offset_cl_m") is not None:
                extra.update(alignment_offset_cl_m=options["calibration_offset_cl_m"],
                             align_place_box_center=True)
            if options.get("pair_scene") is not None:
                from simulation_rl_infra.tasks.pick_place.policy import box_grasp_geometry, calibrated_approach_offset

                scene, request = options["pair_scene"], dict(options["pair_run"])
                if seed != scene["scene_seed"] or request["scene_id"] != scene["scene_id"]:
                    raise ValueError("Pair run must use its frozen scene seed and ID")
                geometry = box_grasp_geometry(metadata["object_variant"]["size_local_xyz_m"],
                                              state["object_pose_xyzw"][3:])
                g = float(scene["gripper_half_spacing_m"]) * 1000
                width = geometry["width_m"] * 1000
                magnitude = g - width / 2 - float(request["m_cmd"])
                if magnitude < 0:
                    raise ValueError("Requested m exceeds the centered grasp margin")
                off_c = int(request["s"]) * magnitude
                pair = dict(request, off_c=off_c, G=g, box_w=width,
                            box_l=geometry["length_m"] * 1000, box_h=geometry["height_m"] * 1000)
                offset = (off_c / 1000, request["off_l"] / 1000)
                correction = calibrated_approach_offset(offset, response_cl=scene["approach_response_cl"],
                                                        bias_cl_m=scene["approach_bias_cl_m"])
                extra = dict(alignment_offset_cl_m=offset, approach_offset_cl_m=correction,
                             align_place_box_center=True)
                pair["approach_compensation_cl_mm"] = (correction * 1000).tolist()
                radius = 0.
                metadata["pair_scene"] = scene
                metadata["config_sha256"] = scene["config_sha256"]
                metadata["scene_layers_sha256"] = scene["scene_layers_sha256"]
                metadata["alignment_frame"] = "settled box horizontal closure/long axes"
                metadata["align_place_box_center"] = True
            plan = plan_pick_place(
                initial_action=state["joint_state"], object_position_w=state["object_pose_xyzw"][:3],
                object_quat_xyzw=state["object_pose_xyzw"][3:], object_size_xyz_m=metadata["object_variant"]["size_local_xyz_m"],
                goal_position_w=goal, base_position_w=base[:3], base_quat_xyzw=base[3:],
                dt=self.dt, seed=seed, alignment_radius_m=radius, **extra,
            )
            self.actions, self.phases = plan.actions, plan.phases
            self.tcp_positions, self.tcp_rotations = plan.tcp_targets_w, plan.tcp_target_quats_xyzw
            self.phase_progress = plan.phase_progress
            metadata.update(alignment_radius_m=radius, alignment_point_w=plan.alignment_point_w.tolist(),
                            offset_xy_m=plan.offset_xy_m.tolist())
            if pair is not None and (len(self.actions) != 519 or not math.isclose(self.dt, 1 / 60)):
                raise ValueError("Pair data requires the original 60 Hz / 519-step program")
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
            if source.get("pair") is not None:
                pair = dict(source["pair"])
                if options.get("pair_reference") is not None:
                    request = options["pair_run"]
                    if (request["group"] != "B" or pair["group"] != "A"
                            or request["scene_id"] != pair["scene_id"]
                            or request["m_cmd"] != pair["m_cmd"]):
                        raise ValueError("B repeats require the matching scene/margin A action stream")
                    pair.update(request)
                    metadata["pair_reference_run_id"] = source["pair"]["run_id"]
                for key in ("pair_scene", "alignment_frame", "align_place_box_center",
                            "config_sha256", "scene_layers_sha256"):
                    if key in source["metadata"]:
                        metadata[key] = source["metadata"][key]
        self.record = PickPlaceReplay(seed=seed, initial_state=state, goal_xyz=goal, action_config=config,
                                     control_dt=self.dt, metadata=metadata, instruction=self.cfg.default_instruction,
                                     env_id="pick_place", robot_asset_id=self.cfg.robot_asset_id, vision=self.vision, pair=pair)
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
