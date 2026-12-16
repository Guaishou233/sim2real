"""Write synchronized ATOM medicine episodes with the reference RGB/target-mask layout."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from simulation_rl_infra.data.atom_cameras import VIEWS as CAMERAS
from simulation_rl_infra.data.video import write_timestamped_mp4
from simulation_rl_infra.robots.atom import ARM_AXES
from simulation_rl_infra.sim_tensors import as_torch


MASK_KINDS = ("visible", "amodal")
SIDES = ("left", "right")
HAND_AXES = ("thumb_cmc_pitch", "thumb_cmc_yaw", "index_mcp_pitch", "middle_mcp_pitch",
             "ring_mcp_pitch", "pinky_mcp_pitch")
JOINT26 = tuple(name for side, prefix in zip(SIDES, ("lh", "rh"), strict=True)
                for name in ([f"{side}_{axis}_joint" for axis in ARM_AXES]
                             + [f"{prefix}_{axis}" for axis in HAND_AXES]))
REFERENCE = "plevis_pitch_link"
TIPS = tuple(f"{side}_wirst_yaw_link" for side in SIDES)
# Motor-radian scales in the reference dataset's six-channel hand encoding.
HAND_SCALE = np.array([[.58, 1.30, 1.6, 1.6, 1.6, 1.6], [.58, 1.36, 1.6, 1.6, 1.6, 1.6]])


def _plain(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _json(value):
    return json.dumps(value, default=_plain, ensure_ascii=False, allow_nan=False)


def _eef(poses, measured26):
    """Build the two reference EEF encodings from measured XYZW link poses and hand angles."""
    world = np.tile(np.eye(4), (3, 1, 1))
    world[:, :3, 3] = poses[:, :3]
    world[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    relative = np.linalg.inv(world[0]) @ world[1:]
    rotation6d = relative[:, :3, :2].transpose(0, 2, 1).reshape(2, 6)
    pose9 = np.column_stack((relative[:, :3, 3], rotation6d))
    hands = measured26.reshape(2, 13)[:, 7:] / HAND_SCALE
    opening = 1 - hands[:, [0, 2, 3]].mean(axis=1)
    return world, np.column_stack((pose9, hands)).ravel(), np.column_stack((pose9, opening)).ravel()


def _binary_mask(mask, shape):
    mask = np.asarray(mask)
    if mask.shape != shape or (mask.dtype != np.bool_ and not np.isin(mask, (0, 1, 255)).all()):
        raise ValueError(f"Expected a binary target mask matching the {shape} RGB image, got {mask.shape}")
    return mask if mask.dtype == np.bool_ else mask != 0


def _write_goal(directory, rgb, visible, metadata):
    shutil.copyfile(directory / "masks/visible/top/000000.png", directory / "target_mask.png")
    overlay = rgb.copy()
    overlay[visible] = np.rint(rgb[visible] * .65 + np.array([0, 255, 0]) * .35).astype(np.uint8)
    Image.fromarray(overlay).save(directory / "first_frame_mask.jpg", quality=92)
    # Always pick a pixel inside the visible silhouette, including partially occluded targets.
    point = None
    if visible.any():
        iy, ix = np.unravel_index(np.argmax(distance_transform_edt(np.pad(visible, 1))[1:-1, 1:-1]), visible.shape)
        point = [int(ix), int(iy)]
    target = {
        **metadata, "mask_file": "target_mask.png", "mask_frame_index": 0, "mask_camera": "top",
        "mask_point_xy": point, "visible_pixels": int(visible.sum()), "simulation_step": 0,
        "mask_source": "same-render-product RTX instance IDs; occluded pixels excluded",
        "mask_encoding": "lossless binary uint8 0/255 PNG",
    }
    (directory / "target.json").write_text(_json(target), encoding="utf-8")


def _video_images(directory, count, cameras):
    for index in range(count):
        image = Image.new("RGB", (640 * len(cameras), 480))
        for col, camera in enumerate(cameras):
            path = directory / "images" / camera / f"{index:06d}.jpg"
            with Image.open(path) as view:
                if view.size != (640, 480):
                    raise ValueError(f"Expected a 640x480 camera image at {path}, got {view.size}")
                image.paste(view, (col * 640, 0))
        yield image


def write_atom_video(directory, ticks, dt, *, camera=None):
    """Encode the saved JPEGs using their original simulation timestamps."""
    cameras = CAMERAS if camera is None else (camera,)
    path = directory / "episode.mp4" if camera is None else directory / "videos" / f"{camera}.mp4"
    path.parent.mkdir(exist_ok=True)
    stride = max(1, round(1 / (30 * dt)))
    with NamedTemporaryFile(dir=directory, prefix=".episode.", suffix=".mp4", delete=False) as temp:
        partial = Path(temp.name)
    try:
        images = _video_images(directory, len(ticks), cameras)
        write_timestamped_mp4(partial, images, ticks, dt, stride)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return {"file": path.relative_to(directory).as_posix(), "codec": "h264",
            "layout": "horizontal" if camera is None else "single", "camera_order": cameras,
            "frames": len(ticks), "timestamp_source": "frames.npz:sim_time_s"}


class AtomEpisodeWriter:
    """Stream RGB and joint JSONL to a staging directory, publishing only complete episodes."""

    def __init__(self, output_root, episode_id, seed, env):
        self.episode_id = int(episode_id)
        self.dt = float(env.dt)
        self.path = Path(output_root) / f"episode_{self.episode_id:06d}"
        if self.path.exists():
            raise FileExistsError(self.path)
        if env.target is None or env.place_pose is None:
            raise ValueError("Recording requires a selected target and placement pose")
        paths = [env.runtime.scene_root + suffix for suffix in env.object_paths]
        self.side = SIDES[env.side]
        self.scene = {
            "seed": seed, "behavior": "pick_place", "arm": self.side, "grasp_mode": "three_finger",
            "grasp_fingers": ["thumb", "index", "middle"], "fixed_closed_fingers": ["ring", "pinky"],
            "target_id": paths[env.target].rsplit("/", 1)[-1], "target_name": env.names[env.target],
            "target_index": int(env.target), "target_path": paths[env.target],
            "placement_pose_world": np.asarray(env.place_pose).tolist(), "table_count": len(paths),
            "objects": [{"path": path, "name": name, "size_m": np.asarray(size).tolist()}
                        for path, name, size in zip(paths, env.names, env.dimensions, strict=True)],
        }
        # Snapshot planning metadata at reset. Measured transfer events and any
        # replanning outcomes are recorded by the controller on the frames.
        route = getattr(env, "route_metadata", None)
        if route is not None:
            self.scene.update(json.loads(_json(route)))
        robot = env.runtime.robot
        self.camera_parameters = getattr(env.runtime, "atom_calibration", None)
        self.joint_names = tuple(robot.joint_names)
        self.joint26_ids = [self.joint_names.index(name) for name in JOINT26]
        self.body_ids = [robot.body_names.index(name) for name in (REFERENCE, *TIPS)]
        self.layout = env.layout.to_config()
        self.samples = []
        self.terminal = False
        self.success = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._staging = Path(mkdtemp(prefix=f".{self.path.name}.", dir=self.path.parent))
        try:
            for name in CAMERAS:
                (self._staging / "images" / name).mkdir(parents=True)
                for kind in MASK_KINDS:
                    (self._staging / "masks" / kind / name).mkdir(parents=True)
            self._stream = (self._staging / "frames.jsonl").open("w", encoding="utf-8")
        except BaseException:
            shutil.rmtree(self._staging)
            raise

    def capture(self, env, observation, action, images, masks, *, phase, done=False, success=False, info=None):
        frame = len(self.samples)
        tick = int(env.tick)
        if self.terminal or (frame and tick <= self.samples[-1]["simulation_step"]) or (not frame and tick != 0):
            raise ValueError("Episode frames must start at step zero and advance up to one terminal frame")
        if success and not done:
            raise ValueError("Episode success requires a terminal frame")
        time_s = tick * float(env.dt)
        health = {}
        for name in CAMERAS:
            rgb = np.asarray(images[name])
            if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
                raise ValueError(f"Expected 640x480 RGB uint8 from {name}, got {rgb.shape} {rgb.dtype}")
            Image.fromarray(rgb).save(self._staging / "images" / name / f"{frame:06d}.jpg", quality=92)
            health[name] = {"step": tick, "time_s": time_s, "rgb_range": int(rgb.max()) - int(rgb.min())}
            for kind in MASK_KINDS:
                mask = _binary_mask(masks[name][kind], rgb.shape[:2])
                path = self._staging / "masks" / kind / name / f"{frame:06d}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(path, compress_level=1)
                health[name][f"{kind}_pixels"] = int(np.count_nonzero(mask))
                if frame == 0 and name == "top" and kind == "visible":
                    _write_goal(self._staging, rgb, mask, self.scene)

        data = env.runtime.robot.data
        measured = as_torch(data.joint_pos)[0].detach().cpu().numpy()
        command = as_torch(data.joint_pos_target)[0].detach().cpu().numpy()
        poses = as_torch(data.body_link_pose_w)[0, self.body_ids].detach().cpu().numpy()
        measured26 = measured[self.joint26_ids].astype(np.float64)
        world, eef30, eef20 = _eef(poses, measured26)
        applied = as_torch(env.adapter.commanded())[0].detach().cpu().numpy().copy()
        requested = np.asarray(action, dtype=np.float32).reshape(16).copy() if frame else applied.copy()
        row = {
            "frame_index": frame, "simulation_step": tick, "sim_time_s": time_s,
            "metadata": {"controller": {"arm": self.side, **(info or {}), "phase": phase},
                         "action_source": "expert", "action_origin": "preceding_physics_step" if frame else "reset_hold",
                         "camera_health": health,
                         "image_acquisition": "synchronized render at the recorded PhysX state"},
            "all_measured_joints_rad": dict(zip(self.joint_names, measured.tolist(), strict=True)),
            "all_command_joints_rad": dict(zip(self.joint_names, command.tolist(), strict=True)),
        }
        self._stream.write(_json(row) + "\n")
        self.samples.append({
            "sim_time_s": time_s, "simulation_step": tick,
            "measured_joint26_rad": measured26, "command_joint26_rad": command[self.joint26_ids].astype(np.float64),
            "measured_EEF30": eef30, "measured_EEF20_compat": eef20,
            "world_reference_transform": world[0], "world_left_tip_transform": world[1],
            "world_right_tip_transform": world[2], "camera_steps": [tick] * len(CAMERAS),
            "camera_times_s": [time_s] * len(CAMERAS),
            "action": applied, "requested_action": requested,
            "joint_state": np.asarray(observation["joint_state"]).reshape(16).copy(),
            "medicine_poses_world_xyzw": np.asarray(observation[env.observation_key]).copy(), "done": bool(done),
        })
        if self.camera_parameters is not None:
            # Sample the same optical poses used for the target silhouettes.
            sensors = [env.runtime.scene[view].data for view in CAMERAS]
            self.samples[-1]["camera_poses_world_xyzw"] = np.array([
                np.r_[as_torch(cam.pos_w)[0].cpu().numpy(), as_torch(cam.quat_w_ros)[0].cpu().numpy()]
                for cam in sensors
            ])
        if done:
            timing = env.phase_timing()
            if timing["physics_steps"] != tick:
                raise ValueError("Phase timing must cover the terminal physics step")
            (self._staging / "phase_timings.json").write_text(_json(timing), encoding="utf-8")
        self.terminal, self.success = bool(done), bool(success)

    def finish(self, info):
        if not self.terminal:
            raise ValueError("Only a terminal episode can be published")
        self._stream.close()
        count = len(self.samples)
        arrays = {key: np.asarray([sample[key] for sample in self.samples]) for key in self.samples[0]}
        arrays["is_success"] = np.full(count, self.success, dtype=bool)
        arrays["advantage"] = np.zeros(count, dtype=bool)  # Reference reserves this field for annotated frames.
        np.savez_compressed(self._staging / "frames.npz", **arrays)
        outcome = {**info, "success": self.success, "simulation_seconds": self.samples[-1]["sim_time_s"]}
        ticks = arrays["simulation_step"].tolist()
        manifest = {
            "episode_id": self.episode_id, "capture_episode_id": self.episode_id, "complete": True,
            "success": self.success, "frames": count, "outcome": outcome,
            "training_windows_h50": max(0, count - 50),
            "scene": {"raw_episode_id": self.episode_id, "metadata": self.scene},
            "camera_order": CAMERAS, "action_layout": self.layout, "joint26_order": JOINT26,
            "phase_timings_file": "phase_timings.json",
            "video": write_atom_video(self._staging, ticks, self.dt),
            "camera_videos": {camera: write_atom_video(self._staging, ticks, self.dt, camera=camera)
                              for camera in CAMERAS},
            "masks": {"target_path": self.scene["target_path"], "frames": count, "camera_order": CAMERAS,
                      "encoding": "lossless uint8 PNG, 0 background, 255 target",
                      "visible": "masks/visible/{camera}/{frame_index:06d}.png",
                      "amodal": "masks/amodal/{camera}/{frame_index:06d}.png",
                      "timestamp_source": "frames.npz:sim_time_s"},
            "state_layout": {
                "action": "applied joint target after adapter limits, in degrees and gripper opening 0-100, held at the observation timestamp",
                "requested_action": "request entering the physics step ending at this timestamp; at frame zero the reset hold",
                "joint_state": "measured in action adapter units (degrees, gripper opening 0-100)",
                "command_joint26_rad": "applied joint drives after adapter limits, radians",
                "measured_joint26_rad": "measured joint angles, radians",
                "measured_EEF30": "per arm [xyz, first two rotation columns, six hand angles divided by hand_scale_rad]",
                "measured_EEF20_compat": "per arm [xyz, first two rotation columns, 1 - mean(normalized thumb pitch, index, middle)]",
                "hand_scale_rad": HAND_SCALE, "reference_link": REFERENCE, "tip_links": TIPS,
                "medicine_poses_world_xyzw": "per scene.metadata.objects order: world XYZ (m) and XYZW quaternion",
                "advantage": "reserved; no frames annotated",
                "is_success": "episode outcome repeated for all frames",
            },
        }
        if self.camera_parameters is not None:
            manifest["camera_parameters"] = self.camera_parameters
            manifest["robot_camera_clipping_m"] = [.05, 100.]
            manifest["state_layout"]["camera_poses_world_xyzw"] = (
                "camera_order, world XYZ (m) + XYZW quaternion, OpenCV optical axes right/down/forward")
        (self._staging / "episode.json").write_text(_json(manifest), encoding="utf-8")
        if self.path.exists():
            raise FileExistsError(self.path)
        self._staging.rename(self.path)
        return self.path

    def abort(self):
        self._stream.close()
        if self._staging.exists():
            shutil.rmtree(self._staging)
