"""Export P03_R04 numerical channels and portable recovery metadata."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from simulation_rl_infra.paths import assets_dir

from .layout import BIN_SIZES, CHANGES, digest, dump
from .replay import CAMERAS, TARGET

MEDIA = [f"videos/{c}.mp4" for c in CAMERAS] + [
    "frame_masks/index.npz",
    "frame_masks/masks.zip",
    "frame_masks/metadata.json",
    "camera_calibration.json",
]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reference_contract(reference):
    meta = load(reference / "dataset/commands_metadata.json")
    if (meta["schema"], meta["physics_hz"], meta["video_fps"]) != ("medbox_raw_frames_v1", 120, 30):
        raise ValueError("Expected the P03_R04 raw control format")
    if digest(reference / "dataset/camera_calibration.json") != digest(
        assets_dir() / "robots/atom/effective_cameras.json"
    ):
        raise ValueError("Different camera calibration")
    with np.load(reference / "dataset/physics_rollout.npz") as data:
        paths = data["contact_filter_paths"]
    with np.load(reference / "recovery/trajectory.npz") as data:
        arm = data["active_joint_names"]
    return meta, paths, arm


def commands(raw, names):
    ids = [list(raw["joint_names"]).index(k) for k in names]
    signals = raw["controls"][:, :, ids]
    steps = np.arange(len(signals))
    result = {
        "physics_hz": 120,
        "joint_names": names,
        "command_time_s": steps / 120,
        "state_time_s": (steps + 1) / 120,
        "position_targets_rad": signals[:, 0],
        "velocity_targets_rad_s": signals[:, 1],
        "gravity_feedforward_effort_nm": signals[:, 2],
    }
    # The task controls O6 aperture in percent. The six-channel mode3 encoding
    # is a compatibility projection, not a second independent actuator command.
    for side, col, integer in (("left", 7, np.int32), ("right", 15, np.int64)):
        closure = 1 - np.clip(raw["actions"][:, col].astype(np.float32) / 100, 0, 1)
        opened = np.array([178, 60, 220, 210, 0, 0], np.float32)
        closed = np.array([93, 40, 115, 105, 0, 0], np.float32)
        result[side + "_closure_command"] = closure
        result[side + "_raw_command"] = np.floor(opened + closure[:, None] * (closed - opened) + 0.5).astype(
            integer
        )
    return result, ids


def rollout(raw, names, ids, paths):
    filters = [p.rsplit("/", 1)[-1] for p in raw["filters"]]
    indices = [filters.index(p.rsplit("/", 1)[-1]) for p in paths]
    actual_paths = ["/World/Robot/Geometry/" + raw["filters"][i].split("/Geometry/")[1] for i in indices]
    np.testing.assert_array_equal(actual_paths, paths)
    poses = raw["poses"][:, 0]
    return {
        "time_s": np.arange(1, len(poses) + 1) / 30,
        "phase": raw["phases"][3::4],
        "box_position_m": poses[:, :3],
        "box_quaternion_wxyz": poses[:, [6, 3, 4, 5]],
        "joint_positions_rad": raw["joints"][:, ids],
        "joint_names": names,
        "contact_forces_N": raw["forces"][:, indices],
        "contact_filter_paths": paths,
    }


def motion(raw, arm, size):
    ids = [list(raw["joint_names"]).index(k) for k in arm]
    phases = raw["phases"]
    poses = raw["poses"][:, 0]
    start = int(np.flatnonzero(phases == "lift")[0])
    stop = int(np.flatnonzero(phases == "release")[0])
    close = int(np.flatnonzero(phases == "close")[0])
    left = raw["controls"][:, 0, ids].astype(np.float64)
    trajectory = {"active_joint_names": arm}
    for key, a, b in (("A_B", 0, close), ("B_C", start - 1, stop)):
        trajectory[key + "_time_s"] = np.arange(b - a) / 120
        trajectory[key + "_joints_rad"] = left[a:b]
    hand = raw["links"][0, list(raw["link_names"]).index("lh_hand_base_link")]
    initial = poses[0, :3].astype(float)
    place = raw["bin_pose"][:3] + [0, 0, 0.008 + size[2] / 2]
    points = {"A": hand[:3], "B": initial + [0, 0, size[2] / 2], "C": place + [0, 0, size[2] / 2]}
    plan = {
        "route": "batch_direct",
        "approach_segments": ["A_B"],
        "carry_segments": ["B_C"],
        "sequence": ["A_B", "close", "B_C", "open", "retreat", "settle"],
        "points_m": points,
        "point_frame": "simulation world in metres, A = initial left palm origin, B/C = carton top centres",
        "requested_points_m": {k: points[k] for k in ("B", "C")},
        "box_initial_center_m": initial,
        "box_target_center_m": place,
        "placement_target_point_m": place - [0, 0, size[2] / 2],
        "box_final_center_m": poses[-1, :3],
        "orientation_wxyz": poses[0, [6, 3, 4, 5]],
        "box_yaw_rad": Rotation.from_quat(poses[0, 3:]).as_euler("xyz")[2],
        "trajectory_source": "Executed left arm drive targets, sampled at 120 Hz. Phase-local seconds.",
        "phase_start_step": {p: int(np.flatnonzero(phases == p)[0]) + 1 for p in dict.fromkeys(phases)},
        "placement_success": "Measured three-digit grasp, lift, transport, release, bin support and stable placement",
    }
    return trajectory, plan


def instance(model, name, pose, yaw):
    size = model["size_m"]

    def path(f):
        return "assets/" + f["sha256"] + Path(f["path"]).suffix

    return {
        "model_id": model["model_id"],
        "name_zh": model["name_zh"],
        "packaging_size_m": size,
        "size_m": size,
        "packaging_axis_permutation": [0, 1, 2],
        "volume_cm3": np.prod(size) * 1.0e6,
        "placement_mode": "flat",
        "yaw_rad": yaw,
        "mass_kg": 0.025,
        "friction": 0.32,
        "dynamic_friction": 0.22,
        "support": "tabletop_only",
        "texture": path(model["faces"]["front"]),
        "instance_id": name,
        "center_m": pose[:3],
        "quaternion_wxyz": pose[[6, 3, 4, 5]],
        "dimension_template": model["dimension_template"],
        "dimension_name_match": model["matched_name"],
        "faces": {k: path(f) for k, f in model["faces"].items()},
    }


def write_episode(work, dest, cfg, contract, urdf):
    started = monotonic()
    group, rid = dest.parent.name, dest.name
    g, v = int(group[1:]), int(rid[1:])
    src = work / group / rid
    data, rec = dest / "dataset", dest / "recovery"
    data.mkdir(exist_ok=True)
    record = load(src / "record.json")
    if not record["success"]:
        raise ValueError(f"Unsuccessful trial {src}")
    row = record["layout"]
    with np.load(src / "raw.npz") as f:
        raw = dict(f)
    ref, paths, arm = contract
    names = ref["joint_names"]
    ctrl, ids = commands(raw, names)
    state = rollout(raw, names, ids, paths)
    np.savez_compressed(data / "control_commands_120hz.npz", **ctrl)
    np.savez_compressed(data / "physics_rollout.npz", **state)
    shutil.copyfile(assets_dir() / "robots/atom/effective_cameras.json", data / "camera_calibration.json")
    config = load(assets_dir() / "robots/atom/initial_pose.json")
    fixed = {k: config["joints_rad"][k] for k in raw["joint_names"] if k not in names}
    if fixed != ref["fixed_joint_positions_rad"]:
        raise ValueError("P03_R04 fixed posture differs from ATOM")
    sources = {
        "control": "control_commands_120hz.npz",
        "rollout": "physics_rollout.npz",
        "urdf": os.path.relpath(urdf, data),
    }
    meta = {
        "physics_hz": 120,
        "video_fps": 30,
        "frames": len(state["time_s"]),
        "control_steps": len(raw["controls"]),
        "joint_names": names,
        "fixed_joint_positions_rad": fixed,
        "position_coordinate": "Mechanical radians at the PhysX position drives after the ATOM joint adapter",
        "effort_semantics": "Explicit gravity feedforward only. Excludes internal PD drive torque.",
        "timing_semantics": "Frame i is measured after step 4*(i+1). Corresponding command index is 4*i+3.",
        "raw_semantics": "Closure = 1 - commanded aperture / 100. Six raw channels are derived by P03 mode3 interpolation for compatibility. The actual control is position_targets_rad.",
        "source_control_sha256": digest(data / sources["control"]),
        "source_rollout_sha256": digest(data / sources["rollout"]),
        "frame_source": "paired_single_copy_v1",
        "schema": ref["schema"],
        "sources": sources,
        "urdf_sha256": digest(urdf),
        "export_s": monotonic() - started,
        "media_sha256": {},
    }
    layout = cfg["groups"][g - 1]
    material = load(rec / "appearance.json")
    table = {
        "center_m": [*cfg["table_center_xy_m"], float(raw["bin_pose"][2])],
        "size_m": [1.3, 0.4, 0.02],
        "appearance": material,
    }
    bin_info = {
        "model_id": row["bin"],
        "outer_xy_m": BIN_SIZES[row["bin"]],
        "floor_thickness_m": 0.008,
        "rim_z_above_table_m": 0.032,
        "center_bottom_m": raw["bin_pose"][:3],
    }
    boxes = [
        instance(cfg["models"][k], name, raw["poses"][0, i], row["poses"][i][2])
        for i, (name, k) in enumerate(zip(("M", "D1", "D2"), row["ids"], strict=True))
    ]
    target = boxes[0]
    background = {"table": table, "ids": row["ids"][1:], "poses": row["poses"][1:]}
    signature = hashlib.sha256(json.dumps(background, sort_keys=True).encode()).hexdigest()
    variant = {
        "pair_id": v,
        "trajectory": v + 1,
        "paired": v != 0,
        "background_sha256": signature,
        "change": CHANGES[v],
        "subset_id": group,
        "sample_id": rid,
        "mother_id": "R00",
    }
    trajectory, plan = motion(raw, arm, target["size_m"])
    np.savez_compressed(rec / "trajectory.npz", **trajectory)
    dump(rec / "plan.json", plan)
    dump(
        rec / "scene_metadata.json",
        {
            "variant": variant,
            "target_instance_id": "M",
            "core_instances": [target],
            "clutter_instances": boxes[1:],
            "table": table,
            "bin": bin_info,
            "support": "All three cartons settle directly on the tabletop at reset",
            "background_physics": "Dynamic PhysX rigid bodies throughout the episode",
            "physical_validation_reused": False,
            "source_replay_sha256": digest(rec / "assets/motion.usdc"),
            "source_rollout_sha256": meta["source_rollout_sha256"],
            "original_rollout_sha256": meta["source_rollout_sha256"],
            "certificate": {
                "passed": True,
                "all_boxes_tabletop_supported": True,
                "box_footprints_nonoverlapping": True,
                "method": "ATOM reset support and collision checks followed by independent PhysX execution",
                "max_distractor_drift_m": record["background_drift_m"],
                "outcome": record["outcome"],
            },
        },
    )
    dump(
        rec / "input_config.json",
        {
            "seed": record["seed"],
            "batch_mode": True,
            "batch_config": {
                "seed": cfg["seed"],
                "table_positions": 1,
                "initial_scenes_per_table": len(cfg["groups"]),
                "data_per_initial_scene": 5,
                "generation_strategy": "mother_plus_four",
                "appearance_seed": layout["appearance_seed"],
            },
            "initial_joint_overrides_rad": {
                k: config["joints_rad"][k] for k in config["initial_joint_overrides_deg"]
            },
            "initial_pose": {"joints": config["joints_rad"]},
            "box": target,
            "other_boxes": boxes[1:],
            "table_spec": table,
            "table_texture": "assets/albedo.png",
            "bin": bin_info,
            "target_prim_path": TARGET,
            "medicine_root": "/World/MedicineBoxes",
            "model_root": "assets",
            "assets": "assets",
            "storage_layout": "paired_single_copy_v1",
            "source_v3_index_sha256": cfg["v3_index_sha256"],
            "physics": {"hz": 120, "record_hz": 30, "engine": "PhysX", "device": record["physics_device"]},
            "coordinate_frame": "Simulation world, Z up, metres. All quaternion fields are wxyz.",
            "chassis_position_m": raw["links"][0, 0, :3],
            "chassis_quaternion_wxyz": raw["links"][0, 0, [6, 3, 4, 5]],
            "planning": {"robot": "atom_bi", "placement_arm": "left", "route": "direct", "solver": "cuRobo"},
            "sampled_layout": row,
            "replay_usd": "replay_with_cameras.usda",
            "physical_usd": os.path.relpath(urdf.parent / "physical.usdc", rec),
            "scene_template": os.path.relpath(urdf.parent.parent / "physics.usda", rec),
        },
    )
    dump(data / "commands_metadata.json", meta)
    return {
        "subset": group,
        "sample": rid,
        "change": CHANGES[v],
        "path": f"T01/{group}/{rid}",
        "mother": f"T01/{group}/R00",
        "target_id": target["model_id"],
        "name": target["name_zh"],
        "pick_xy_m": row["poses"][0][:2],
        "yaw_rad": row["poses"][0][2],
        "bin": row["bin"],
        "bin_xy_m": row["bin_xy"],
        "background_sha256": signature,
        "table_material": material["subtype"],
        "frames": meta["frames"],
        "steps": meta["control_steps"],
        "success": True,
        "rise_m": record["outcome"]["rise_m"],
        "error_m": record["outcome"]["place_error_m"],
    }


def export_assets(work, root, robot_dir):
    """Keep replay data separate from the physical robot and the unpopulated reset scene."""
    from pxr import Usd

    shared = root / "shared/robot"
    shared.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(robot_dir / "robot.urdf", shared / "robot.urdf")
    shutil.copytree(robot_dir / "meshes", shared / "meshes", dirs_exist_ok=True)
    robot = Usd.Stage.Open(str(assets_dir() / "robots/atom/atom_tabletop.usda"))
    robot.Flatten().Export(str(shared / "physical.usdc"))
    scenes = assets_dir() / "Sences"
    table = scenes / "TableV1.usd"
    shutil.copyfile(table, shared.parent / table.name)
    shutil.copytree(scenes / "materials/table_v1", shared.parent / "materials/table_v1", dirs_exist_ok=True)
    template = (work / "physics.usda").read_text().replace(str(table), "./TableV1.usd")
    (shared.parent / "physics.usda").write_text(template)


def export_batch(work, root, reference, robot_dir):
    contract = reference_contract(reference)
    cfg = load(work / "config.json")
    export_assets(work, root, robot_dir)
    shared = root / "shared/robot"
    samples = []
    for g in cfg["groups"]:
        folder = root / "T01" / f"S{g['group']:02}"
        rows = [
            write_episode(work, folder / f"R{v:02}", cfg, contract, shared / "robot.urdf") for v in range(5)
        ]
        dump(folder / "subset.json", {"mother": "R00", "samples": rows})
        samples.extend(rows)
    dump(
        root / "index.json",
        {
            "table_positions": 1,
            "center_xy_m": cfg["table_center_xy_m"],
            "subsets": len(cfg["groups"]),
            "samples_per_subset": 5,
            "episodes": len(samples),
            "samples": samples,
        },
    )


def finalize_media(dest):
    data = dest / "dataset"
    meta = load(data / "commands_metadata.json")
    if load(data / "render.json")["frames"] != meta["frames"]:
        raise ValueError(f"Frame count mismatch in {data}")
    if not meta["media_sha256"]:
        meta["media_sha256"] = {path: digest(data / path) for path in MEDIA}
        dump(data / "commands_metadata.json", meta)
