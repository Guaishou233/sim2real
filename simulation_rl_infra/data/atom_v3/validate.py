"""Validate group edits, reference arrays, measured motion, timeline, videos and masks."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .export import MEDIA, load
from .layout import BIN_SIZES, CHANGES, digest, dump
from .replay import CAMERAS, TARGET


def require(value, message):
    if not value:
        raise ValueError(message)


def check_edits(rows):
    require(len(rows) == 5, "A family requires a mother and four variants")
    first = rows[0]
    changes = [
        (False, False, False, False),
        (True, False, False, False),
        (False, True, False, False),
        (True, False, True, False),
        (False, True, False, True),
    ]
    distances = []
    for row, flags in zip(rows, changes, strict=True):
        require(
            row["ids"][1:] == first["ids"][1:] and row["poses"][1:] == first["poses"][1:],
            "Background changed",
        )
        require(row["poses"][0][2] == first["poses"][0][2], "Target yaw changed")
        require(len(set(row["ids"])) == len(row["ids"]) == 3, "Duplicate or missing carton")
        pick = float(np.linalg.norm(np.subtract(first["poses"][0][:2], row["poses"][0][:2])))
        dest = float(np.linalg.norm(np.subtract(first["bin_xy"], row["bin_xy"])))
        for delta, changed in zip((pick, dest), flags[:2], strict=True):
            require(delta >= 0.05 if changed else delta == 0.0, "Wrong change of position")
        require((row["ids"][0] != first["ids"][0]) == flags[2], "Wrong target change")
        require((row["bin"] != first["bin"]) == flags[3], "Wrong bin change")
        distances.append([pick, dest])
    return distances


def check_arrays(dest, ref, row):
    n, steps = row["frames"], row["steps"]
    for name in (
        "dataset/control_commands_120hz.npz",
        "dataset/physics_rollout.npz",
        "recovery/trajectory.npz",
    ):
        with np.load(ref / name) as sample, np.load(dest / name) as actual:
            require(set(sample.files) == set(actual.files), f"Unexpected keys in {name}")
            for key, x in actual.items():
                y = sample[key]
                require(
                    x.ndim == y.ndim and x.shape[1:] == y.shape[1:] and x.dtype.kind == y.dtype.kind,
                    f"Reference shape/type mismatch in {name} {key}",
                )
                if x.dtype.kind not in "US":
                    require(np.isfinite(x).all() and x.dtype == y.dtype, f"Invalid numeric array {key}")
                if key in ("joint_names", "active_joint_names", "contact_filter_paths", "physics_hz"):
                    np.testing.assert_array_equal(x, y)
                elif name.startswith("dataset/"):
                    require(len(x) == (steps if "120hz" in name else n), f"Length mismatch {key}")
    with (
        np.load(dest / "dataset/control_commands_120hz.npz") as ctrl,
        np.load(dest / "dataset/physics_rollout.npz") as state,
    ):
        require(n == steps // 4, "Wrong timebase")
        np.testing.assert_array_equal(ctrl["command_time_s"], np.arange(steps) / 120)
        np.testing.assert_array_equal(ctrl["state_time_s"], (np.arange(steps) + 1) / 120)
        np.testing.assert_array_equal(state["time_s"], ctrl["state_time_s"][3::4])
        np.testing.assert_array_equal(ctrl["joint_names"], state["joint_names"])
        np.testing.assert_allclose(np.linalg.norm(state["box_quaternion_wxyz"], axis=1), 1.0, atol=1.0e-5)
        require(np.ptp(state["box_position_m"][:, 2]) >= 0.06, "Lift missing")
        require(
            np.linalg.norm(state["contact_forces_N"], axis=2).max() > 0.005, "No measured finger contacts"
        )
        require(state["phase"][-1] == "verify_place", "Verification phase missing")
    with np.load(dest / "recovery/trajectory.npz") as trajectory:
        for prefix in ("A_B", "B_C"):
            times = trajectory[prefix + "_time_s"]
            require(
                len(times) == len(trajectory[prefix + "_joints_rad"]) and np.all(np.diff(times) > 0), prefix
            )


def check_usd(dest, row, config):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(dest / "recovery/replay_with_cameras.usda"))
    require(stage and not stage.GetCompositionErrors() and stage.GetFramesPerSecond() == 30, "Invalid USD")
    n = row["frames"]
    require(stage.GetStartTimeCode() == 1 and stage.GetEndTimeCode() == n, "Time range")
    cams = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)}
    cal = load(dest / "dataset/camera_calibration.json")["cameras"]
    for name in CAMERAS:
        p = cams[name + "_camera"]
        ext = cal[name]["optical_extrinsic"]
        require(p.GetParent().GetName() == ext["parent_link"], "Camera mount")
        np.testing.assert_allclose(
            np.asarray(UsdGeom.Xformable(p).GetLocalTransformation()).T,
            np.asarray(ext["T_parent_cv"]) @ np.diag([1, -1, -1, 1]),
            atol=1.0e-7,
        )
        for k, value in cal[name]["intrinsics"].items():
            np.testing.assert_allclose(
                p.GetAttribute("omni:lensdistortion:opencvPinhole:" + k).Get(), value, rtol=1.0e-6
            )
    for a in (a for p in stage.Traverse() for a in p.GetAttributes() if str(a.GetTypeName()) == "asset"):
        value = a.Get()
        if value and value.path and not value.path.endswith(".mdl"):
            require(
                value.resolvedPath and Path(value.resolvedPath).is_relative_to(dest),
                "External asset " + value.path,
            )
    prim = stage.GetPrimAtPath(TARGET)
    positions = np.array(prim.GetAttribute("xformOp:transform:measured").GetTimeSamples())
    np.testing.assert_array_equal(positions, np.arange(1, n + 1))
    with np.load(dest / "dataset/physics_rollout.npz") as state:
        mats = np.array([np.array(UsdGeom.Xformable(prim).GetLocalTransformation(t)).T for t in positions])
        np.testing.assert_allclose(mats[:, :3, 3], state["box_position_m"], atol=1.0e-7)
        q = state["box_quaternion_wxyz"]
        np.testing.assert_allclose(
            mats[:, :3, :3], Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix(), atol=1.0e-6
        )
        end = mats[-1]
    b = config["bin"]
    xform = UsdGeom.XformCache(Usd.TimeCode(1))
    bin_prim = stage.GetPrimAtPath("/World/" + b["model_id"])
    center = np.array(xform.GetLocalToWorldTransform(bin_prim).ExtractTranslation())
    np.testing.assert_allclose(center, b["center_bottom_m"])
    extent = np.abs(end[:2, :3]) @ np.array(config["box"]["size_m"]) / 2
    require(
        (np.abs(end[:2, 3] - center[:2]) + extent <= np.array(BIN_SIZES[b["model_id"]]) / 2 - 0.006).all(),
        "Target footprint outside bin",
    )
    for k, box in zip(("M", "D1", "D2"), [config["box"], *config["other_boxes"]], strict=True):
        carton = stage.GetPrimAtPath("/World/MedicineBoxes/" + k)
        pos = np.array(xform.GetLocalToWorldTransform(carton).ExtractTranslation())
        np.testing.assert_allclose(pos, box["center_m"], atol=1.0e-6)
        for path in box["faces"].values():
            require(digest(dest / "recovery" / path) == Path(path).stem, "V3 hash changed")
    shader = stage.GetPrimAtPath("/World/TableV1/Task/Looks/PhotoTabletop/Shader")
    require(
        digest(shader.GetAttribute("inputs:diffuse_texture").Get().resolvedPath)
        == config["table_spec"]["appearance"]["texture_sha256"]["albedo.png"],
        "Wrong table texture",
    )


def check_media(dest, n):
    import av
    from med_box_sdg.dataset.head_visibility import MIN_VISIBLE_PIXELS
    from med_box_sdg.dataset.mask_archive import Reader, validate

    data = dest / "dataset"
    meta = load(data / "commands_metadata.json")
    require(set(meta["media_sha256"]) == set(MEDIA), "Incomplete media metadata")
    for name, sha in meta["media_sha256"].items():
        require(digest(data / name) == sha, f"Changed media {name}")
    for name in CAMERAS:
        with av.open(str(data / "videos" / (name + ".mp4"))) as video:
            stream = video.streams.video[0]
            require((stream.width, stream.height, stream.average_rate) == (640, 480, 30), name + " geometry")
            count = 0
            for i, frame in enumerate(video.decode(stream)):
                require(abs(float(frame.time) - i / 30) < 1.0e-5, name + " timestamp")
                if i in (0, n // 2, n - 1):
                    require(np.ptp(frame.to_ndarray(format="gray")) > 10, name + " blank")
                count += 1
            require(count == n, name + " frame count")
    result = validate(data / "frame_masks", n, times=np.arange(1, n + 1) / 30, steps=np.arange(1, n + 1) * 4)
    reader = Reader(data / "frame_masks")
    try:
        require(
            reader.metadata["target_prim"] == TARGET and reader.metadata["schema"] == "frame_masks_v1",
            "Wrong target or mask format",
        )
        endpoints = [int(reader.mask(i, "head", "visible").sum()) for i in (0, -1)]
        require(min(endpoints) >= MIN_VISIBLE_PIXELS, "Insufficient target area at head endpoint")
        result["visible_head_endpoints_px"] = endpoints
    finally:
        reader.close()
    return result


def check_families(root, ref):
    index = load(root / "index.json")
    require(
        (index["subsets"], index["episodes"], index["samples_per_subset"], index["table_positions"])
        == (8, 40, 5, 1),
        "Expected one table, eight families and forty trials",
    )
    report = []
    textures = set()
    table = None
    max_drift = 0.0
    for group in range(1, index["subsets"] + 1):
        folder = root / "T01" / f"S{group:02}"
        rows = load(folder / "subset.json")["samples"]
        require(rows == index["samples"][5 * (group - 1) : 5 * group], "Inconsistent family index")
        configs = []
        for i, row in enumerate(rows):
            dest = root / row["path"]
            require(dest == folder / f"R{i:02}" and row["change"] == CHANGES[i], "Wrong episode role")
            scene = load(dest / "recovery/scene_metadata.json")
            cfg = load(dest / "recovery/input_config.json")
            configs.append(cfg)
            layout = cfg["sampled_layout"]
            boxes = [cfg["box"], *cfg["other_boxes"]]
            require(
                [b["model_id"] for b in boxes] == layout["ids"] and layout["bin"] == cfg["bin"]["model_id"],
                "Model mismatch",
            )
            require(
                row["target_id"] == layout["ids"][0]
                and row["bin"] == layout["bin"]
                and row["pick_xy_m"] == layout["poses"][0][:2]
                and row["bin_xy_m"] == layout["bin_xy"]
                and row["mother"] == rows[0]["path"]
                and row["success"],
                "Index mismatch",
            )
            for box, pose in zip(boxes, layout["poses"], strict=True):
                np.testing.assert_allclose(box["center_m"][:2], pose[:2], atol=1.0e-5)
            np.testing.assert_allclose(cfg["bin"]["center_bottom_m"][:2], layout["bin_xy"])
            require(
                digest(dest / "recovery/assets/motion.usdc") == scene["source_replay_sha256"],
                "Motion file changed",
            )
            for name in ("physical_usd", "scene_template", "replay_usd"):
                require((dest / "recovery" / cfg[name]).is_file(), "Missing " + name)
            cert = scene["certificate"]
            outcome = cert["outcome"]
            max_drift = max(max_drift, cert["max_distractor_drift_m"])
            require(
                row["error_m"] == outcome["place_error_m"] and row["rise_m"] == outcome["rise_m"],
                "Outcome mismatch",
            )
            require(
                cert["passed"]
                and not scene["physical_validation_reused"]
                and outcome["grasped"]
                and outcome["carried_to_goal"]
                and outcome["inside_bin"]
                and outcome["bin_floor_N"] > 0
                and outcome["placement_verified_s"] >= 0.25
                and max(outcome["hand_forces_N"].values()) < 0.005
                and cert["max_distractor_drift_m"] <= 0.001,
                "Physical validation",
            )
            require(
                row["background_sha256"] == rows[0]["background_sha256"]
                and cfg["table_spec"] == configs[0]["table_spec"],
                "Family background changed",
            )
            if table is None:
                table = cfg["table_spec"]["center_m"]
            require(cfg["table_spec"]["center_m"] == table, "Unexpected table translation")
            for j, box in enumerate(cfg["other_boxes"]):
                base = configs[0]["other_boxes"][j]
                require(base["model_id"] == box["model_id"], "Distractor identity")
                for name in ("center_m", "quaternion_wxyz"):
                    np.testing.assert_allclose(box[name], base[name], atol=1.0e-5)
            if i in (2, 4):
                for name in ("center_m", "quaternion_wxyz"):
                    np.testing.assert_allclose(cfg["box"][name], configs[0]["box"][name], atol=1.0e-5)
            if i in (1, 3):
                require(cfg["bin"] == configs[0]["bin"], "Bin moved")
            require(
                digest(dest / "dataset/camera_calibration.json")
                == digest(ref / "dataset/camera_calibration.json"),
                "Calibration mismatch",
            )
            meta = load(dest / "dataset/commands_metadata.json")
            require(
                meta["joint_names"] == load(ref / "dataset/commands_metadata.json")["joint_names"],
                "Joint order",
            )
            for key in ("control", "rollout", "urdf"):
                expected = meta["urdf_sha256" if key == "urdf" else f"source_{key}_sha256"]
                require(digest(dest / "dataset" / meta["sources"][key]) == expected, f"{key} integrity")
            check_arrays(dest, ref, row)
            check_usd(dest, row, cfg)
        offsets = check_edits([c["sampled_layout"] for c in configs])
        textures.add(configs[0]["table_spec"]["appearance"]["texture_sha256"]["albedo.png"])
        report.append(
            {"group": folder.name, "delta_pick_bin_m": offsets, "material": rows[0]["table_material"]}
        )
    require(len(textures) == index["subsets"], "Repeated tabletop texture")
    require(len(index["samples"]) == 5 * len(report), "Incomplete batch")
    return {
        "table_center_m": table,
        "table_textures": len(textures),
        "subsets": report,
        "max_distractor_drift_m": max_drift,
    }


def validate_batch(root, ref):
    report = check_families(root, ref)
    media = {}
    rows = load(root / "index.json")["samples"]
    for row in rows:
        dest = root / row["path"]
        media[row["path"]] = check_media(dest, row["frames"])
        print("Validated", row["path"], flush=True)
    report.update(
        passed=True,
        reference=ref.name,
        episodes=len(rows),
        videos=3 * len(rows),
        total_steps=sum(r["steps"] for r in rows),
        frames_per_camera=sum(r["frames"] for r in rows),
        logical_masks=sum(x["logical_masks"] for x in media.values()),
        media=media,
        max_placement_error_m=max(r["error_m"] for r in rows),
        min_lift_m=min(r["rise_m"] for r in rows),
        min_head_endpoint_px=min(min(x["visible_head_endpoints_px"]) for x in media.values()),
        unique_targets=len({r["target_id"] for r in rows}),
    )
    dump(root / "validation.json", report)
