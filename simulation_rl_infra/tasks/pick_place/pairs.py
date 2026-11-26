"""Scene-preserving paired sweeps, resumable publication, and pilot acceptance.

This module does not import Isaac. The runner receives an already-created
PickPlaceEnv; schedule and acceptance checks can also be used offline.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


STEPS = 519
A_MARGINS_MM = (*range(-6, 7), -15, 12)
B_MARGINS_MM = tuple(range(-3, 3))
C_LONG_OFFSETS_MM = (0, 20, 30, 40, 45, 50, 55, 60, 65)
PAIR_FIELDS = frozenset((
    "scene_id", "run_id", "group", "repeat_idx", "m_cmd", "m_meas", "off_c", "off_l", "s",
    "G", "box_w", "box_l", "box_h", "first_contact_tick", "first_contact_finger", "first_contact_face",
    "box_tilt_at_close", "box_tilt_max", "grasp_succeeded", "peak_lift", "in_hand_rot",
    "place_err_box", "place_err_tcp", "friction_scale", "mass_scale", "physics_seed",
))
NULLABLE_FIELDS = frozenset(("first_contact_tick", "first_contact_finger", "first_contact_face", "in_hand_rot"))
MEDIA_SUFFIXES = (".rgbd.zip", ".wrist_rgb.mp4", ".overview_rgb.mp4")
FINGERPRINT_KEYS = ("scene_sha256", "scene_layers_sha256", "robot_usd_sha256", "config_sha256")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _margin_center(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not -5 <= value <= 5:
        raise ValueError("Margin scan center must be an integer from -5 through +5 mm")
    return int(value)


def pair_runs(scene, groups=("A", "B"), *, physics_jitter=False):
    """Yield deterministic commands in millimeters; B always repeats unperturbed A."""
    if not set(groups) <= {"A", "B", "C"}:
        raise ValueError("Pair groups must be A, B, or C")
    center = _margin_center(scene.get("margin_center_mm", 0))
    for group in groups:
        values = (C_LONG_OFFSETS_MM if group == "C" else
                  (*[m + center for m in A_MARGINS_MM[:13]], *A_MARGINS_MM[13:]) if group == "A" else
                  tuple(m + center for m in B_MARGINS_MM))
        repeats = (1, 2, 3) if group == "B" else (0,)
        for value in values:
            for repeat in repeats:
                axis = "l" if group == "C" else "m"
                run_id = f"{group}_{axis}{value:+03d}_r{repeat}"
                run = dict(scene_id=scene["scene_id"], run_id=run_id, group=group, repeat_idx=repeat,
                           m_cmd=10 if group == "C" else value,
                           off_l=value if group == "C" else scene["off_l_mm"], s=scene["s"],
                           friction_scale=1.0, mass_scale=1.0, physics_seed=1)
                if physics_jitter and group == "A":
                    physics_seed = int(np.random.SeedSequence(
                        [int(scene["scene_seed"]), 0x50414952, value + 100]).generate_state(1)[0])
                    rng = np.random.default_rng(physics_seed)
                    run.update(physics_seed=physics_seed, friction_scale=float(rng.uniform(.9, 1.1)),
                               mass_scale=float(rng.uniform(.9, 1.1)))
                yield run


def _valid_pair_fields(pair):
    if not PAIR_FIELDS <= pair.keys():
        return False
    if any(pair[key] is None for key in PAIR_FIELDS - NULLABLE_FIELDS):
        return False
    numeric = PAIR_FIELDS - NULLABLE_FIELDS - {"scene_id", "run_id", "group", "grasp_succeeded"}
    try:
        return all(np.isfinite(pair[key]) for key in numeric)
    except (TypeError, ValueError):
        return False


def validate_run(path, command=None, *, scene=None, require_media=True):
    """Refuse to silently resume a partial, incompatible, or media-incomplete run."""
    path = Path(path)
    data = _read_json(path)
    pair = data.get("pair", {})
    if not _valid_pair_fields(pair):
        raise ValueError(f"Missing or invalid pair measurements: {path}")
    if (data.get("task_name") != "pick_place" or not data.get("metrics", {}).get("completed")
            or len(data.get("steps", ())) != STEPS
            or data["steps"][-1].get("info", {}).get("phase") != "settle"):
        raise ValueError(f"Expected a complete {STEPS}-step pick_place run: {path}")
    if command is not None and any(pair.get(key) != value for key, value in command.items()):
        raise ValueError(f"Existing run has different pair commands: {path}")
    if scene is not None:
        metadata = data.get("metadata", {})
        fingerprint_keys = ["scene_sha256", "robot_usd_sha256"]
        fingerprint_keys.extend(key for key in ("scene_layers_sha256", "config_sha256") if key in scene)
        for key in fingerprint_keys:
            if not scene.get(key) or metadata.get(key) != scene[key]:
                raise ValueError(f"Existing run has a different {key}: {path}")
    if require_media:
        vision = data.get("vision", {})
        if vision.get("stride") != 3 or vision.get("ticks") != list(range(0, STEPS + 1, 3)):
            raise ValueError(f"Expected original stride-3 camera recording: {path}")
        for suffix in MEDIA_SUFFIXES:
            media = path.with_suffix(suffix)
            if not media.is_file() or not media.stat().st_size:
                raise ValueError(f"Missing paired run media: {media}")
        try:
            with ZipFile(path.with_suffix(".rgbd.zip")) as archive:
                index = json.loads(archive.read("index.json"))
                if index.get("ticks") != vision["ticks"] or index.get("calibration") != vision.get("calibration"):
                    raise ValueError(f"RGB-D archive does not match recording: {path}")
                expected = {f"{camera}/{tick:06d}.{stream}.{extension}" for camera in ("wrist_rgb", "overview_rgb")
                            for tick in vision["ticks"] for stream, extension in (
                                ("rgb", "jpg"), ("depth", "png"), ("instances", "png"), ("object_mask", "png"))}
                if not expected <= set(archive.namelist()):
                    raise ValueError(f"RGB-D archive has missing frames or modalities: {path}")
        except (BadZipFile, KeyError) as exc:
            raise ValueError(f"Invalid RGB-D archive: {path}") from exc
    return data


def _index_item(root, path, data):
    return {"pair": data["pair"], "metrics": data["metrics"], "file": str(path.relative_to(root)),
            "rgbd_archive": str(path.with_suffix(".rgbd.zip").relative_to(root)),
            "videos": {name: str(path.with_suffix(f".{name}.mp4").relative_to(root))
                       for name in ("wrist_rgb", "overview_rgb")}}


def _publish_index(root, additions):
    """Atomic scene-level append with stable ordering and no duplicate run IDs."""
    path = Path(root) / "index.jsonl"
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["pair"]["scene_id"], row["pair"]["run_id"]
            if key in rows and rows[key] != row:
                raise ValueError(f"Conflicting duplicate index entry: {key}")
            rows[key] = row
    for row in additions:
        key = row["pair"]["scene_id"], row["pair"]["run_id"]
        if key in rows and rows[key] != row:
            raise ValueError(f"Refusing to replace different index entry: {key}")
        rows[key] = row
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                 for row in rows.values()), encoding="utf-8")
    temporary.replace(path)


def write_checksums(root):
    """Hash all dataset artifacts with portable paths (excluding this manifest)."""
    root = Path(root)
    destination = root / "SHA256SUMS"
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != destination and not path.name.endswith((".tmp", ".log")):
            digest = _file_digest(path)
            lines.append(f"{digest}  {path.relative_to(root).as_posix()}\n")
    temporary = root / "SHA256SUMS.tmp"
    temporary.write_text("".join(lines), encoding="utf-8")
    temporary.replace(destination)
    return destination


def _trajectory_digest(data):
    # Exclude labels, filenames, pair IDs and metadata. Compare every recorded
    # numeric observation and commanded action, including the settled initial state.
    states = [data["initial_state"], *[step["observation"] for step in data["steps"]]]
    actions = [step["action"] for step in data["steps"]]
    return hashlib.sha256(json.dumps([states, actions], sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _box_corners_before_descent(data):
    states = [data["initial_state"], *[step["observation"] for step in data["steps"][:98]]]
    pose = np.asarray([state["object_pose_xyzw"] for state in states], dtype=float)
    size = np.asarray(data["metadata"]["object_variant"]["size_local_xyz_m"], dtype=float)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size / 2
    return np.einsum("tij,kj->tki", Rotation.from_quat(pose[:, 3:]).as_matrix(), corners) + pose[:, None, :3]


def audit_pilot(root, *, require_media=True):
    """Check the full five-scene/165-run pilot, reporting failures without relabeling data."""
    root = Path(root).resolve()
    report = {"schema_version": 1, "expected_runs": 165, "observed_runs": 0,
              "passed": False, "checks": {}, "scenes": [], "repeatability": [], "errors": [],
              "dataset_root": str(root), "dataset_files_sha256": {}, "seed": None, "fingerprints": {},
              "media_validated": bool(require_media), "margin_center_mm": None}
    margin_errors, fixed_assets, complete = [], True, True
    for scene_index in range(5):
        scene_id = f"scene_{scene_index:03d}"
        scene_path = root / scene_id / "scene.json"
        if not scene_path.exists():
            report["errors"].append(f"Missing {scene_id}/scene.json")
            complete = False
            continue
        scene = _read_json(scene_path)
        report["dataset_files_sha256"][str(scene_path.relative_to(root))] = _file_digest(scene_path)
        fingerprints = {key: scene.get(key) for key in FINGERPRINT_KEYS}
        center = _margin_center(scene.get("margin_center_mm", 0))
        if report["seed"] is None:
            report["seed"] = scene["scene_seed"] - scene_index
            report["fingerprints"] = fingerprints
            report["margin_center_mm"] = center
        elif (fingerprints != report["fingerprints"] or scene["scene_seed"] - scene_index != report["seed"]
              or center != report["margin_center_mm"]):
            report["errors"].append(f"{scene_id} uses different assets/config, seed sequence, or margin scan center")
            fixed_assets = False
        runs, before = {}, []
        calibration = geometry = None
        for command in pair_runs(scene):
            path = root / scene_id / f"{command['run_id']}.json"
            if not path.exists():
                report["errors"].append(f"Missing {path.relative_to(root)}")
                complete = False
                continue
            try:
                data = validate_run(path, command, scene=scene, require_media=require_media)
                pair = data["pair"]
                margin_errors.append(abs(float(pair["m_meas"]) - pair["m_cmd"]))
                before.append(_box_corners_before_descent(data))
                current_calibration = data.get("vision", {}).get("calibration")
                current_geometry = data["metadata"]["object_variant"]
                if not runs:
                    calibration, geometry = current_calibration, current_geometry
                fixed_assets &= current_calibration == calibration and current_geometry == geometry
                runs[command["run_id"]] = {"pair": pair, "trajectory_sha256": _trajectory_digest(data),
                                            "commands_sha256": hashlib.sha256(json.dumps(
                                                [step["action"] for step in data["steps"]],
                                                separators=(",", ":")).encode()).hexdigest(),
                                            "success": data["metrics"]["success"]}
                artifact_paths = [path, *[path.with_suffix(suffix) for suffix in MEDIA_SUFFIXES]] if require_media else [path]
                for artifact in artifact_paths:
                    report["dataset_files_sha256"][str(artifact.relative_to(root))] = _file_digest(artifact)
                report["observed_runs"] += 1
            except (KeyError, TypeError, ValueError) as exc:
                report["errors"].append(f"{path.relative_to(root)}: {exc}")
                complete = False
        scan_margins = list(range(center - 6, center + 7))
        labels = [runs.get(f"A_m{m:+03d}_r0", {}).get("pair", {}).get("grasp_succeeded") for m in scan_margins]
        boundary = None not in labels and any(labels) and not all(labels)
        flips = sum(a != b for a, b in zip(labels, labels[1:])) if None not in labels else None
        # Permit at most one small local reversal while requiring the expected
        # failure-to-success direction over the sweep.
        monotonic = bool(boundary and not labels[0] and labels[-1] and flips <= 3)
        displacement = max((float(np.linalg.norm(a - b, axis=-1).max()) * 1000
                            for i, a in enumerate(before) for b in before[i + 1:]), default=0.)
        report["scenes"].append({"scene_id": scene_id, "scan_margins_mm": scan_margins, "grasp_labels_scan": labels,
                                 "margin_center_mm": center,
                                 **({"grasp_labels_m_minus6_to_plus6": labels} if center == 0 else {}),
                                 "boundary_in_range": bool(boundary), "label_transitions": flips,
                                 "approximately_monotone": monotonic,
                                 "max_pre_descent_box_corner_delta_mm": displacement})
        for m in (m + center for m in B_MARGINS_MM):
            ids = [f"B_m{m:+03d}_r{repeat}" for repeat in (1, 2, 3)]
            repeats = [runs[name] for name in ids if name in runs]
            baseline = runs.get(f"A_m{m:+03d}_r0")
            available = len(repeats) == 3 and baseline is not None
            report["repeatability"].append({
                "scene_id": scene_id, "m_cmd": m, "complete": available,
                "commands_identical": available and all(r["commands_sha256"] == baseline["commands_sha256"] for r in repeats),
                "trajectory_identical": available and len({r["trajectory_sha256"] for r in repeats}) == 1,
                "outcome_identical": available and len({r["pair"]["grasp_succeeded"] for r in repeats}) == 1
                    and len({r["success"] for r in repeats}) == 1,
                "identical_to_A": available and all(r["trajectory_sha256"] == baseline["trajectory_sha256"] for r in repeats),
            })
    scenes, repeats = report["scenes"], report["repeatability"]
    report["checks"] = {
        "all_165_complete_with_required_fields_and_media": complete and report["observed_runs"] == 165,
        "boundary_in_every_scene": len(scenes) == 5 and all(s["boundary_in_range"] for s in scenes),
        "approximately_monotone": len(scenes) == 5 and all(s["approximately_monotone"] for s in scenes),
        "margin_error_below_0_5_mm": len(margin_errors) == 165 and max(margin_errors) < .5,
        "pre_descent_pose_delta_below_0_1_mm": len(scenes) == 5 and all(
            s["max_pre_descent_box_corner_delta_mm"] < .1 for s in scenes),
        "scene_assets_and_camera_calibration_fixed": complete and fixed_assets,
        "repeatability_measured": len(repeats) == 30 and all(r["complete"] for r in repeats),
        "repeat_commands_identical_to_A": len(repeats) == 30 and all(r["commands_identical"] for r in repeats),
    }
    report["max_margin_error_mm"] = max(margin_errors) if margin_errors else None
    report["deterministic"] = bool(report["checks"]["repeatability_measured"] and all(
        r["commands_identical"] and r["trajectory_identical"] and r["outcome_identical"] for r in repeats))
    report["all_repeats_identical_to_A"] = bool(report["checks"]["repeatability_measured"] and all(
        r["identical_to_A"] for r in repeats))
    report["physics_jitter_required_for_production"] = report["deterministic"]
    report["passed"] = all(report["checks"].values())
    report["definitions"] = {
        "monotonicity": "Failure at center-6, success at center+6 mm; at most 3 label transitions (one local reversal).",
        "pose_delta": "Maximum pairwise displacement of corresponding box corners at ticks 0 through 98; includes rotation.",
        "determinism": "Identical commands to A, and exact recorded numeric initial state/observations across the three B repeats; A trajectory agreement is reported separately; video encoding excluded.",
        "fixed_appearance": "Identical scene/robot source hashes, object geometry and camera calibration; no image similarity threshold.",
    }
    return report


def _mode_settings(mode, scene_start, scene_count, physics_jitter, pilot_report):
    defaults = {"pilot": (0, 5), "production": (5, 35), "rotation": (0, 10)}
    if mode not in defaults:
        raise ValueError(f"Unknown pair mode: {mode}")
    start, count = defaults[mode]
    start = start if scene_start is None else int(scene_start)
    count = count if scene_count is None else int(scene_count)
    if start < 0 or count < 1:
        raise ValueError("Pair scene start must be nonnegative and count positive")
    if mode == "pilot" and (start + count > 5 or physics_jitter):
        raise ValueError("The unperturbed pilot uses only scenes 0 through 4")
    if mode == "production" and (start < 5 or start + count > 40):
        raise ValueError("Production uses a subset of scenes 5 through 39; pilot scenes remain unperturbed")
    if mode == "rotation" and start + count > 10:
        raise ValueError("Optional rotation uses a subset of scenes 0 through 9")
    if mode in ("production", "rotation"):
        if pilot_report is None:
            raise ValueError("Production and optional rotation require --pair-report from an accepted pilot")
        report = _read_json(pilot_report)
        if report.get("schema_version") != 1 or not report.get("passed") or report.get("observed_runs") != 165:
            raise ValueError("Pilot acceptance has not passed; inspect the report before generating more scenes")
        if mode == "production":
            physics_jitter |= bool(report.get("physics_jitter_required_for_production"))
        elif physics_jitter:
            raise ValueError("The documented physical perturbations apply to group A only")
    return start, count, bool(physics_jitter)


def _validate_pilot_binding(report_path, *, seed, fingerprints, margin_center_mm=0):
    """An acceptance report applies only to its unchanged pilot and current assets."""
    report = _read_json(report_path)
    if report.get("seed") != seed or report.get("fingerprints") != fingerprints:
        raise ValueError("Pilot report seed or scene/robot/config fingerprints differ from this generation")
    if report.get("margin_center_mm", 0) != _margin_center(margin_center_mm):
        raise ValueError("Pilot report margin scan center differs from this generation")
    if not report.get("checks") or not all(report["checks"].values()):
        raise ValueError("Pilot report contains failed or missing acceptance checks")
    if not report.get("media_validated"):
        raise ValueError("Production requires pilot acceptance with RGB-D and both videos validated")
    if not report.get("dataset_root") or not report.get("dataset_files_sha256"):
        raise ValueError("Pilot report is not bound to its dataset files; regenerate the report")
    pilot_root = Path(report["dataset_root"]).resolve()
    for relative, expected in report["dataset_files_sha256"].items():
        artifact = (pilot_root / relative).resolve()
        if not artifact.is_relative_to(pilot_root) or not artifact.is_file() or _file_digest(artifact) != expected:
            raise ValueError(f"Pilot data changed or are missing since acceptance: {relative}")
    return report


def run_pairs(env, kit_app, *, root, mode, scene_start=None, scene_count=None, seed=0,
              physics_jitter=False, max_runs=None, pilot_report=None, margin_center_mm=0):
    """Run whole episodes only. A small max_runs is an explicit engineering check."""
    start, count, physics_jitter = _mode_settings(mode, scene_start, scene_count, physics_jitter, pilot_report)
    margin_center_mm = _margin_center(margin_center_mm)
    accepted = None
    if mode != "pilot":
        accepted = _validate_pilot_binding(pilot_report, seed=seed, fingerprints=env._pair_fingerprints(),
                                           margin_center_mm=margin_center_mm)
    if max_runs is not None and max_runs < 1:
        raise ValueError("pair-max-runs must be positive")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    generated = resumed = 0
    interrupted = False
    for scene_index in range(start, start + count):
        if max_runs is not None and generated >= max_runs:
            break
        scene_dir = root / f"scene_{scene_index:03d}"
        scene = env.prepare_pair_scene(scene_dir / "scene.json", scene_index, seed + scene_index,
                                       margin_center_mm=margin_center_mm)
        if scene["scene_id"] != scene_dir.name or scene["scene_seed"] != seed + scene_index:
            raise ValueError(f"Saved scene does not match the requested index or seed: {scene_dir}")
        if scene.get("margin_center_mm", 0) != margin_center_mm:
            raise ValueError(f"Saved scene uses a different margin scan center: {scene_dir}")
        groups = ("C",) if mode == "rotation" else ("A", "B") if mode == "pilot" else ("A",)
        additions = []
        for command in pair_runs(scene, groups, physics_jitter=physics_jitter):
            path = scene_dir / f"{command['run_id']}.json"
            if path.exists():
                data = validate_run(path, command, scene=scene)
                additions.append(_index_item(root, path, data))
                resumed += 1
                continue
            if max_runs is not None and generated >= max_runs:
                break
            if any(path.with_suffix(suffix).exists() for suffix in MEDIA_SUFFIXES):
                raise ValueError(f"Orphaned media need inspection before resuming: {path}")
            options = {"pair_scene": scene, "pair_run": command, "rgbd": True, "camera_stride": 3}
            if command["group"] == "B":
                baseline = scene_dir / f"A_m{command['m_cmd']:+03d}_r0.json"
                reference_command = next(r for r in pair_runs(scene, ("A",)) if r["m_cmd"] == command["m_cmd"])
                options["pair_reference"] = validate_run(baseline, reference_command, scene=scene)
            env.reset(seed=scene["scene_seed"], options=options)
            if len(env.actions) != STEPS:
                raise ValueError(f"Paired data must retain the original {STEPS} physics steps")
            for action in env.actions:
                if not kit_app.is_running():
                    interrupted = True
                    break
                env.step(action)
            if interrupted:
                # Preserve the interrupted episode outside the canonical run IDs;
                # it cannot masquerade as a complete paired sample.
                env.record.write(root, completed=False)
                break
            env.record.write(root, completed=True, path=path)
            data = validate_run(path, command, scene=scene)
            additions.append(_index_item(root, path, data))
            generated += 1
            print(f"[pairs] {scene['scene_id']}/{command['run_id']} "
                  f"grasp={data['pair']['grasp_succeeded']} m={data['pair']['m_meas']:.3f} mm "
                  f"result={data['metrics']['reason']}", flush=True)
        _publish_index(root, additions)
        if interrupted:
            break
    if mode == "pilot":
        report = audit_pilot(root)
        _write_json(root / "pilot_report.json", report)
        print(f"[pairs] pilot acceptance passed={report['passed']} "
              f"complete={report['observed_runs']}/165 -> {root / 'pilot_report.json'}", flush=True)
    _write_json(root / f"{mode}_generation.json", {"mode": mode, "scene_start": start, "scene_count": count,
                "seed": seed, "physics_jitter": physics_jitter, "generated": generated, "resumed": resumed,
                "margin_center_mm": margin_center_mm,
                "interrupted": interrupted, "max_runs": max_runs, "dataset_root": str(root),
                "fingerprints": {key: scene.get(key) for key in FINGERPRINT_KEYS},
                "pilot_dataset_root": accepted["dataset_root"] if accepted else str(root),
                "pilot_report": str(Path(pilot_report).resolve()) if pilot_report is not None else None})
    write_checksums(root)
    print(f"[pairs] generated={generated} resumed={resumed} -> {root}", flush=True)
    return int(interrupted)
