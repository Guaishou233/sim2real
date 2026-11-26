"""Paired scheduling and acceptance without booting Isaac Sim."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from simulation_rl_infra.tasks.pick_place.pairs import (
    PAIR_FIELDS, STEPS, _mode_settings, _publish_index, _validate_pilot_binding, audit_pilot, pair_runs, run_pairs,
    validate_run, write_checksums,
)


def scene(index=0):
    return {"scene_id": f"scene_{index:03d}", "scene_seed": index, "off_l_mm": index - 2.,
            "s": 1 if index % 2 == 0 else -1, "scene_sha256": "scene", "robot_usd_sha256": "robot"}


def recording(command, *, media=False):
    pair = dict.fromkeys(PAIR_FIELDS, 0.)
    pair.update(command)
    pair.update(m_meas=command["m_cmd"], grasp_succeeded=command["m_cmd"] >= 0,
                first_contact_tick=None, first_contact_finger=None, first_contact_face=None, in_hand_rot=None)
    initial = {"object_pose_xyzw": [0., 0., .2, 0., 0., 0., 1.], "tick": 0}
    data = {"task_name": "pick_place", "pair": pair, "initial_state": initial,
            "metadata": {"scene_sha256": "scene", "robot_usd_sha256": "robot",
                         "object_variant": {"size_local_xyz_m": [.093, .176, .045]}},
            "metrics": {"completed": True, "success": pair["grasp_succeeded"], "reason": "success"},
            "steps": [{"observation": {**initial, "tick": tick}, "action": [command["m_cmd"]] * 7,
                       "info": {"phase": "approach" if tick <= 99 else "settle"}}
                      for tick in range(1, STEPS + 1)]}
    if media:
        data["vision"] = {"stride": 3, "ticks": list(range(0, STEPS + 1, 3)), "calibration": {"focal": 1.}}
    return data


def save(path, data, *, media=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    if media:
        for camera in ("wrist_rgb", "overview_rgb"):
            path.with_suffix(f".{camera}.mp4").write_bytes(b"test video")
        with ZipFile(path.with_suffix(".rgbd.zip"), "w") as archive:
            archive.writestr("index.json", json.dumps(data["vision"]))
            for camera in ("wrist_rgb", "overview_rgb"):
                for tick in data["vision"]["ticks"]:
                    for stream, ext in (("rgb", "jpg"), ("depth", "png"), ("instances", "png"), ("object_mask", "png")):
                        archive.writestr(f"{camera}/{tick:06d}.{stream}.{ext}", b"image")
    return path


def test_schedule_counts_naming_and_physics_stream():
    pilot = [run for i in range(5) for run in pair_runs(scene(i))]
    assert len(pilot) == 165
    assert sum(run["group"] == "A" for run in pilot) == 75
    assert sum(run["group"] == "B" for run in pilot) == 90
    assert len({(r["scene_id"], r["run_id"]) for r in pilot}) == 165
    assert pilot[0]["run_id"] == "A_m-06_r0"
    assert any(run["run_id"] == "A_m+00_r0" for run in pilot)
    assert all(run["repeat_idx"] > 0 for run in pilot if run["group"] == "B")
    assert len([r for i in range(40) for r in pair_runs(scene(i), ("A",))]) == 600
    rotation = [r for i in range(10) for r in pair_runs(scene(i), ("C",))]
    assert len(rotation) == 90 and rotation[-1]["run_id"] == "C_l+65_r0"
    assert all(r["m_cmd"] == 10 for r in rotation)
    jitter = list(pair_runs(scene(), physics_jitter=True))
    assert jitter == list(pair_runs(scene(), physics_jitter=True))
    assert all(.9 <= r["mass_scale"] <= 1.1 and .9 <= r["friction_scale"] <= 1.1 for r in jitter)
    assert all(r["mass_scale"] == r["friction_scale"] == r["physics_seed"] == 1 for r in jitter if r["group"] == "B")
    for expected, perturbed in zip(pair_runs(scene()), jitter, strict=True):
        assert expected["m_cmd"] == perturbed["m_cmd"] and expected["off_l"] == perturbed["off_l"]


@pytest.mark.parametrize("center", [-5, 3, 5])
def test_scan_center_moves_dense_A_and_B_but_not_controls_or_C(center):
    description = {**scene(), "margin_center_mm": center}
    dense = list(pair_runs(description, ("A",)))
    assert [run["m_cmd"] for run in dense] == [*range(center - 6, center + 7), -15, 12]
    assert len({run["run_id"] for run in dense}) == 15
    repeats = list(pair_runs(description, ("B",)))
    assert sorted({run["m_cmd"] for run in repeats}) == list(range(center - 3, center + 3))
    assert {r["m_cmd"] for r in repeats} <= {r["m_cmd"] for r in dense}
    assert list(pair_runs(description, ("C",))) == list(pair_runs(scene(), ("C",)))


@pytest.mark.parametrize("center", [-6, 6, 1.5, True])
def test_invalid_scan_centers_are_rejected(center):
    with pytest.raises(ValueError, match="integer from -5 through"):
        list(pair_runs({**scene(), "margin_center_mm": center}))


def test_resume_refuses_partial_different_commands_and_missing_images(tmp_path):
    command = next(pair_runs(scene()))
    data = recording(command, media=True)
    path = save(tmp_path / "run.json", data, media=True)
    validate_run(path, command, scene=scene())
    with pytest.raises(ValueError, match="different pair commands"):
        validate_run(path, {**command, "m_cmd": 7}, scene=scene())
    with pytest.raises(ValueError, match="different scene_sha256"):
        validate_run(path, command, scene={**scene(), "scene_sha256": "changed"})
    path.with_suffix(".overview_rgb.mp4").unlink()
    with pytest.raises(ValueError, match="Missing paired run media"):
        validate_run(path, command)
    data["steps"].pop()
    save(path, data)
    with pytest.raises(ValueError, match="complete 519-step"):
        validate_run(path, require_media=False)


@pytest.mark.parametrize("center", [0, 3])
def test_pilot_reports_actual_boundary_accuracy_pose_and_repeats(tmp_path, center):
    for index in range(5):
        description = {**scene(index), "margin_center_mm": center}
        directory = tmp_path / description["scene_id"]
        save(directory / "scene.json", description)
        for command in pair_runs(description):
            save(directory / f"{command['run_id']}.json", recording(command))
    report = audit_pilot(tmp_path, require_media=False)
    assert report["passed"] and report["observed_runs"] == 165
    assert report["margin_center_mm"] == center
    assert report["scenes"][0]["scan_margins_mm"] == list(range(center - 6, center + 7))
    assert report["deterministic"] and report["physics_jitter_required_for_production"]
    path = tmp_path / "scene_000/A_m+00_r0.json"
    data = json.loads(path.read_text())
    data["pair"]["m_meas"] += .5
    # A 0.11 mm pre-descent movement must fail the 0.1 mm criterion.
    data["steps"][20]["observation"]["object_pose_xyzw"][0] += .00011
    save(path, data)
    changed = audit_pilot(tmp_path, require_media=False)
    assert not changed["passed"]
    assert not changed["checks"]["margin_error_below_0_5_mm"]
    assert not changed["checks"]["pre_descent_pose_delta_below_0_1_mm"]
    assert changed["deterministic"]  # B's three actual trajectories still agree.
    assert not changed["all_repeats_identical_to_A"]
    assert changed["scenes"][0]["max_pre_descent_box_corner_delta_mm"] == pytest.approx(.11)


def test_partial_pilot_never_passes_and_production_requires_acceptance(tmp_path):
    report = audit_pilot(tmp_path, require_media=False)
    assert not report["passed"] and report["observed_runs"] == 0
    with pytest.raises(ValueError, match="require --pair-report"):
        _mode_settings("production", None, None, False, None)
    report_path = save(tmp_path / "report.json", report)
    with pytest.raises(ValueError, match="has not passed"):
        _mode_settings("rotation", None, None, False, report_path)
    report.update(passed=True, observed_runs=165, physics_jitter_required_for_production=True)
    save(report_path, report)
    assert _mode_settings("production", None, None, False, report_path) == (5, 35, True)
    assert _mode_settings("rotation", None, None, False, report_path) == (0, 10, False)
    with pytest.raises(ValueError, match="unperturbed pilot"):
        _mode_settings("pilot", None, None, True, None)
    with pytest.raises(ValueError, match="scenes 5 through 39"):
        _mode_settings("production", 0, 5, False, report_path)
    with pytest.raises(ValueError, match="scenes 0 through 9"):
        _mode_settings("rotation", 9, 2, False, report_path)


def test_index_resume_is_unique_and_checksums_cover_artifacts(tmp_path):
    row = {"pair": {"scene_id": "scene_000", "run_id": "A_m+00_r0"}, "metrics": {"success": False}}
    _publish_index(tmp_path, [row])
    _publish_index(tmp_path, [row])
    assert len((tmp_path / "index.jsonl").read_text().splitlines()) == 1
    with pytest.raises(ValueError, match="replace different"):
        _publish_index(tmp_path, [{**row, "metrics": {"success": True}}])
    save(tmp_path / "scene_000/scene.json", scene())
    (tmp_path / "unfinished.tmp").write_text("in progress")
    (tmp_path / "running.log").write_text("currently changing")
    destination = write_checksums(tmp_path)
    lines = destination.read_text().splitlines()
    assert len(lines) == 2
    for line in lines:
        digest, name = line.split("  ")
        assert digest == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    assert "SHA256SUMS" not in destination.read_text()


def test_acceptance_is_bound_to_pilot_seed_assets_and_unchanged_files(tmp_path):
    source = save(tmp_path / "scene_000/scene.json", scene())
    fingerprints = {"scene_sha256": "s", "scene_layers_sha256": "l", "robot_usd_sha256": "r", "config_sha256": "c"}
    report = {"seed": 17, "fingerprints": fingerprints, "checks": {"valid": True},
              "media_validated": True, "dataset_root": str(tmp_path),
              "dataset_files_sha256": {str(source.relative_to(tmp_path)): hashlib.sha256(source.read_bytes()).hexdigest()}}
    report_path = save(tmp_path / "pilot_report.json", report)
    assert _validate_pilot_binding(report_path, seed=17, fingerprints=fingerprints) == report
    with pytest.raises(ValueError, match="seed or scene/robot/config"):
        _validate_pilot_binding(report_path, seed=0, fingerprints=fingerprints)
    with pytest.raises(ValueError, match="seed or scene/robot/config"):
        _validate_pilot_binding(report_path, seed=17, fingerprints={**fingerprints, "robot_usd_sha256": "new"})
    with pytest.raises(ValueError, match="margin scan center"):
        _validate_pilot_binding(report_path, seed=17, fingerprints=fingerprints, margin_center_mm=2)
    source.write_text("changed scene")
    with pytest.raises(ValueError, match="data changed or are missing"):
        _validate_pilot_binding(report_path, seed=17, fingerprints=fingerprints)


def test_runner_keeps_failed_episode_to_519_and_resumes_without_duplicates(tmp_path):
    class FakeEnv:
        def __init__(self):
            self.tick = self.resets = 0

        def prepare_pair_scene(self, path, index, seed, *, margin_center_mm=0):
            description = {**scene(index), "margin_center_mm": margin_center_mm}
            save(Path(path), description)
            return description

        def reset(self, *, seed, options):
            self.resets += 1
            self.tick = 0
            self.actions = np.zeros((STEPS, 7))
            data = recording(options["pair_run"], media=True)
            self.record = SimpleNamespace(write=lambda root, *, completed, path: save(path, data, media=True))
            assert options["rgbd"] and options["camera_stride"] == 3

        def step(self, action):
            self.tick += 1
            return None, 0., True, False, {"success": False}

    env = FakeEnv()
    app = SimpleNamespace(is_running=lambda: True)
    assert run_pairs(env, app, root=tmp_path, mode="pilot", max_runs=1) == 0
    assert env.tick == STEPS and env.resets == 1
    assert not json.loads((tmp_path / "pilot_report.json").read_text())["passed"]
    assert len((tmp_path / "index.jsonl").read_text().splitlines()) == 1
    assert run_pairs(env, app, root=tmp_path, mode="pilot", max_runs=1) == 0
    assert env.resets == 2  # The first run was resumed; one new complete run was added.
    assert len((tmp_path / "index.jsonl").read_text().splitlines()) == 2


def test_runner_repeats_the_recorded_A_actions_in_B(tmp_path, monkeypatch):
    import simulation_rl_infra.tasks.pick_place.pairs as pairs_module

    original_schedule = pair_runs
    monkeypatch.setattr(pairs_module, "pair_runs", lambda scene, groups=("A", "B"), **kwargs:
                        (run for run in original_schedule(scene, groups, **kwargs) if run["m_cmd"] == -3))
    seen = []

    class FakeEnv:
        def prepare_pair_scene(self, path, index, seed, *, margin_center_mm=0):
            description = {**scene(index), "margin_center_mm": margin_center_mm}
            save(path, description)
            return description

        def reset(self, *, seed, options):
            command = options["pair_run"]
            data = recording(command, media=True)
            if command["group"] == "B":
                reference = options["pair_reference"]
                assert reference["pair"]["run_id"] == "A_m-03_r0"
                assert len(reference["steps"]) == STEPS
                seen.append(command["repeat_idx"])
            else:
                assert "pair_reference" not in options
            self.actions = np.zeros((STEPS, 7))
            self.record = SimpleNamespace(write=lambda root, *, completed, path: save(path, data, media=True))

        def step(self, action):
            pass

    run_pairs(FakeEnv(), SimpleNamespace(is_running=lambda: True), root=tmp_path,
              mode="pilot", scene_count=1)
    assert seen == [1, 2, 3]
