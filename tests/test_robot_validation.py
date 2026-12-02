"""Protect calibration verdicts and coordinate/time conventions independently of Kit."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simulation_rl_infra.robot_validation.assets import audit, read_urdf, read_usd
from simulation_rl_infra.robot_validation.metrics import (
    fit_delays,
    pose_errors,
    trajectory_metrics,
)
from simulation_rl_infra.robot_validation.pipeline import same_commands
from simulation_rl_infra.robot_validation.report import dynamics, kinematics
from simulation_rl_infra.robot_validation.session import (
    ASSET,
    JOINTS,
    OPENINGS,
    SIDES,
    THRESHOLDS,
    load_session,
    prepare,
    read_csv,
)


def test_lemo_conversion_and_mount_frames():
    mounted = Path(ASSET.urdf_or_usd_path)
    urdf = read_urdf(mounted.parents[1] / "urdf/LEMO.urdf")
    usd = read_usd(mounted)
    assert audit(urdf, usd) == []
    assert len(usd["links"]) == 19
    bad = deepcopy(usd)
    bad["joints"]["R_arm_joint3"]["axis"] = [0, 0, 0]
    del bad["links"]["L_arm_link1"]["mass_kg"]
    assert any("R_arm_joint3.axis" in x for x in audit(urdf, bad))
    assert any("L_arm_link1.mass_kg" in x for x in audit(urdf, bad))


def test_pose_quaternion_sign_and_millimetres():
    q = Rotation.from_euler("z", 10, degrees=True).as_quat()
    assert pose_errors(np.r_[[0, 0, 0], q], np.r_[[0.005, 0, 0], -q]) == pytest.approx((5, 0))
    with pytest.raises(ValueError):
        pose_errors(np.zeros(7), np.zeros(7))


def test_template_is_empty_and_duplicate_poses_or_sdk_do_not_pass(tmp_path):
    cfg = load_session(prepare(tmp_path / "site"))
    assert not cfg["trials"]
    assert read_csv(tmp_path / "site" / "poses.csv", JOINTS).shape == (0, 12)
    assert dynamics([])["status"] == "PENDING"
    row = {
        "encoder_deg": [0] * 6,
        "tcp_mm": 0.0,
        "joint_mapping_deg": 0.0,
        "orientation_deg": 0.0,
        "width_mm": 0.0,
    }
    rows = [dict(row, encoder_deg=[i, 0, 0, 0, 0, 0]) for i in range(20)]
    assert kinematics([row] * 20, "external", THRESHOLDS)["status"] == "PENDING"
    assert kinematics(rows, "sdk_fk", THRESHOLDS)["status"] == "PENDING"
    assert kinematics(rows, "external", THRESHOLDS)["status"] == "PASS"
    rows[-1]["tcp_mm"] = 7
    assert kinematics(rows, "external", THRESHOLDS)["status"] == "FAIL"


def test_step_compares_feedbacks_without_removing_lag():
    t = np.arange(301) * 0.005
    u = np.zeros((len(t), 12))
    u[t >= 0.3, 2] = -4
    cmd = np.column_stack((t, u, np.full((len(t), 2), 70.0)))
    sim = cmd.copy()
    sim[:, -1] = 56.0
    sim[:, 3] = -4 * np.clip((t - 0.32) / 0.2, 0, 1)
    real = sim.copy()
    real[:, 3] = -4 * np.clip((t - 0.36) / 0.2, 0, 1)
    m = trajectory_metrics({"kind": "step"}, cmd, real, sim, THRESHOLDS)
    assert m["status"] == "FAIL"
    assert m["checks"]["delay_ms"]["value"] == pytest.approx(40)
    assert m["per_joint_rmse_deg"]["L_arm_joint3"] > 0
    # The diagnostic fit uses independent observations and leaves the raw error intact.
    held = sim.copy()
    held[:, 3] = np.sin(t * 3)
    delayed = held.copy()
    delayed[:, 3] = np.sin((t - 0.04) * 3)
    fit = fit_delays([(sim, real)], [(held, delayed)])["L_arm_joint3"]
    assert fit["extra_delay_ms"] == pytest.approx(40)
    assert fit["holdout_after_deg"] < fit["holdout_before_deg"]
    assert dynamics([dict(m, id="j3", kind="step", split="calibration")])["status"] == "FAIL"


def test_payload_matching_uses_both_jaw_and_joint_commands():
    a = np.array([[0, 1, 90], [0.2, 1, 90], [0.4, 3, 80], [1, 3, 80]], float)
    b = a[[0, 2, 3]].copy()
    b[1, 0] += 0.003
    assert same_commands(a, b, 1 / 60)
    b[-1, -1] = 90
    assert not same_commands(a, b, 1 / 60)


def test_pct_feedback_compares_both_arms_without_claiming_physical_width():
    t = np.arange(31) / 30
    real = np.zeros((len(t), 15))
    real[:, 0] = t
    real[:, 1], real[:, 9] = t * 10, t * 5
    sim = real.copy()
    sim[:, 9] += 3
    sim[:, -1] += 17
    m = trajectory_metrics({"kind": "multi_joint", "feedback_gripper_unit": "pct"}, real, real, sim, THRESHOLDS)
    assert m["status"] == "FAIL"
    assert m["per_joint_rmse_deg"]["R_arm_joint3"] == 3
    assert m["gripper_max_error"] == {"left": 0, "right": 17}
    assert m["checks"]["width_mm"]["status"] == "PENDING"


def test_archive_maps_commands_and_feedback_independently_and_filters_episode(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from simulation_rl_infra.robot_validation.recording import import_recording
    from simulation_rl_infra.robot_validation.runtime import action_layout

    data, meta, out = [tmp_path / name for name in ("data", "meta", "result")]
    for p in (data, meta, out):
        p.mkdir()
    layout = [f"{s}_joint_{j}.pos" for s in SIDES for j in range(1, 7)] + [f"{s}_gripper.pos" for s in SIDES]
    features = {"action": {"names": layout[::-1]}, "observation.state": {"names": layout}}
    (meta / "info.json").write_text(json.dumps(dict(features=features, fps=30)))
    (tmp_path / "session.json").write_text(
        json.dumps(
            dict(session_id="measured", config_snapshot=dict(robot="LEMO", joints="degrees", gripper="0-100"))
        )
    )
    cmd = list(range(14))
    fb = [v + 1 for v in cmd]
    table = pa.table(
        {
            "timestamp": np.array([0, 0, 1 / 30, 2 / 30, 3 / 30], np.float32),
            "frame_index": [0, 0, 1, 2, 3],
            "episode_index": [0, 1, 1, 1, 1],
            "action": [cmd[::-1]] * 5,
            "observation.state": [fb] * 5,
        }
    )
    pq.write_table(table, data / "robot.parquet")
    session = import_recording(tmp_path, 1, 2 / 30, out)
    assert session["recording"]["frames"] == 3
    assert session["recording"]["available_frames"] == 4
    commands, feedback = [read_csv(out / f, ["t_s", *JOINTS, *OPENINGS]) for f in ("commands.csv", "feedback.csv")]
    assert commands[-1, 0] == 2 / 30
    np.testing.assert_array_equal(commands[1, 1:], cmd)
    np.testing.assert_array_equal(feedback[1, 1:], fb)
    np.testing.assert_array_equal(action_layout(commands[1, 1:]), [*cmd[:6], 12, *cmd[6:12], 13])


def test_static_rows_preserve_unmeasured_tcp_and_require_coverage(tmp_path):
    from simulation_rl_infra.robot_validation.session import KIN, TCP_GROUPS, write_csv

    cols = dict.fromkeys(KIN, 0)
    for group in TCP_GROUPS:
        for k in group:
            cols[k] = ""
    write_csv(tmp_path / "poses.csv", KIN, [cols.values()])
    (row,) = read_csv(tmp_path / "poses.csv", KIN, optional_groups=TCP_GROUPS)
    assert np.isnan(row[-14:]).all() and np.isfinite(row[:-14]).all()

    cols["left_qw"] = 1
    write_csv(tmp_path / "broken.csv", KIN, [cols.values()])
    with pytest.raises(ValueError):
        read_csv(tmp_path / "broken.csv", KIN, optional_groups=TCP_GROUPS)

    observations = [
        dict(
            encoder_deg=[i, 0, 0, 0, 0, 0], joint_mapping_deg=0.05, width_mm=0.1, tcp_mm=None, orientation_deg=None
        )
        for i in range(20)
    ]
    observations[0].update(tcp_mm=1.0, orientation_deg=0.2)
    stats = kinematics(observations, "external", THRESHOLDS)
    assert stats["distinct"] == 20 and stats["tcp_distinct"] == 1
    assert stats["tcp_rmse_mm"] == 1.0
    assert stats["checks"]["tcp_mm"]["status"] == stats["status"] == "PENDING"
    assert stats["checks"]["joint_mapping_deg"]["status"] == "PASS"


def test_gripper_angles_and_optional_static_widths(tmp_path):
    from contextlib import ExitStack
    from scripts.record_lemo_calibration import grip_snapshot, pose_writer
    from simulation_rl_infra.robot_validation.session import GRIP_FIELDS, KIN, WIDTHS, read_static_poses, write_csv

    pct = [25, 75]
    limits = ([2.87, 2.87], [-2.87, -2.87])
    result = grip_snapshot(pct, "pct", limits)
    assert result == pytest.approx([25, 75, 1.435, -1.435, 2.87, 2.87, -2.87, -2.87])
    raw = grip_snapshot([-1.8, 0.7], "rad", None)
    assert raw == [None, None, -1.8, 0.7, None, None, None, None]

    path = tmp_path / "poses.csv"
    old = [0] * len(KIN)
    write_csv(path, KIN, [old])
    assert read_static_poses(path).shape == (1, len(KIN))
    new = old.copy()
    for name in WIDTHS:
        new[KIN.index(name)] = None
    with ExitStack() as stack:
        pose_writer(stack, path)(new + result)
    legacy, current = read_static_poses(path)
    assert np.isnan(legacy[-len(GRIP_FIELDS) :]).all()
    assert legacy[KIN.index(WIDTHS[0])] == 0
    assert all(np.isnan(current[KIN.index(k)]) for k in WIDTHS)
    assert current[-len(result) :].tolist() == pytest.approx(result)
