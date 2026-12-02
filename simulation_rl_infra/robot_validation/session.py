"""Session contract, small reference motions and strict readers for measured data."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.envs.scene.catalog import load_task_config

TASK = "box_flip"
ASSET = get_robot_asset("lemo_bi")
SIDES = ("left", "right")
JOINTS = [j for side in SIDES for j in ASSET.arm_joints(side)]
OPENINGS = [f"{side}_opening_pct" for side in SIDES]
WIDTHS = [f"{side}_width_mm" for side in SIDES]
CMD = ["cmd_" + j for j in JOINTS]
POSE = ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"]
TCP_GROUPS = [[f"{side}_{key}" for key in POSE] for side in SIDES]
KIN = [*CMD, *JOINTS, *OPENINGS, *WIDTHS, *TCP_GROUPS[0], *TCP_GROUPS[1]]
GRIP_FIELDS = [
    f"{side}_{field}" for field in ("feedback_pct", "feedback_rad", "close_ref_rad", "open_rad") for side in SIDES
]
KINDS = ("step", "sine", "constant_speed", "multi_joint", "payload", "grasp")
THRESHOLDS = {
    "joint_mapping_deg": 0.5,
    "tcp_mm": 5.0,
    "orientation_deg": 1.0,
    "width_mm": 1.0,
    "joint_rmse_deg": 1.0,
    "delay_ms": 20.0,
}
DEFAULT = {
    "version": 2,
    "robot": ASSET.robot_asset_id,
    "task": TASK,
    "base_frame": "base_link",
    "tools": {
        side: {"parent": ASSET.ee_body(side), "offset_m": [0, 0, 0], "rotation_xyzw": [0, 0, 0, 1]}
        for side in SIDES
    },
    "pose_source": "external",
    "poses": "poses.csv",
    "trials": [],
    "thresholds": THRESHOLDS,
}


def array(value, size, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"{name} 需要 {size} 个有限数值")
    return a


def unit_quat(q):
    a = array(q, 4, "XYZW 四元数")
    if not np.isclose(np.linalg.norm(a), 1, atol=0.001):
        raise ValueError(f"四元数范数必须为 1，收到 {q}")
    return a


def read_csv(path, fields, *, optional_groups=(), extension=()):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if extension and set(extension).intersection(header):
            fields = [*fields, *extension]
        if len(header) != len(set(header)) or set(fields) - set(header):
            raise ValueError(f"{path} 列名重复或缺少 {sorted(set(fields) - set(header))}")
        rows = []
        for line, row in enumerate(reader, 2):
            try:
                if not optional_groups:
                    rows.append(array([row[k] for k in fields], len(fields), str(path)))
                    continue
                # Only an entirely blank measurement group means “unmeasured”.
                # Half a pose, infinities and literal NaN still indicate invalid input.
                missing = {k for group in optional_groups if all(row.get(k) == "" for k in group) for k in group}
                values = array([row[k] for k in fields if k not in missing], len(fields) - len(missing), str(path))
                sample = np.full(len(fields), np.nan)
                sample[[i for i, k in enumerate(fields) if k not in missing]] = values
                rows.append(sample)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line} 含空值或无效测量") from exc
    return np.asarray(rows).reshape(-1, len(fields))


def read_static_poses(path):
    optional = [*TCP_GROUPS, *[[k] for k in [*WIDTHS, *GRIP_FIELDS]]]
    return read_csv(path, KIN, optional_groups=optional, extension=GRIP_FIELDS)


def write_csv(path, header, data):
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)


def load_session(path):
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    required = set(DEFAULT) - {"thresholds"}
    if (
        required - data.keys()
        or data.get("version") != 2
        or data.get("task") != TASK
        or data.get("robot") != ASSET.robot_asset_id
    ):
        raise ValueError(f"需要 version=2 的 LEMO 双臂传送带会话，缺少 {sorted(required - data.keys())}")
    if data["base_frame"] != "base_link" or data["pose_source"] not in ("external", "sdk_fk"):
        raise ValueError("TCP 必须使用 LEMO base_link 坐标系并注明测量来源")
    for side in SIDES:
        tool = data["tools"][side]
        if tool["parent"] != ASSET.ee_body(side):
            raise ValueError(f"{side} TCP 父连杆与机型不符")
        array(tool["offset_m"], 3, "offset_m")
        unit_quat(tool["rotation_xyzw"])
    thresholds = THRESHOLDS | data.get("thresholds", {})
    for k, v in thresholds.items():
        if k not in {*THRESHOLDS, "grasp_force_n", "grasp_slip_mm"} or not np.isfinite(v) or v <= 0:
            raise ValueError(f"无效阈值 {k}={v}")
    data["thresholds"] = thresholds
    ids = set()
    for trial in data["trials"]:
        name = trial.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in ids:
            raise ValueError(f"实验 id 重复或无效 {name!r}")
        ids.add(name)
        if trial.get("kind") not in KINDS or trial.get("split") not in ("calibration", "validation"):
            raise ValueError(f"{name} 的 kind 或 split 无效")
    return data


def prepare(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_csv(directory / "poses.csv", [*KIN, *GRIP_FIELDS], [])
    write_csv(directory / "feedback_header.csv", ["t_s", *JOINTS, *WIDTHS], [])
    (directory / "session.json").write_text(json.dumps(DEFAULT, ensure_ascii=False, indent=2) + "\n")
    # Reference commands only. All trials start and end near the asset's ready pose.
    initial = ASSET.default_joint_pose | load_task_config(TASK)["robot"].get("initial_joint_positions", {}).get(
        ASSET.robot_asset_id, {}
    )
    nominal = np.rad2deg([initial[j] for j in JOINTS])
    opening = [
        100 * (initial[name] - ASSET.gripper_close[name]) / (v - ASSET.gripper_close[name])
        for side in SIDES
        for name, v in ASSET.gripper_command(side, "open").items()
    ]
    t = np.arange(241) / 60
    motions = {}
    for i, name in enumerate(JOINTS):
        delta = np.zeros((len(t), len(JOINTS)))
        delta[:, i] = 3 * (t >= 0.75)
        motions["step_" + name] = delta
    for hz in (0.5, 1.0):
        delta = np.zeros((len(t), len(JOINTS)))
        delta[:, 0] = 2 * np.sin(2 * np.pi * hz * t)
        motions[f"sine_{int(10 * hz)}"] = delta
    for speed in (1, 2):
        delta = np.zeros((len(t), len(JOINTS)))
        delta[:, 0] = speed * np.minimum(t, 4 - t)
        motions[f"constant_speed_{speed}"] = delta
    motions["multi_joint"] = np.column_stack([2 * np.sin((i + 1) * np.pi * t / 2) for i in range(len(JOINTS))])
    motions["payload"] = motions["multi_joint"]
    for name, delta in motions.items():
        write_csv(
            directory / (name + "_reference.csv"),
            ["t_s", *JOINTS, *OPENINGS],
            np.column_stack((t, nominal + delta, np.tile(opening, (len(t), 1)))),
        )
    return directory / "session.json"
