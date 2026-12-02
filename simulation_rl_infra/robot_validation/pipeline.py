"""Validate the LEMO URDF, task articulation and measured real-robot session."""

import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np

import xml.etree.ElementTree as ET
from simulation_rl_infra.robot_validation.metrics import (
    fit_delays,
    state,
    trajectory_metrics,
)
from simulation_rl_infra.robot_validation.report import (
    dynamics,
    kinematics,
    plot_trajectory,
    runtime_comparison,
    write_report,
)
from simulation_rl_infra.robot_validation.runtime import loaded_rig, open_rig
from simulation_rl_infra.robot_validation.session import ASSET, SIDES, TASK, read_static_poses


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_commands(a, b, dt):
    def events(x):
        changed = np.any(abs(np.diff(x[:, 1:], axis=0)) > 1e-4, axis=1)
        return x[np.r_[True, changed]]

    left, right = events(a), events(b)
    return (
        abs(a[-1, 0] - b[-1, 0]) <= dt
        and left.shape == right.shape
        and np.allclose(left[:, 0], right[:, 0], atol=dt, rtol=0)
        and np.allclose(left[:, 1:], right[:, 1:], atol=0.001, rtol=0)
    )


def run(args, session, root, output):
    from simulation_rl_infra.robot_validation.assets import audit, read_urdf, read_usd

    from scripts.convert_galaxea_usd import validate_usd

    mounted = Path(ASSET.urdf_or_usd_path)
    urdf_path = mounted.parents[1] / "urdf/LEMO.urdf"
    urdf, usd = read_urdf(urdf_path), read_usd(mounted)
    issues = audit(urdf, usd)
    try:
        conversion = validate_usd(mounted, ET.parse(urdf_path).getroot())
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        conversion = None
        issues.append(str(exc))
    dynamic_rows, traces = [], {}
    pose_path = root / session["poses"] if args.session and session["poses"] else None
    static_note = None
    try:
        table = read_static_poses(pose_path) if pose_path else []
    except (ValueError, FileNotFoundError) as exc:
        table, static_note = [], str(exc)
    with open_rig(args.device, mounted) as rig:
        live = rig.parameters()
        runtime_issues, overrides = runtime_comparison(usd, live)
        if (
            live["configured_spacing_m"] is not None
            and abs(live["mount_spacing_m"] - live["configured_spacing_m"]) > 0.0001
        ):
            runtime_issues.append("实际臂座间距与任务配置不符")
        static_rows, errors = {side: [] for side in SIDES}, []
        for i, pose in enumerate(table, 1):
            try:
                row = rig.static_pose(pose, session)
                for side in SIDES:
                    static_rows[side].append(dict(row[side], index=i))
            except ValueError as exc:
                errors.append(f"第 {i} 个姿态无效：{exc}")
        arm_results = {s: kinematics(static_rows[s], session["pose_source"], session["thresholds"]) for s in SIDES}
        kin = {"arms": arm_results, "status": state([v["status"] for v in arm_results.values()]), "notes": errors}
        if static_note:
            kin["notes"].append(static_note)
        if kin["notes"]:
            kin["status"] = state([kin["status"], "PENDING"])
        for trial in session["trials"]:
            if trial["kind"] not in ("payload", "grasp"):
                measure(rig, trial, root, session, output, dynamic_rows, traces)
    for trial in session["trials"]:
        if trial["kind"] not in ("payload", "grasp"):
            continue
        try:
            robot_usd = mounted
            if trial["kind"] == "payload":
                robot_usd = loaded_rig(mounted, trial["payload"], output / (trial["id"] + "_load.usda"))
        except (FileNotFoundError, KeyError, ValueError) as exc:
            dynamic_rows.append(
                {
                    "id": trial["id"],
                    "kind": trial["kind"],
                    "split": trial["split"],
                    "status": "PENDING",
                    "notes": [str(exc)],
                }
            )
            continue
        with open_rig(args.device, robot_usd, grasp=trial["kind"] == "grasp") as rig:
            measure(rig, trial, root, session, output, dynamic_rows, traces)
    # Match the full time/command schedule, even if recordings used different wall-clock epochs.
    for row in dynamic_rows:
        if row["id"] not in traces:
            continue
        if row["split"] == "validation":
            for prior in dynamic_rows:
                if (
                    prior["split"] == "calibration"
                    and prior["kind"] == row["kind"]
                    and prior["id"] in traces
                    and (
                        row["feedback_sha256"] == prior["feedback_sha256"]
                        or same_commands(traces[prior["id"]][0], traces[row["id"]][0], live["physics_dt_s"])
                    )
                ):
                    row["notes"].append("验证记录复用了同类标定记录的数据或指令，需要独立轨迹。")
                    row["status"] = state([row["status"], "PENDING"])
                    break
        if row["kind"] == "payload":
            row["matched_unloaded"] = [
                v["id"]
                for v in dynamic_rows
                if v["kind"] not in ("grasp", "payload")
                and v["id"] in traces
                and v["feedback_sha256"] != row["feedback_sha256"]
                and same_commands(traces[v["id"]][0], traces[row["id"]][0], live["physics_dt_s"])
            ]
    dyn = dynamics(dynamic_rows)
    status = "FAIL" if issues or runtime_issues else "PASS"
    delay = None
    note = (
        "在资产与运动学通过后，使用标定集拟合各关节附加延迟，并在独立轨迹上复核。原始验收结果始终按原时间戳计算。"
    )
    if status == kin["status"] == "PASS":
        training, held_out = [], []
        fit_inputs = {v.get("feedback_sha256") for v in dynamic_rows if v["split"] == "calibration"}
        fit_commands = [
            traces[v["id"]][0] for v in dynamic_rows if v["split"] == "calibration" and v["id"] in traces
        ]
        for v in dynamic_rows:
            if v["id"] not in traces or v["kind"] in ("payload", "grasp") or v["notes"]:
                continue
            cmd, real, sim = traces[v["id"]]
            if v["split"] == "calibration":
                training.append((sim, real))
            elif v["feedback_sha256"] not in fit_inputs and not any(
                same_commands(c, cmd, live["physics_dt_s"]) for c in fit_commands
            ):
                held_out.append((sim, real))
        delay = fit_delays(training, held_out)
    if delay:
        note += " 下表仅给出时间偏移的辨识估计，未修改驱动、摩擦或资产。"
    else:
        note += " 本次尚无满足辨识条件的独立数据组合。"
    missing_dynamics = [n for n, j in urdf["joints"].items() if j["kind"] != "fixed" and not j["dynamics"]]
    disabled = [n for n, props in live["links"].items() if not props["gravity_enabled"]]
    gravity_note = "各刚体均参与重力计算。"
    if disabled:
        gravity_note = "当前装配关闭重力的刚体：" + "、".join(disabled) + "。负载实验应关注重力引起的下垂误差。"
    gravity_joints = live["gravity_feedforward_joints"]
    if gravity_joints:
        gravity_note += f"控制器每个物理步为 {len(gravity_joints)} 个机械臂关节施加随姿态变化的重力前馈力矩。"
    else:
        gravity_note += "机械臂关节重力前馈已关闭。"
    asset = {
        "status": status,
        "gravity_note": gravity_note,
        "urdf_path": str(urdf_path),
        "urdf_sha256": digest(urdf_path),
        "usd_path": str(mounted),
        "conversion": conversion,
        "rig_usd_path": str(mounted),
        "urdf": urdf,
        "usd": usd,
        "runtime": live,
        "overrides": overrides,
        "issues": issues + runtime_issues,
        "dynamics_note": "URDF 未声明 dynamics 的关节："
        + "、".join(missing_dynamics)
        + "。实际驱动、摩擦和重力开关取自 PhysX。",
    }
    report = {
        "version": 2,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": state([status, kin["status"], dyn["status"]]),
        "robot": ASSET.robot_asset_id,
        "task": TASK,
        "session_path": str(args.session.resolve()) if args.session else None,
        "pose_sha256": digest(pose_path) if pose_path and pose_path.is_file() else None,
        "settings": session,
        "asset": asset,
        "kinematics": kin,
        "dynamics": dyn,
        "delay_fit": delay,
        "identification_note": note,
    }
    write_report(output, report)
    return report["status"]


def measure(rig, trial, root, session, output, rows, traces):
    row = {"id": trial["id"], "kind": trial["kind"], "split": trial["split"], "status": "PENDING", "notes": []}
    try:
        commands, real, sim, timing = rig.replay(trial, root, session, output)
        row.update(trajectory_metrics(trial, commands, real, sim, session["thresholds"]))
        row.update(
            timing=timing,
            feedback_sha256=digest(root / trial["feedback"]),
            command_sha256=digest(root / trial["commands"]),
            runtime=rig.parameters(),
        )
        row["notes"].extend(timing["setup_notes"])
        if timing["omitted_changes"]:
            row["notes"].append("物理时钟未执行全部指令，请调整指令频率或补录末端反馈。")
        # A measured threshold crossing cannot resolve a delay below either clock's sampling interval.
        if (
            trial["kind"] == "step"
            and max(rig.dt * 1000, timing["max_feedback_interval_ms"]) > session["thresholds"]["delay_ms"] + 1e-5
        ):
            row["notes"].append("采样间隔超过延迟阈值，延迟结果仅供诊断。")
            row["checks"]["delay_ms"]["status"] = "PENDING"
        if timing["max_feedback_interval_ms"] > max(100.0, rig.dt * 3000):
            row["notes"].append("反馈存在过长采样间隔，插值区间需要补录。")
        row["status"] = state(
            [m["status"] for m in row["checks"].values()] + (["PENDING"] if row["notes"] else [])
        )
        if (
            timing["omitted_changes"]
            or timing["setup_notes"]
            or timing["max_feedback_interval_ms"] > max(100.0, rig.dt * 3000)
        ):
            row["status"] = "PENDING"
        row["plot"] = row["id"] + "_response.png"
        plot_trajectory(output / row["plot"], commands, real, sim)
        traces[row["id"]] = commands, real, sim
    except (FileNotFoundError, KeyError, ValueError) as exc:
        row["status"] = "PENDING"
        row["notes"].append(str(exc))
    rows.append(row)
