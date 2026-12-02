"""Metrics on a common clock. No temporal alignment is applied to acceptance errors."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .session import JOINTS, unit_quat


def state(checks):
    if "FAIL" in checks:
        return "FAIL"
    return "PASS" if checks and all(s == "PASS" for s in checks) else "PENDING"


def metric(value, limit):
    return {
        "value": value,
        "limit": limit,
        "status": "PENDING" if value is None or limit is None else ("PASS" if value <= limit else "FAIL"),
    }


def pose_errors(real, sim):
    return (
        float(np.linalg.norm(np.subtract(real[:3], sim[:3])) * 1000),
        float(
            np.rad2deg(
                (
                    Rotation.from_quat(unit_quat(real[3:])).inv() * Rotation.from_quat(unit_quat(sim[3:]))
                ).magnitude()
            )
        ),
    )


def interp(t, source_t, values):
    if t[0] < source_t[0] - 1e-8 or t[-1] > source_t[-1] + 1e-8:
        raise ValueError("测量时间超出共同区间")
    return np.column_stack([np.interp(t, source_t, channel) for channel in values.T])


def response(t, measured, event, baseline, amplitude):
    """Step metrics relative to command onset, linearly interpolated crossings."""
    if event <= t[0] or event >= t[-1]:
        return {}
    ts = np.r_[event, t[t > event]]
    progress = (np.interp(ts, t, measured) - baseline) / amplitude

    def cross(fraction):
        hits = np.flatnonzero(progress >= fraction)
        if not len(hits) or hits[0] == 0:
            return None
        i = hits[0]
        return float(np.interp(fraction, progress[i - 1 : i + 1], ts[i - 1 : i + 1]) - event)

    onset, high = cross(0.1), cross(0.9)
    outside = np.flatnonzero(abs(progress - 1) > 0.05)
    i = int(outside[-1]) + 1 if len(outside) else 0
    settled = float(ts[i] - event) if i < len(ts) and ts[-1] - ts[i] >= 0.1 else None
    return {
        "delay_s": onset,
        "rise_s": high - onset if onset is not None and high is not None else None,
        "settling_s": settled,
        "overshoot_pct": max(0.0, float(progress.max() - 1) * 100),
    }


def trajectory_metrics(trial, commands, real, sim, limits):
    # First columns are the original common-clock seconds relative to the first command.
    n = len(JOINTS)
    t = sim[:, 0]
    rq = interp(t, real[:, 0], real[:, 1 : n + 1])
    errors = sim[:, 1 : n + 1] - rq
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    measured_g = interp(t, real[:, 0], real[:, n + 1 : n + 3])
    grip_error = np.abs(measured_g - sim[:, n + 1 : n + 3]).max(axis=0)
    pct = trial.get("feedback_gripper_unit", "mm") == "pct"
    checks = {
        "joint_rmse_deg": metric(float(max(rmse)), limits["joint_rmse_deg"]),
        "width_mm": metric(None if pct else float(max(grip_error)), limits["width_mm"]),
    }
    active = np.flatnonzero(np.ptp(commands[:, 1 : n + 1], axis=0) > 0.5)
    result = {
        "per_joint_rmse_deg": dict(zip(JOINTS, rmse.tolist())),
        "gripper_error_unit": "percentage_points" if pct else "mm",
        "gripper_max_error": dict(zip(("left", "right"), grip_error.tolist())),
        "active_joints": [JOINTS[i] for i in active],
        "checks": checks,
        "notes": [],
    }
    if not len(active) and trial["kind"] != "grasp":
        result["notes"].append("没有足够的关节激励（指令行程需大于 0.5°）")
    if trial["kind"] == "multi_joint" and len(active) < 2:
        result["notes"].append("联动实验需要至少两个运动关节")
    if trial["kind"] == "step":
        delta_ms = None
        if len(active) == 1:
            j = active[0]
            u = commands[:, j + 1]
            edges = np.flatnonzero(abs(np.diff(u)) > 0.01)
            if len(edges) == 1:
                e = edges[0] + 1
                event, amplitude = commands[e, 0], u[e] - u[e - 1]
                responses = {}
                for label, samples in (("real", real), ("sim", sim)):
                    clock, q = samples[:, 0], samples[:, j + 1]
                    before = (clock >= 0) & (clock < event)
                    if before.sum() >= 2:
                        responses[label] = response(clock, q, event, np.median(q[before]), amplitude)
                result["step_response"] = responses
                a, b = [responses.get(k, {}).get("delay_s") for k in ("real", "sim")]
                if a is not None and b is not None:
                    delta_ms = float(abs(a - b) * 1000)
        checks["delay_ms"] = metric(delta_ms, limits["delay_ms"])
        if delta_ms is None:
            result["notes"].append("需单关节单阶跃、稳定基线和可辨识的 10% 上升沿")
    if trial["kind"] in ("sine", "constant_speed"):
        if len(active) != 1:
            result["notes"].append("需要独立单关节往复轨迹")
        else:
            j = active[0]
            u = commands[:, j + 1]
            # A turning point must separate two runs spanning more than measurement noise.
            if (
                np.ptp(u) <= 0.5
                or min(u.max() - u[0], u.max() - u[-1]) <= 0.25
                and min(u[0] - u.min(), u[-1] - u.min()) <= 0.25
            ):
                result["notes"].append("未检测到有效的往复运动")
            rate = np.diff(u) / np.diff(commands[:, 0])
            result["peak_command_speed_deg_s"] = float(np.max(abs(rate)))
            if trial["kind"] == "sine":
                centered = u - (u.max() + u.min()) / 2
                crossings = np.flatnonzero((centered[:-1] <= 0) & (centered[1:] > 0))
                if len(crossings) >= 2:
                    result["frequency_hz"] = float(1 / np.median(np.diff(commands[crossings, 0])))
                else:
                    result["notes"].append("正弦轨迹需要至少两个同向过零点")
            else:
                moving = abs(rate) > max(0.01, abs(rate).max() * 0.1)
                speeds = abs(rate[moving])
                if not len(speeds) or np.std(speeds) > 0.15 * np.mean(speeds):
                    result["notes"].append("恒速段速度变化超过 15%")
                else:
                    result["speed_deg_s"] = float(np.median(speeds))
    if trial["kind"] == "grasp":
        lo, hi = trial["hold_s"]
        mask = (t >= lo) & (t <= hi)
        if lo < 0 or hi <= lo or hi > t[-1] + 1e-8 or mask.sum() < 3:
            raise ValueError("grasp.hold_s 须包含至少三个共同采样点并位于回放内")
        # Both force channels are total opposing pad normal force in N.
        rf = interp(t, real[:, 0], real[:, n + 3 : n + 5])
        sim_force, sim_object_in_tcp = sim[mask, n + 3], sim[mask, n + 4 : n + 7]
        slip = np.linalg.norm(sim_object_in_tcp - sim_object_in_tcp[0], axis=1) * 1000
        for key, x, y in (("grasp_force_n", rf[mask, 0], sim_force), ("grasp_slip_mm", rf[mask, 1], slip)):
            checks[key] = metric(
                float(np.sqrt(np.mean((x - y) ** 2))) if np.isfinite(y).all() else None, limits.get(key)
            )
        result["hold"] = {
            "real_mean_force_n": float(rf[mask, 0].mean()),
            "sim_mean_force_n": float(sim_force.mean()) if np.isfinite(sim_force).all() else None,
            "real_peak_slip_mm": float(rf[mask, 1].max()),
            "sim_peak_slip_mm": float(slip.max()),
        }
        held_clear = trial.get("held_clear")
        simulated_clear = bool(np.all(sim[mask, -1] > 0.5))
        result["hold"].update(real_held_clear=held_clear, sim_held_clear=simulated_clear)
        if isinstance(held_clear, bool):
            checks["hold_success"] = metric(float(not (held_clear and simulated_clear)), 0)
        else:
            result["notes"].append("缺少真机观察到的持物离台结果 held_clear")
        if not np.isfinite(sim_force).all():
            result["notes"].append("形变箱壁未提供手指成对法向力；该项待测。")
        if np.min(sim_force) <= 1e-4 or np.min(rf[mask, 0]) <= 1e-4:
            result["notes"].append("保持段未持续测得双指夹持力")
    status = [m["status"] for m in checks.values()]
    result["status"] = state(status + (["PENDING"] if result["notes"] else []))
    return result


def fit_delays(training, held_out):
    """Fit a per-joint extra simulation delay on calibration trials, then score held-out trials."""
    if not training or not held_out:
        return None

    def loss(cases, joint, lag):
        squared_sum, count = 0.0, 0
        for sim, real in cases:
            t = sim[:, 0]
            mask = (t >= 0.25) & (t <= t[-1] - 0.25)
            if mask.sum() < 5 or min(np.ptp(real[:, joint]), np.ptp(sim[:, joint])) <= 0.5:
                continue
            pred = np.interp(t[mask] - lag, t, sim[:, joint])
            measured = np.interp(t[mask], real[:, 0], real[:, joint])
            squared_sum += np.sum((pred - measured) ** 2)
            count += len(pred)
        return float(np.sqrt(squared_sum / count)) if count else None

    result = {}
    grid = np.arange(-0.25, 0.251, 0.005)
    for j, name in enumerate(JOINTS, 1):
        before = loss(held_out, j, 0)
        if before is None or loss(training, j, 0) is None:
            continue
        errors = [loss(training, j, lag) for lag in grid]
        best = int(np.argmin(errors))
        lag = grid[best]
        result[name] = {
            "extra_delay_ms": round(lag * 1000),
            "fit_rmse_deg": errors[best],
            "holdout_before_deg": before,
            "holdout_after_deg": loss(held_out, j, lag),
        }
    return result or None
