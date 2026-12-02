"""Chinese human-readable report and the complete machine-readable evidence."""

from __future__ import annotations

import html
import json

import numpy as np

from .metrics import metric, state
from .session import JOINTS, KINDS

LABELS = {"PASS": "通过", "FAIL": "未通过", "PENDING": "待测"}
NAMES = {
    "joint_mapping_deg": "静态关节最大误差 (°)",
    "tcp_mm": "TCP 位置最大误差 (mm)",
    "orientation_deg": "TCP 姿态最大误差 (°)",
    "width_mm": "开口宽度最大误差 (mm)",
    "joint_rmse_deg": "最差关节轨迹 RMSE (°)",
    "delay_ms": "10% 响应延迟差 (ms)",
    "hold_success": "持物验证失败次数（本回合）",
    "grasp_force_n": "夹持力 RMSE (N)",
    "grasp_slip_mm": "滑移量 RMSE (mm)",
    "step": "单关节阶跃",
    "sine": "正弦往复",
    "constant_speed": "恒速往复",
    "multi_joint": "多关节联动",
    "payload": "已知负载",
    "grasp": "已知物体抓取",
}


def distinct_poses(rows):
    distinct = []
    for r in rows:
        if all(np.max(abs(np.subtract(r["encoder_deg"], q))) >= 1 for q in distinct):
            distinct.append(r["encoder_deg"])
    return len(distinct)


def kinematics(rows, source, limits):
    distinct = distinct_poses(rows)
    tcp_rows = [r for r in rows if r["tcp_mm"] is not None]
    tcp_distinct = distinct_poses(tcp_rows)
    notes = []
    if distinct < 20:
        notes.append(f"已采集 {distinct}/20 个不同姿态（至少一个关节相差 1°）。")
    if len(tcp_rows) != len(rows):
        notes.append(f"有 TCP 读数的不同姿态 {tcp_distinct} 个，已采姿态 {distinct} 个。")
    width_distinct = distinct_poses([r for r in rows if r["width_mm"] is not None])
    if width_distinct < distinct and width_distinct < 20:
        notes.append(f"有实测指间距的不同姿态 {width_distinct} 个，毫米精度待测。")
    if source != "external":
        notes.append("TCP 来自 SDK 正运动学，物理末端精度仍需外部测量。")
    checks = {
        key: metric(max((r[key] for r in rows if r[key] is not None), default=None), limits[key])
        for key in ("joint_mapping_deg", "tcp_mm", "orientation_deg", "width_mm")
    }
    if width_distinct < distinct and width_distinct < 20 and checks["width_mm"]["status"] == "PASS":
        checks["width_mm"]["status"] = "PENDING"
    if tcp_distinct < 20 or source != "external":
        for k in ("tcp_mm", "orientation_deg"):
            if checks[k]["status"] == "PASS":
                checks[k]["status"] = "PENDING"
    return {
        "status": state(
            [m["status"] for m in checks.values()] + (["PENDING"] if distinct < 20 or source != "external" else [])
        ),
        "checks": checks,
        "distinct": distinct,
        "tcp_distinct": tcp_distinct,
        "notes": notes,
        "poses": rows,
        "tcp_rmse_mm": float(np.sqrt(np.mean([r["tcp_mm"] ** 2 for r in tcp_rows]))) if tcp_rows else None,
    }


def dynamics(trials):
    groups = {}
    for kind in KINDS:
        items = [v for v in trials if v["kind"] == kind]
        notes = []
        if not items:
            notes.append("缺少该类实测记录")
        elif kind == "step":
            enabled = {
                j
                for v in items
                if v.get("checks", {}).get("delay_ms", {}).get("value") is not None
                for j in v["active_joints"]
            }
            if set(JOINTS) - enabled:
                notes.append("缺可辨识阶跃：" + "、".join(sorted(set(JOINTS) - enabled)))
        elif kind in ("sine", "constant_speed"):
            key = "frequency_hz" if kind == "sine" else "speed_deg_s"
            values = [v[key] for v in items if v.get(key)]
            if len(values) < 2 or max(values) < 1.1 * min(values):
                notes.append("需覆盖至少两种相差 10% 的频率或速度")
        elif kind == "payload" and not any(v.get("matched_unloaded") for v in items):
            notes.append("需有同一指令的空载对照")
        elif kind in ("multi_joint", "grasp") and not any(v["split"] == "validation" for v in items):
            notes.append("需有独立验证记录")
        groups[kind] = {
            "status": state([v["status"] for v in items] + (["PENDING"] if notes else [])),
            "notes": notes,
        }
    return {"status": state([g["status"] for g in groups.values()]), "groups": groups, "trials": trials}


def runtime_comparison(source, live):
    issues, overrides = [], []
    for n, props in source["links"].items():
        actual = live["links"].get(n, {})
        for k in ("mass_kg", "com_m", "inertia_kg_m2"):
            if k not in props:  # AutoCompute: report the effective value explicitly.
                if k not in actual or not np.isfinite(actual[k]).all():
                    issues.append(f"{n}.{k} 自动计算无有效读数")
            elif k not in actual or not np.allclose(props[k], actual[k], rtol=0.001, atol=1e-7):
                issues.append(f"{n}.{k} 与所加载 USD 不同")
    for n, expected in source["joints"].items():
        if expected["kind"] == "fixed":
            continue
        if n not in live["joints"]:
            issues.append(f"{n} 缺少运行时关节")
            continue
        actual = live["joints"][n]
        if (
            "lower" in expected
            and "upper" in expected
            and not np.allclose([expected["lower"], expected["upper"]], actual["limits"], rtol=1e-4, atol=1e-6)
        ):
            issues.append(f"{n} 运行时限位不同")
        for k in ("stiffness", "damping", "effort", "velocity"):
            if k in expected and not np.isclose(expected[k], actual[k], rtol=0.001):
                overrides.append({"joint": n, "field": k, "usd": expected[k], "runtime": actual[k]})
    return issues, overrides


def fmt(v):
    return "—" if v is None else (f"{v:.5g}" if isinstance(v, (float, np.floating)) else str(v))


def table(header, rows):
    def tr(row, tag):
        return "<tr>" + "".join(f"<{tag}>{html.escape(fmt(v))}</{tag}>" for v in row) + "</tr>"

    return (
        "<table><thead>"
        + tr(header, "th")
        + "</thead><tbody>"
        + "".join(tr(r, "td") for r in rows)
        + "</tbody></table>"
    )


def write_report(out, report):
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    asset, kin, dyn = (report[k] for k in ("asset", "kinematics", "dynamics"))
    run = asset["runtime"]

    def notes(seq):
        return "".join("<li>" + html.escape(s) + "</li>" for s in seq)

    chunks = [
        "<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><title>LEMO 双臂传送带仿真与真机校准报告</title>",
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1.2em;color:#182a35}h2{margin-top:2em}table{border-collapse:collapse;display:block;overflow:auto}td,th{border-bottom:1px solid #ddd;padding:.35em .8em;text-align:left}th{background:#eaf2f4}summary{cursor:pointer}small{color:#435d68}</style>",
        "<h1>LEMO 双臂传送带仿真与真机校准报告</h1>",
        f"<p><strong>综合判定　{LABELS[report['status']]}</strong>　{html.escape(report['date'])}</p>",
        table(
            ["验证层次", "结果", "数据"],
            [
                (
                    "URDF → USD 与 PhysX 运行时",
                    LABELS[asset["status"]],
                    f"{len(run['links'])} 个刚体，{len(run['joints'])} 个运动关节",
                ),
                (
                    "静态运动学",
                    LABELS[kin["status"]],
                    " / ".join(f"{s} {v['distinct']} 个姿态" for s, v in kin["arms"].items()),
                ),
                ("动态响应", LABELS[dyn["status"]], f"{len(dyn['trials'])} 条记录"),
            ],
        ),
        f"<p>任务 box_flip · LEMO · {html.escape(run['scene'].split('/')[-1])} · 臂座间距 {run['mount_spacing_m']:.3f} m · {len(run['conveyor_plates'])} 段带面 · {run['backend']} · 物理步长 {run['physics_dt_s'] * 1000:.2f} ms</p>",
        "<p>通过表示本次实测满足工程阈值。待测表示缺少有效测量或实验覆盖。有效测量超限记为未通过。</p>",
        "<h2>1　资产转换与启动后的实测参数</h2>",
        "<p>LEMO 转换核对刚体、惯量张量、碰撞体存在性、关节拓扑、轴向、原点、限位、速度和力限。碰撞表面几何精度需另行测量。</p>",
        "<ul>" + notes(asset["issues"] or ["已比较的字段均在转换与运行时容差内。"]) + "</ul>",
        table(
            ["连杆", "URDF 质量 (kg)", "LEMO USD (kg)", "PhysX (kg)", "重力"],
            [
                (
                    n,
                    p.get("mass_kg"),
                    asset["usd"]["links"].get(n, {}).get("mass_kg"),
                    run["links"].get(n, {}).get("mass_kg"),
                    {True: "启用", False: "关闭"}.get(run["links"].get(n, {}).get("gravity_enabled")),
                )
                for n, p in asset["urdf"]["links"].items()
            ],
        ),
        "<p>角关节按 rad、Nm，移动关节按 m、N。完整质心、惯量、碰撞路径及关节数据见同目录 report.json。</p>",
        table(
            ["关节", "参数", "USD", "PhysX"],
            [(v["joint"], v["field"], v["usd"], v["runtime"]) for v in asset["overrides"]],
        ),
        table(
            ["主动关节", "单位", "URDF 力限", "USD 驱动力限", "PhysX 有效力限"],
            [
                (
                    name,
                    "N" if joint["kind"] == "prismatic" else "N·m",
                    asset["urdf"]["joints"].get(name, {}).get("effort"),
                    joint.get("effort"),
                    run["joints"].get(name, {}).get("effort"),
                )
                for name, joint in asset["usd"]["joints"].items()
                if "drive_type" in joint
            ],
        ),
        "<p>" + html.escape(asset["dynamics_note"]) + "</p>",
        "<p>" + html.escape(asset["gravity_note"]) + "</p>",
        "<h2>2　相同关节角下的末端位姿</h2>",
        "<ul>" + notes(kin["notes"]) + "</ul>",
    ]
    for side, arm in kin["arms"].items():
        chunks.extend(
            [
                f"<h3>{'左臂' if side == 'left' else '右臂'}　{LABELS[arm['status']]}</h3>",
                "<ul>" + notes(arm["notes"]) + "</ul>",
                table(
                    ["指标", "实测", "阈值", "判定"],
                    [(NAMES[k], m["value"], m["limit"], LABELS[m["status"]]) for k, m in arm["checks"].items()],
                ),
                f"<p>TCP 位置 RMSE　{fmt(arm['tcp_rmse_mm'])} mm</p>",
            ]
        )
        feedback_rows = [
            r
            for r in arm["poses"]
            if r.get("real_feedback_rad") is not None or r.get("real_feedback_pct") is not None
        ]
        if feedback_rows:
            chunks.append(
                table(
                    ["姿态", "真机开度 (%)", "真机电机角 (rad)", "仿真等效电机角 (rad)", "绝对角差 (rad)"],
                    [
                        (
                            r["index"],
                            r.get("real_feedback_pct"),
                            r.get("real_feedback_rad"),
                            r.get("sim_equivalent_rad"),
                            r.get("gripper_angle_error_rad"),
                        )
                        for r in feedback_rows
                    ],
                )
            )
            chunks.append("<p>G1Z 的 HDAS 电机角按开度和驱动的反馈标定折算。指间距验收使用独立毫米测量。</p>")
    chunks += [
        "<h2>3　相同控制指令下的动态响应</h2>",
        table(
            ["实验", "判定", "缺少的证据"],
            [(NAMES[k], LABELS[g["status"]], "；".join(g["notes"])) for k, g in dyn["groups"].items()],
        ),
    ]
    record = report["settings"].get("recording")
    if record:
        chunks.append(
            "<p>真机记录 "
            + html.escape(record["session"])
            + f" · episode {record['episode']} · 从首帧起 {record['duration_s']:.2f} s"
            + f" · 使用 {record['frames']} / {record['available_frames']} 帧</p>"
        )
        chunks.append(
            "<p>本次归档用于评估关节和夹爪跟踪。未提供同步的实测带速、箱体轨迹或夹持力。"
            "带板数和速度记录自仿真场景，包裹输送与翻面结果尚待验证。</p>"
        )
    for v in dyn["trials"]:
        chunks.append(f"<h3>{html.escape(v['id'])}　{LABELS[v['status']]}</h3><ul>" + notes(v["notes"]) + "</ul>")
        chunks.append(
            table(
                ["指标", "实测", "阈值", "判定"],
                [(NAMES[k], m["value"], m["limit"], LABELS[m["status"]]) for k, m in v.get("checks", {}).items()],
            )
        )
        if v.get("per_joint_rmse_deg"):
            chunks.append(table(["关节", "轨迹 RMSE (°)"], v["per_joint_rmse_deg"].items()))
            chunks.append(
                table(
                    [
                        "夹爪",
                        "最大误差 ("
                        + ("百分点" if v["gripper_error_unit"] == "percentage_points" else "mm")
                        + ")",
                    ],
                    v["gripper_max_error"].items(),
                )
            )
            if v.get("timing"):
                timing = v["timing"]
                chunks.append(
                    f"<p>真机反馈最大间隔 {timing['max_feedback_interval_ms']:.2f} ms，"
                    f"回放区间内遗漏的目标变化 {timing['omitted_changes']} 次，"
                    f"关节目标最大限幅差 {timing['max_joint_target_clipping_deg']:.4f}°。</p>"
                )
            if v["gripper_error_unit"] == "percentage_points":
                chunks.append("<p>真机提供开度百分比，毫米开口误差待测。</p>")
            if v.get("plot"):
                chunks.append(
                    f"<img style='width:100%;height:auto' alt='指令与双侧实测关节轨迹' src='{v['plot']}'>"
                )
            if v.get("step_response"):
                chunks.append(
                    table(
                        ["阶跃", "响应延迟 (s)", "上升时间 (s)", "稳定时间 (s)", "超调 (%)"],
                        [
                            (side, *[m.get(k) for k in ("delay_s", "rise_s", "settling_s", "overshoot_pct")])
                            for side, m in v["step_response"].items()
                        ],
                    )
                )
            chunks.append(
                f"<p><a href='{v['id']}_sim.csv'>仿真实测轨迹</a>　<a href='{v['id']}_applied.csv'>实际下发目标</a></p>"
            )
    chunks.extend(["<h2>辨识与复核</h2>", "<p>" + html.escape(report["identification_note"]) + "</p>"])
    if report["delay_fit"]:
        chunks.append(
            table(
                ["关节", "建议附加延迟 (ms)", "拟合 RMSE (°)", "独立轨迹原始 (°)", "独立轨迹修正后 (°)"],
                [(n, *v.values()) for n, v in report["delay_fit"].items()],
            )
        )
    chunks.append("<p><a href='report.json'>完整参数、阈值及逐实验数据 (JSON)</a></p></html>")
    (out / "report.html").write_text("\n".join(chunks), encoding="utf-8")


def plot_trajectory(path, commands, real, sim):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 13), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(6, 2, sharex=True)
    for i, name in enumerate(JOINTS, 1):
        ax = axes[(i - 1) % 6, (i - 1) // 6]
        ax.step(commands[:, 0], commands[:, i], where="post", color="#677380", lw=1, ls="--", label="Command")
        ax.plot(real[:, 0], real[:, i], color="#ae4d19", lw=1.5, label="Measured robot")
        ax.plot(sim[:, 0], sim[:, i], color="#00778a", lw=1.2, label="PhysX")
        ax.set(ylabel=name + " (deg)", xlim=(0, sim[-1, 0]))
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8, ncol=3)
    for ax in axes[-1]:
        ax.set_xlabel("Time from first command (s)")
    fig.savefig(path, dpi=115)
