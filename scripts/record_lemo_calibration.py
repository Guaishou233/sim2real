#!/usr/bin/env python3
"""在 ROS 2 工作站订阅 LEMO 双臂目标、反馈及可选的外部测量。"""

import argparse
import csv
import fcntl
import json
import math
import os
import re
import select
import shlex
import subprocess
import tempfile
import time
import sys
from contextlib import ExitStack
from pathlib import Path

SIDES = ("left", "right")
JOINTS = [f"{prefix}_arm_joint{i}" for prefix in ("L", "R") for i in range(1, 7)]
OPENINGS = [side + "_opening_pct" for side in SIDES]
WIDTHS = [side + "_width_mm" for side in SIDES]


POSE_FIELDS = [f"{s}_{k}" for s in SIDES for k in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")]
LEGACY_POSE_HEADER = [*["cmd_" + j for j in JOINTS], *JOINTS, *OPENINGS, *WIDTHS, *POSE_FIELDS]


GRIP_FIELDS = [
    f"{side}_{field}" for field in ("feedback_pct", "feedback_rad", "close_ref_rad", "open_rad") for side in SIDES
]
POSE_HEADER = [*LEGACY_POSE_HEADER, *GRIP_FIELDS]


def g1z_feedback_limits(machine_file):
    """Use the installed G1Z feedback reference, which can differ from the commanded close stop."""
    import yaml
    from ament_index_python.packages import get_package_share_directory

    model = yaml.safe_load(Path(machine_file).read_text())["gripper_profile"]
    if model != "g1z":
        return None
    profile = Path(get_package_share_directory("lemo")) / "profiles/gripper/g1z.yaml"
    data = yaml.safe_load(profile.read_text())
    close = float(data["close_ref_rad"])
    opened = [float(data["geometry"][f"open_rad_{side}"]) for side in SIDES]
    if not math.isfinite(close) or any(not math.isfinite(v) or v == close for v in opened):
        raise ValueError(f"无效的 G1Z 反馈标定：{profile}")
    return [close, close], opened


def grip_snapshot(values, unit, limits):
    empty = [None, None]
    if unit == "rad":
        return [*empty, *values, *empty, *empty]
    if unit == "mm":
        return empty * 4
    if not all(0 <= v <= 100 for v in values):
        raise ValueError(f"夹爪反馈不在 0–100 范围内，请核对话题单位：{values}")
    if limits is None:
        return [*values, *empty, *empty, *empty]
    closed, opened = limits
    angles = [c + (o - c) * pct / 100 for c, o, pct in zip(closed, opened, values)]
    return [*values, *angles, *closed, *opened]


def pose_lock_owner(stream):
    stat = os.fstat(stream.fileno())
    key = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
    try:
        with open("/proc/locks", encoding="ascii") as locks:
            for line in locks:
                fields = line.split()
                if len(fields) >= 6 and fields[1] == "FLOCK" and fields[5] == key:
                    pid = fields[4]
                    try:
                        terminal = os.readlink(f"/proc/{pid}/fd/0")
                    except OSError:
                        terminal = ""
                    if terminal.startswith(("/dev/pts/", "/dev/tty")):
                        return f"（PID {pid}，终端 {terminal}）"
                    return f"（PID {pid}）"
    except OSError:
        pass
    return ""


def pose_writer(stack, path):
    stream = stack.enter_context(path.open("a+", newline="", encoding="utf-8"))
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(
            f"{path} 正由其他进程占用{pose_lock_owner(stream)}。"
            "请回到原采集终端，按该终端提示继续。"
            "如需换终端，在原采集终端按 Ctrl+C 后再启动。"
        ) from None
    stream.seek(0)
    header = next(csv.reader(stream), None)
    if header == LEGACY_POSE_HEADER:
        # Keep both inodes locked across the atomic replacement. Old measurements
        # predate these channels and retain blank feedback fields.
        updated = stack.enter_context(
            tempfile.NamedTemporaryFile(
                mode="w+", dir=path.parent, prefix=".poses-", newline="", encoding="utf-8", delete=False
            )
        )
        temporary = Path(updated.name)
        try:
            fcntl.flock(updated, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.fchmod(updated.fileno(), os.fstat(stream.fileno()).st_mode & 0o777)
            writer = csv.writer(updated)
            writer.writerow(POSE_HEADER)
            for old in csv.reader(stream):
                if len(old) != len(LEGACY_POSE_HEADER):
                    raise ValueError(f"旧姿态行字段不完整：{path}")
                writer.writerow([*old, *([None] * len(GRIP_FIELDS))])
            updated.flush()
            os.fsync(updated.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        stream, header = updated, POSE_HEADER
    if header is not None and header != POSE_HEADER:
        raise ValueError(f"静态表头与 LEMO 双臂字段不一致：{path}")
    stream.seek(0, os.SEEK_END)
    writer = csv.writer(stream)
    if header is None:
        writer.writerow(POSE_HEADER)
        stream.flush()

    def append(row):
        if len(row) != len(POSE_HEADER):
            raise ValueError("LEMO 快照字段数有误")
        writer.writerow(row)
        stream.flush()

    return append


def station_poses(args, config, root):
    import yaml

    task_file = root / "simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml"
    station = yaml.safe_load(task_file.read_text())["teleop"]["stations"]["lemo_leaders"]
    args.station_machine_profile = station["machine_profile"]
    # The station's DDS discovery is loopback-only. Run the subscriber there,
    # keep terminal input on stdin and reserve stdout for complete measurement rows.
    bootstrap = (
        'source "$1" >&2 && source "$2" >&2 || exit 1; '
        'export FASTRTPS_DEFAULT_PROFILES_FILE="$3" ROS_DOMAIN_ID="$4" '
        'ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; shift 4; exec "$@"'
    )
    command = shlex.join(
        [
            "bash",
            "-c",
            bootstrap,
            "lemo-pose-reader",
            station["ros_setup"],
            station["workspace_setup"],
            station["discovery_profile"],
            str(station["remote_domain"]),
            "/usr/bin/python3",
            "-u",
            "-c",
            Path(__file__).read_text(),
            "--read-poses",
            json.dumps(vars(args), default=str),
            config["base_frame"],
        ]
    )
    path = args.session.resolve().parent / config["poses"]
    with ExitStack() as stack:
        append = pose_writer(stack, path)
        print(f"连接 {station['ssh_host']}，本机保存到 {path}", flush=True)
        proc = stack.enter_context(
            subprocess.Popen(
                [
                    "ssh",
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    "-o",
                    "ServerAliveInterval=5",
                    "-o",
                    "ServerAliveCountMax=2",
                    "--",
                    station["ssh_host"],
                    command,
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
        )
        count = 0
        try:
            for line in proc.stdout:
                append(json.loads(line))
                count += 1
                print(f"已记录 {count} 个姿态。", flush=True)
            return proc.wait()
        except KeyboardInterrupt:
            return 0
        finally:
            if proc.poll() is None:
                proc.terminate()


def stamp(message):
    s = message.header.stamp
    if s.sec == 0 and s.nanosec == 0:
        raise ValueError("话题缺少源时间戳，请在发布端使用同一 ROS 时钟")
    return s.sec + s.nanosec / 1e9


def joint_values(msg, names, count):
    if names:
        if len(set(msg.name)) != len(msg.name) or len(msg.name) != len(msg.position):
            raise ValueError("JointState 中名称重复或位置缺失")
        positions = dict(zip(msg.name, msg.position))
        return [positions[k] for k in names]
    if len(msg.position) != count:
        raise ValueError(f"JointState 需要 {count} 个有序位置或显式通道名")
    return list(msg.position)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, help="静态模式默认使用本仓库 lemo_field_session")
    parser.add_argument("--local-ros", action="store_true", help="在当前 ROS 域读取静态姿态")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--poses", action="store_true", help="摆稳后按回车，自动保存夹爪反馈；两项实测毫米宽度可选")
    mode.add_argument("--trial", help="实验 id，Ctrl+C 停止")
    parser.add_argument("--kind", choices=["step", "sine", "constant_speed", "multi_joint", "payload", "grasp"])
    parser.add_argument("--split", choices=["calibration", "validation"], default="calibration")
    parser.add_argument("--setup-json", type=Path, help="实验附加字段，如 payload、arm、hold_s")
    for stream in ("command", "feedback"):
        for sensor, default in (("arm", "arm"), ("gripper", "gripper")):
            parser.add_argument(
                f"--{stream}-{sensor}-topics",
                nargs=2,
                metavar=("LEFT", "RIGHT"),
                default=[f"/hdas/feedback_{default}_{s}" for s in SIDES] if stream == "feedback" else None,
            )
    for s in SIDES:
        parser.add_argument(f"--{s}-joint-names", nargs=6, help="按该臂 J1…J6 顺序列出消息里的名称")
    parser.add_argument("--pose-topics", nargs=2, help="基座系中的左右 TCP PoseStamped")
    parser.add_argument("--grasp-topic", help="JointState，命名通道 grip_force_n、slip_mm")
    parser.add_argument(
        "--feedback-gripper-unit",
        choices=["pct", "mm", "rad"],
        default="pct",
        help="反馈话题的原始单位；rad 支持静态采集",
    )
    parser.add_argument("--sync-ms", type=float, default=10, help="合并每组源时间戳所允许的最大跨度")
    args = parser.parse_args()
    if not (math.isfinite(args.sync_ms) and args.sync_ms > 0):
        parser.error("同步窗口须为正数")
    if args.feedback_gripper_unit == "rad" and not args.poses:
        parser.error("动态回放输入支持 pct 或 mm，rad 话题可用于 --poses")
    native_grips = {f"/hdas/feedback_gripper_{side}" for side in SIDES}
    if args.feedback_gripper_unit != "pct" and native_grips.intersection(args.feedback_gripper_topics):
        parser.error("当前 LEMO HDAS 夹爪话题发布 0–100，其他单位请指定对应传感器话题")
    custom_command = args.command_arm_topics is not None or args.command_gripper_topics is not None
    for field, topic in (
        ("command_arm_topics", "target_joint_state_arm"),
        ("command_gripper_topics", "target_position_gripper"),
    ):
        if getattr(args, field) is None:
            setattr(args, field, [f"/motion_target/{topic}_{side}" for side in SIDES])
    root = Path(__file__).resolve().parents[1]
    if args.session is None:
        if not args.poses:
            parser.error("--trial 需要 --session")
        args.session = root / "outputs/robot_validation/lemo_field_session/session.json"
        if not args.session.parent.exists():
            subprocess.run(
                [str(root / "scripts/calibrate_lemo.sh"), "--prepare", str(args.session.parent)], check=True
            )
    config = json.loads(args.session.read_text())
    if (config.get("version"), config.get("robot"), config.get("task")) != (2, "lemo_bi", "box_flip"):
        parser.error("需要 LEMO 双臂传送带 session.json")
    if args.poses and (not config["poses"] or config.get("base_frame") != "base_link"):
        parser.error("静态会话需要 poses 文件与 base_link 坐标系")
    if args.poses and not args.local_ros and not custom_command:
        return station_poses(args, config, root)
    if args.trial and (not args.kind or not re.fullmatch(r"[A-Za-z0-9_-]+", args.trial)):
        parser.error("--trial 需要有效的 id 和 --kind")
    if args.kind == "grasp" and not args.grasp_topic:
        parser.error("--kind grasp 需要 --grasp-topic")
    return record(args, config)


def record(args, config, *, stream_poses=False):
    folder = None if stream_poses else args.session.resolve().parent
    if any(t["id"] == args.trial for t in config["trials"]):
        raise ValueError("实验 id 已存在")
    meta = json.loads(args.setup_json.read_text()) if args.setup_json else {}
    from geometry_msgs.msg import PoseStamped
    from rclpy import init, ok, spin_once, try_shutdown
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    groups = {}
    topics = {}
    names = {}
    for stream in ("command", "feedback"):
        groups[stream] = []
        for sensor in ("arm", "gripper"):
            for side, topic in zip(SIDES, getattr(args, f"{stream}_{sensor}_topics")):
                key = f"{stream}_{sensor}_{side}"
                groups[stream].append(key)
                topics[key] = topic
                if sensor == "arm":
                    names[key] = getattr(args, f"{side}_joint_names")
    if {topics[k] for k in groups["command"]} & {topics[k] for k in groups["feedback"]}:
        raise ValueError("下发目标和实测反馈需要来自独立话题")
    if args.poses:
        if args.pose_topics:
            topics.update(zip(("pose_left", "pose_right"), args.pose_topics))
    if args.kind == "grasp":
        topics["grasp"] = args.grasp_topic
        groups["feedback"].append("grasp")
    counts = dict(poses=0, command=0, feedback=0)
    latest, previous = {}, {}
    sources = {}
    limits = None
    if args.poses and getattr(args, "station_machine_profile", None) and args.feedback_gripper_unit == "pct":
        if args.feedback_gripper_topics == [f"/hdas/feedback_gripper_{s}" for s in SIDES]:
            limits = g1z_feedback_limits(args.station_machine_profile)
    init(args=[])
    node = Node(f"lemo_calibration_{os.getpid()}", enable_rosout=False, start_parameter_services=False)
    with ExitStack() as stack:
        stack.callback(try_shutdown)
        stack.callback(node.destroy_node)

        def writer(filename, header, mode):
            f = stack.enter_context((folder / filename).open(mode, newline="", encoding="utf-8"))
            w = csv.writer(f)
            if mode == "x" or f.tell() == 0:
                w.writerow(header)

            def append(row):
                w.writerow(row)
                f.flush()

            return append

        if args.poses:
            if stream_poses:

                def save_pose(row):
                    print(json.dumps(row, allow_nan=False), flush=True)
            else:
                save_pose = pose_writer(stack, folder / config["poses"])
            if not args.pose_topics:
                print("当前采集关节与夹爪反馈，外部 TCP 留空，报告标为待测。", file=sys.stderr, flush=True)
            print("真机目标 " + " ".join(topics[k] for k in groups["command"]), file=sys.stderr, flush=True)
        else:
            sources = {"commands": args.trial + "_commands.csv", "feedback": args.trial + "_feedback.csv"}
            if any((folder / path).exists() for path in sources.values()):
                raise ValueError("实验 CSV 已存在")
            grippers = OPENINGS if args.feedback_gripper_unit == "pct" else WIDTHS
            writers = {
                "command": writer(sources["commands"], ["t_s", *JOINTS, *OPENINGS], "x"),
                "feedback": writer(
                    sources["feedback"],
                    ["t_s", *JOINTS, *grippers, *(["grip_force_n", "slip_mm"] if args.kind == "grasp" else [])],
                    "x",
                ),
            }

        def aligned(keys):
            if not all(k in latest for k in keys):
                return False
            ts = [latest[k][0] for k in keys]
            return max(ts) - min(ts) <= args.sync_ms / 1000

        def joined(keys):
            return [v for k in keys for v in latest[k][1]]

        def receive(key, msg):
            t = stamp(msg)
            if key in latest and t == latest[key][0] and args.poses:
                return
            if key in latest and t <= latest[key][0]:
                raise ValueError(f"{key} 时间戳未递增")
            if key.startswith("pose_"):
                if msg.header.frame_id.lstrip("/") != config["base_frame"]:
                    raise ValueError("PoseStamped.frame_id 与 session 基座不符")
                p, q = msg.pose.position, msg.pose.orientation
                data = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            elif key == "grasp":
                data = joint_values(msg, ["grip_force_n", "slip_mm"], 2)
            elif key in names:
                data = list(map(math.degrees, joint_values(msg, names[key], 6)))
            else:
                data = joint_values(msg, None, 1)
            if not all(map(math.isfinite, data)):
                raise ValueError(f"{key} 含非有限数据")
            latest[key] = (t, data)
            if args.poses:
                return
            stream = "command" if key.startswith("command_") else "feedback"
            keys = groups[stream]
            if not aligned(keys) or any(latest[k][0] <= previous.get(k, -math.inf) for k in keys):
                return
            for k in keys:
                previous[k] = latest[k][0]
            if stream == "command" and not counts["feedback"]:
                return
            writers[stream]([max(previous[k] for k in keys), *joined(keys)])
            counts[stream] += 1

        for key, topic in topics.items():
            typ = PoseStamped if key.startswith("pose_") else JointState
            node.create_subscription(typ, topic, lambda msg, k=key: receive(k, msg), qos_profile_sensor_data)
        print(
            "摆稳后直接按 Enter 保存。如另有左右指间距实测值，可输入两个毫米值再按 Enter。"
            if args.poses
            else "已订阅，运动结束后保留一段静止反馈，再按 Ctrl+C。",
            file=sys.stderr,
            flush=True,
        )
        try:
            while ok():
                spin_once(node, timeout_sec=0.01)
                if args.poses and select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    try:
                        width = [float(v) for v in line.split()]
                    except ValueError:
                        width = [float("nan")]
                    if width and (len(width) != 2 or not all(math.isfinite(v) and v >= 0 for v in width)):
                        print("需要左右两项毫米读数。", file=sys.stderr)
                        continue
                    # A 30 Hz target and 200 Hz encoders may be at different
                    # phases on Enter. Keep spinning briefly for a fresh match.
                    until = time.monotonic() + 0.5
                    while time.monotonic() < until:
                        if aligned(topics):
                            now = node.get_clock().now().nanoseconds / 1e9
                            if -0.05 <= now - max(t for t, _ in latest.values()) <= 0.5:
                                break
                        spin_once(node, timeout_sec=0.01)
                    else:
                        now = node.get_clock().now().nanoseconds / 1e9
                        missing = [
                            topic for k, topic in topics.items() if k not in latest or now - latest[k][0] > 0.5
                        ]
                        reason = (
                            "等待新数据 " + " ".join(missing)
                            if missing
                            else f"源时间戳跨度超过 {args.sync_ms:g} ms"
                        )
                        print(f"{reason}，本次未记录。", file=sys.stderr, flush=True)
                        continue
                    cmd, fb = joined(groups["command"]), joined(groups["feedback"])
                    tcp = joined(["pose_left", "pose_right"]) if args.pose_topics else [None] * len(POSE_FIELDS)
                    native = fb[12:14]
                    grip = grip_snapshot(native, args.feedback_gripper_unit, limits)
                    if not width:
                        width = native if args.feedback_gripper_unit == "mm" else [None, None]
                    save_pose([*cmd[:12], *fb[:12], *cmd[12:], *width, *tcp, *grip])
                    if grip[2] is not None:
                        label = "G1Z 开度折算电机角" if limits else "夹爪反馈角"
                        print(f"{label}：左 {grip[2]:.3f} rad，右 {grip[3]:.3f} rad", file=sys.stderr, flush=True)
                    counts["poses"] += 1
                    if not stream_poses:
                        print(f"已记录 {counts['poses']} 个姿态。", flush=True)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
    if args.trial:
        if min(counts["command"], counts["feedback"]) < 2:
            print("有效数据不足，原始 CSV 保留，实验未登记。", file=sys.stderr)
            return 2
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            config = json.loads(args.session.read_text())
            if any(t["id"] == args.trial for t in config["trials"]):
                raise ValueError("实验 id 已存在，原始采样保留")
            config["trials"].append(
                dict(
                    meta,
                    **sources,
                    id=args.trial,
                    kind=args.kind,
                    split=args.split,
                    feedback_gripper_unit=args.feedback_gripper_unit,
                )
            )
            temp = args.session.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
            temp.replace(args.session)
        finally:
            os.close(fd)
    print(counts, file=sys.stderr)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--read-poses"]:
        options = argparse.Namespace(**json.loads(sys.argv[2]))
        sys.exit(record(options, {"base_frame": sys.argv[3], "trials": []}, stream_poses=True))
    sys.exit(main())
