#!/usr/bin/env python3
"""检查传送带场景与 LEMO 双臂资产，并用本次真机测量生成校准报告。"""

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.paths import repo_root


def main():
    from simulation_rl_infra import parse_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", type=Path, help="新建现场采集模板，不启动仿真")
    group.add_argument("--session", type=Path, help="现场 session.json，省略时仅验收资产与运行时")
    group.add_argument("--recording", type=Path, help="直接读取含 session.json 的 AZ1/LEMO LeRobot 归档目录")
    parser.add_argument("--episode", type=int, default=0, help="归档中的 episode 编号")
    parser.add_argument("--duration", type=float, help="回放起始的秒数，默认整回合")
    parser.add_argument("--out", type=Path, help="新报告目录，默认为 outputs/robot_validation/时间戳")
    parser.add_argument("--strict", action="store_true", help="报告未通过返回 2，证据不足返回 3")
    args = parse_launcher_args(parser)
    if (args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0)) or (
        not args.recording and (args.duration is not None or args.episode)
    ):
        parser.error("--episode / 正数 --duration 仅用于 --recording")
    if args.prepare:
        from simulation_rl_infra.robot_validation.session import prepare

        print(prepare(args.prepare))
        return 0
    out = (
        args.out or repo_root() / "outputs/robot_validation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ).resolve()
    out.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import launch_simulation

    with launch_simulation(None, args):
        from simulation_rl_infra.robot_validation.pipeline import run
        from simulation_rl_infra.robot_validation.session import DEFAULT, load_session

        session = load_session(args.session) if args.session else DEFAULT
        root = args.session.resolve().parent if args.session else out
        if args.recording:
            from simulation_rl_infra.robot_validation.recording import import_recording

            session = import_recording(args.recording, args.episode, args.duration, out)
        status = run(args, session, root, out)
        print(f"\n校准结果 {status}   {out / 'report.html'}", flush=True)
        # Kit fast-shutdown propagates SystemExit only from inside the launcher context.
        if args.strict and status != "PASS":
            raise SystemExit({"FAIL": 2, "PENDING": 3}[status])
    return 0


if __name__ == "__main__":
    sys.exit(main())
