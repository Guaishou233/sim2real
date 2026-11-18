"""Read both LEMO leader encoders on the workstation; stdout replies to snapshot requests."""

import json
import math
import os
from pathlib import Path
import sys
import time


def calibration(machine_path, share):
    import yaml

    def load(path):
        return yaml.safe_load(path.read_text())

    base = load(share / "config/teleop.yaml")
    # Prefer the merged profile used by the running bridge when it is still on disk.
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = proc.read_bytes().decode().split("\0")
        except (OSError, UnicodeError):
            continue
        if Path(args[0]).name != "teleop_bridge_node":
            continue
        for key, value in zip(args, args[1:]):
            if key == "--params-file" and Path(value).is_file():
                for section in load(Path(value)).values():
                    merged = section.get("ros__parameters", {}).get("config_path")
                    if merged and Path(merged).is_file():
                        return load(Path(merged))
    profile = load(machine_path)["leader_profile"]
    base.update(load(share / "profiles/leader" / f"{profile}.yaml"))
    return base


def decode_leader(ticks, config, side):
    if len(ticks) != 7 or any(not 0 <= v < 4096 for v in ticks):
        raise ValueError("expected seven 12-bit LEMO encoder positions")
    servo_signs = config["servo_joint_signs"]
    offsets = config[f"servo_joint_offsets_deg_{side}"]
    follower_signs = config[f"follower_joint_signs_{side}"]
    feetech = config["feetech"]
    angles = []
    for i, tick in enumerate(ticks[:6]):
        center, per_turn = 2048, 4096
        if feetech["enabled"] and i == feetech["joint_index"]:
            center, per_turn = feetech["center_tick"], feetech["ticks_per_turn"]
        degrees = (tick - center) * 360.0 / per_turn - offsets[i]
        angles.append(((degrees + 180) % 360 - 180) * servo_signs[i] * follower_signs[i])
    gripper = config["gripper_ticks"]
    opening = 100 * (ticks[6] - gripper["closed"]) / (gripper["open"] - gripper["closed"])
    if not all(map(math.isfinite, [*angles, opening])):
        raise ValueError("invalid LEMO leader calibration")
    return angles, min(100.0, max(0.0, opening))


def main():
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from g4_spi.msg import ServoStates
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    machine, left, right = sys.argv[1:]
    config = calibration(Path(machine), Path(get_package_share_directory("lemo")))
    rclpy.init(args=[])
    node = rclpy.create_node(f"simrl_leader_reader_{os.getpid()}", enable_rosout=False,
                             start_parameter_services=False)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    samples = [None, None]
    since = 0

    def receive(message, index, side):
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        if since <= stamp <= time.time_ns():
            samples[index] = decode_leader(message.position, config, side)

    try:
        for index, (side, topic) in enumerate((("left", left), ("right", right))):
            node.create_subscription(ServoStates, topic,
                                     lambda msg, i=index, s=side: receive(msg, i, s), qos)
        for _ in sys.stdin:
            since = time.time_ns()
            samples[:] = [None, None]
            deadline = time.monotonic() + 0.12
            while None in samples and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=max(0, deadline - time.monotonic()))
            print(json.dumps(samples if None not in samples else None, allow_nan=False), flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
