#!/usr/bin/env python3
"""Read-only JointState subscriber, launched with the configured ROS Python.

Only standard-library imports are needed before main; do not import Isaac here.
stdout is a JSON-lines stream consumed by the simulator process.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time


def select_positions(message, stream: dict) -> list[float]:
    names = stream.get("names") or []
    if names:
        if len(set(message.name)) != len(message.name):
            raise ValueError("JointState.name contains duplicate names")
        by_name = dict(zip(message.name, message.position))
        values = [float(by_name[name]) for name in names]
    else:
        values = [float(v) for v in message.position]
    if len(values) != stream["count"] or not all(map(math.isfinite, values)):
        raise ValueError(f"expected {stream['count']} finite positions on {stream['topic']}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams-json", required=True)
    args = parser.parse_args()
    streams = json.loads(args.streams_json)
    try:
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
    except ImportError as exc:
        print(json.dumps({"error": f"需要 ROS 2 的 rclpy/sensor_msgs 和匹配的 Python；"
                         f"请设置 teleop.real_robot.python / ros_setup。{exc}"}), flush=True)
        return 1

    context = Context()
    context.init(args=[])
    node = Node(f"simrl_teleop_input_{os.getpid()}", context=context,
                enable_rosout=False, start_parameter_services=False)
    executor = SingleThreadedExecutor(context=context)
    qos_profile_sensor_data.depth = 1

    def receive(message, index, stream):
        try:
            packet = {"stream": index, "position": select_positions(message, stream),
                      "received_at": time.monotonic()}
        except (ValueError, KeyError) as exc:
            packet = {"error": f"{stream['topic']}: {exc}"}
        print(json.dumps(packet, allow_nan=False), flush=True)

    try:
        for index, stream in enumerate(streams):
            node.create_subscription(JointState, stream["topic"],
                                     lambda msg, i=index, s=stream: receive(msg, i, s),
                                     qos_profile_sensor_data)
        executor.add_node(node)
        while rclpy.ok(context=context):
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
