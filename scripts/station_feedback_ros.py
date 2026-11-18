"""Relay the selected workstation's read-only leader samples to session-local ROS 2 topics."""

from pathlib import Path
import json
import math
import select
import shlex
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState


SCRIPTS = Path(__file__).resolve().parent


def reader_command(station):
    if station["input"] == "piperx_can":
        reader = (SCRIPTS / "piperx_can_feedback.py").read_text()
        return shlex.join(["/usr/bin/python3", "-u", "-c", reader,
                           station["left_usb_serial"], station["right_usb_serial"]])
    if station["input"] == "lemo_ros":
        reader = (SCRIPTS / "lemo_leader_feedback.py").read_text()
        shell = ('source "$1" >&2 && source "$2" >&2 || exit 1; '
                 'export FASTRTPS_DEFAULT_PROFILES_FILE="$3" ROS_DOMAIN_ID="$4" '
                 'ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; shift 4; exec "$@"')
        return shlex.join(["bash", "-c", shell, "simrl-lemo-input", station["ros_setup"],
                           station["workspace_setup"], station["discovery_profile"], str(station["remote_domain"]),
                           "/usr/bin/python3", "-u", "-c", reader, station["machine_profile"],
                           *station["leader_topics"]])
    raise ValueError(f"Unknown station input: {station['input']}")


def main():
    config = json.loads(sys.argv[1])
    station = config["station"]
    arms = config["arms"]
    topics = [arm[f"{part}_topic"] for arm in arms for part in ("joint", "gripper")]
    if len(arms) != 2 or len(set(topics)) != 4:
        raise ValueError("Station feedback requires four distinct JointState topics, left then right")
    if config["joint_units"] not in {"radians", "degrees"}:
        raise ValueError("Expected radians or degrees for teleop.real_robot.joint_units")
    # Piper-X reports millimetres; LEMO reports the calibrated opening percentage.
    width = float(station["gripper_open_mm"]) if station["input"] == "piperx_can" else 100.0
    if not math.isfinite(width) or width <= 0:
        raise ValueError("gripper_open_mm must be positive")
    low, high = config["gripper_range"]
    max_delay = min(0.20, float(config["max_state_age_s"]) / 2)
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4",
               "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2",
               "--", station["ssh_host"], reader_command(station)]
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    def connected():
        # Isaac holds open the write end. EOF also releases SSH if Isaac crashes.
        return not stopping and rclpy.ok() and not select.select([sys.stdin], [], [], 0)[0]

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, stop)
    node = rclpy.create_node(f"simrl_{station['robot_asset_id']}_leader_feedback", start_parameter_services=False)
    publishers = [node.create_publisher(JointState, topic, qos_profile_sensor_data) for topic in topics]
    try:
        while connected():
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as link:
                try:
                    while connected():
                        start = time.monotonic()
                        link.stdin.write("\n")
                        link.stdin.flush()
                        line = link.stdout.readline()
                        if not line:
                            break
                        pair = json.loads(line)
                        # Both readers require samples produced after this request.
                        if pair is not None and time.monotonic() - start <= max_delay:
                            stamp = node.get_clock().now().to_msg()
                            for i, (joints, gripper) in enumerate(pair):
                                if config["joint_units"] == "radians":
                                    joints = [math.radians(v) for v in joints]
                                opening = low + min(1.0, max(0.0, gripper / width)) * (high - low)
                                for j, (part, positions) in enumerate((("joint", joints), ("gripper", [opening]))):
                                    msg = JointState(name=arms[i].get(f"{part}_names") or [], position=positions)
                                    msg.header.stamp = stamp
                                    publishers[2 * i + j].publish(msg)
                        time.sleep(max(0, 1 / 30 - (time.monotonic() - start)))
                except BrokenPipeError:
                    pass
                finally:
                    link.terminate()
            if connected():
                node.get_logger().warning(f"{station['ssh_host']} feedback link closed; reconnecting in 2 seconds")
                time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
