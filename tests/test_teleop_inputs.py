"""Input events/ROS feedback must change the existing joint-target boundary."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch

from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.robots.action_adapter import JointActionSpec
from simulation_rl_infra.teleop import JointKeyboardController, Ros2JointInput, load_teleop_settings


@pytest.fixture
def adapter():
    asset = get_robot_asset("lemo")
    names = [name for side in ("left", "right")
             for name in [*asset.arm_joints(side), *asset.gripper_command(side, "open")]]
    limits = torch.tensor([-1., 1.]).repeat(1, len(names), 1)
    limits[:, (6, 13)] = torch.tensor([0., .048])
    robot = SimpleNamespace(joint_names=names, data=SimpleNamespace(
        default_joint_pos=torch.zeros(1, len(names)), joint_pos=torch.zeros(1, len(names)),
        soft_joint_pos_limits=limits))
    robot.set_joint_position_target = lambda target: setattr(robot, "target", target.clone())
    spec = JointActionSpec({"units": "degrees", "arms": [
        {"robot": "robot", "asset_side": side} for side in ("left", "right")]},
        [SimpleNamespace(name="robot", asset_id="lemo_bi")])
    return spec.bind({"robot": robot})


def test_keyboard_changes_only_the_selected_arm_and_retains_targets(adapter):
    keyboard = JointKeyboardController(adapter)
    keyboard.handle_key("Q", True)
    command = keyboard.advance(.1)
    adapter.apply(command)
    assert command[0] == pytest.approx(3.)
    assert adapter.robots["robot"].target[0, 0] == pytest.approx(np.deg2rad(3.))
    assert np.count_nonzero(command) == 1
    keyboard.handle_key("Q", False)
    np.testing.assert_array_equal(keyboard.advance(.1), command)
    keyboard.handle_key("TAB", True)
    keyboard.handle_key("TAB", True)  # repeated presses must not switch back
    keyboard.handle_key("Q", True)
    keyboard.handle_key("X", True)
    command = keyboard.advance(.2)
    assert keyboard.active_arm == 1
    assert command[0] == pytest.approx(3.)
    assert command[7] == pytest.approx(6.)
    assert command[13] == pytest.approx(20.)
    assert command[6] == 0


def test_keyboard_clamps_targets_without_windup_and_stops_on_space(adapter):
    keyboard = JointKeyboardController(adapter)
    keyboard.handle_key("Q", True)
    keyboard.handle_key("X", True)
    command = keyboard.advance(100.)
    assert command[0] == pytest.approx(np.rad2deg(1.))
    assert command[6] == 100.
    keyboard.handle_key("Q", False)
    keyboard.handle_key("A", True)
    assert keyboard.advance(.1)[0] == pytest.approx(command[0] - 3.)
    keyboard.handle_key("SPACE", True)
    np.testing.assert_array_equal(keyboard.advance(.1), adapter.observe()[0].numpy())
    keyboard.handle_key("P", True)
    assert keyboard.stop_requested


def test_keyboard_focus_loss_drops_held_motion(adapter):
    keyboard = JointKeyboardController(adapter)
    keyboard.handle_key("Q", True)
    command = keyboard.advance(.1)
    keyboard._window = SimpleNamespace(is_focused=lambda: False)
    np.testing.assert_array_equal(keyboard.advance(.1), command)
    keyboard._window = SimpleNamespace(is_focused=lambda: True)
    np.testing.assert_array_equal(keyboard.advance(.1), command)


def test_keyboard_respects_radian_calibration_and_variable_joint_count(adapter):
    cfg = {"units": "radians", "mode": "default_offset", "gripper_range": [-1, 1], "arms": [{
        "robot": "robot", "asset_side": "left", "joints": ["L_arm_joint1"],
        "signs": [-1], "offsets_radians": [.1]}]}
    spec = JointActionSpec(cfg, [SimpleNamespace(name="robot", asset_id="lemo_bi")])
    bound = spec.bind(adapter.robots)
    keyboard = JointKeyboardController(bound)
    initial = bound.observe()[0].numpy()
    keyboard.handle_key("Q", True)
    keyboard.handle_key("X", True)
    command = keyboard.advance(.1)
    assert command.shape == (2,)
    assert command[0] - initial[0] == pytest.approx(np.deg2rad(3.))
    assert command[1] == pytest.approx(-.8)
    bound.apply(command)
    assert bound.robots["robot"].target[0, 0] == pytest.approx(-np.deg2rad(3.))
    command = keyboard.advance(100.)
    bound.apply(command)
    assert bound.robots["robot"].target[0, 0] == pytest.approx(-1.)


def ros_config():
    return {"arms": [{"joint_topic": f"/test/{side}/arm", "gripper_topic": f"/test/{side}/grip"}
                     for side in ("left", "right")], "max_state_age_s": .5}


def fill_feedback(source, timestamp):
    for i, values in enumerate(([.1] * 6, [25.], [-.2] * 6, [75.])):
        source._ingest({"stream": i, "position": values, "received_at": timestamp})


def test_ros_feedback_is_assembled_in_arm_order_and_sent_to_adapter(adapter):
    source = Ros2JointInput(adapter.spec, ros_config())
    assert source.read_action() is None
    fill_feedback(source, time.monotonic())
    command = source.read_action()
    assert command.shape == (14,)
    np.testing.assert_allclose(command[:6], np.rad2deg(.1))
    assert command[6] == 25.
    np.testing.assert_allclose(command[7:13], np.rad2deg(-.2))
    assert command[13] == 75.
    adapter.apply(command)
    assert adapter.robots["robot"].target[0, 0] == pytest.approx(.1)
    assert adapter.robots["robot"].target[0, 6] == pytest.approx(.012)
    assert adapter.robots["robot"].target[0, 7] == pytest.approx(-.2)


def test_one_stale_ros_stream_pauses_all_arms_and_fresh_data_resumes(adapter):
    source = Ros2JointInput(adapter.spec, ros_config())
    fill_feedback(source, time.monotonic())
    source._ingest({"stream": 3, "position": [50.], "received_at": time.monotonic() - 1})
    assert source.read_action() is None
    assert source.status == "stale"
    source._ingest({"stream": 3, "position": [50.], "received_at": time.monotonic()})
    assert source.read_action()[13] == 50.
    assert source.status == "active"


def test_ros_missing_input_times_out_and_bad_values_are_rejected(adapter):
    source = Ros2JointInput(adapter.spec, ros_config())
    source._started -= source.startup_timeout + 1
    with pytest.raises(TimeoutError, match="/test/left/arm"):
        source.read_action()
    for values in ([0.] * 7, [float("nan")] * 6):
        with pytest.raises(ValueError, match="invalid JointState"):
            source._ingest({"stream": 0, "position": values, "received_at": time.monotonic()})
    with pytest.raises(ValueError, match="must match"):
        Ros2JointInput(adapter.spec, {"arms": []})


def test_ros_helper_selects_named_joints_without_assuming_message_order():
    path = Path(__file__).resolve().parents[1] / "scripts/ros2_teleop_input.py"
    module_spec = importlib.util.spec_from_file_location("ros2_teleop_input", path)
    helper = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(helper)
    msg = SimpleNamespace(name=["grip", "j2", "j1"], position=[50., .2, .1])
    stream = {"topic": "/joint_states", "count": 2, "names": ["j1", "j2"]}
    assert helper.select_positions(msg, stream) == [.1, .2]
    with pytest.raises(ValueError, match="expected 2"):
        helper.select_positions(msg, {**stream, "names": []})
    with pytest.raises(KeyError):
        helper.select_positions(msg, {**stream, "names": ["j1", "missing"]})


def test_teleop_default_is_keyboard_and_real_robot_override_is_independent():
    assert load_teleop_settings("box_flip")["mode"] == "keyboard"
    assert load_teleop_settings("box_flip", mode="real_robot")["mode"] == "real_robot"
    settings = load_teleop_settings("box_flip")
    assert settings["mode"] == "keyboard"
    assert "station" not in settings["real_robot"]
    with pytest.raises(ValueError, match="real_robot or keyboard"):
        load_teleop_settings("box_flip", mode="unknown")


@pytest.mark.parametrize("name,asset,source", [("piper", "piper_bi", "piperx_can"),
                                               ("Piper-X", "piper_bi", "piperx_can"),
                                               ("LEMO", "lemo_bi", "lemo_ros")])
def test_teleop_model_selects_matching_leaders(name, asset, source):
    settings = load_teleop_settings("box_flip", name, mode="real_robot")
    assert settings["robot_asset_id"] == asset
    station = settings["real_robot"]["station"]
    assert station["robot_asset_id"] == asset and station["input"] == source
    defaults = load_teleop_settings("box_flip", name)
    assert defaults["mode"] == "keyboard"
    assert "station" not in defaults["real_robot"]


def test_teleop_conflicting_station_is_rejected_and_local_remains_selectable():
    with pytest.raises(ValueError, match="匹配"):
        load_teleop_settings("box_flip", "lemo", mode="real_robot", station_name="piperx_leaders")
    assert "station" not in load_teleop_settings("box_flip", "piper", mode="real_robot", station_name="local")["real_robot"]


def test_lemo_encoder_direction_offsets_and_gripper_endpoints():
    path = Path(__file__).resolve().parents[1] / "scripts/lemo_leader_feedback.py"
    spec = importlib.util.spec_from_file_location("lemo_leader_feedback", path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    cfg = {"servo_joint_signs": [1, 1, 1, 1, -1, 1], "servo_joint_offsets_deg_left": [90, 0, 0, 0, 0, 0],
           "follower_joint_signs_left": [1, 1, 1, 1, 1, 1], "feetech": {"enabled": False},
           "gripper_ticks": {"closed": 1800, "open": 2450}}
    ticks = [3072, 2048, 2048, 2048, 3072, 2048, 2450]
    assert reader.decode_leader(ticks, cfg, "left") == ([0, 0, 0, 0, -90, 0], 100)
    assert reader.decode_leader(ticks[:6] + [1800], cfg, "left")[1] == 0
