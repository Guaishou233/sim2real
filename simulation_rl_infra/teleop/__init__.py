"""Teleoperation input sources; all output the configured joint-target action."""

from .keyboard import JointKeyboardController
from .ros2 import Ros2JointInput


def load_teleop_settings(task: str, robot: str | None = None, *, mode: str | None = None,
                        station_name: str | None = None) -> dict:
    from copy import deepcopy
    from simulation_rl_infra.envs.scene import load_task_config

    from simulation_rl_infra.robots import resolve_robot_asset_id

    task_config = load_task_config(task, robot)
    settings = deepcopy(task_config.get("teleop") or {})
    if not isinstance(settings, dict):
        raise ValueError("teleop must be a configuration mapping")
    settings["mode"] = mode or settings.get("mode", "real_robot")
    if settings["mode"] not in {"real_robot", "keyboard"}:
        raise ValueError("teleop.mode must be real_robot or keyboard")
    stations = settings.get("stations", {})
    if station_name and station_name != "local" and station_name not in stations:
        raise ValueError(f"未知遥操工作站 {station_name!r}")
    requested = robot or (stations.get(station_name) or {}).get("robot_asset_id") or task_config["robot"]["asset_id"]
    requested = requested.strip().lower()
    aliases = {alias: station["robot_asset_id"] for station in stations.values()
               for alias in station.get("aliases", [])}
    asset_id = resolve_robot_asset_id(aliases.get(requested, requested))
    settings["robot_asset_id"] = asset_id
    if settings["mode"] == "real_robot" and stations and station_name != "local":
        matches = [s for name, s in stations.items() if s["robot_asset_id"] == asset_id
                   and (not station_name or name == station_name)]
        if len(matches) != 1:
            raise ValueError(f"{asset_id} 需要一台匹配的主臂工作站；请检查 teleop.stations")
        settings["real_robot"]["station"] = matches[0]
    return settings


__all__ = ["JointKeyboardController", "Ros2JointInput", "load_teleop_settings"]
