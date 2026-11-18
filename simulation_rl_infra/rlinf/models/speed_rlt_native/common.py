"""The few things shared with the base policy repo (DIT_Yuqi), copied so that the core imports nothing from it.

No torch here: the simulator side (simboard) and the pace report import this file."""

from __future__ import annotations

ARM = 7  # joints 1-6 + gripper of one arm in the 14-dim session vector (left, then right)
GRIPPERS = (6, 6 + ARM)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def obs_time(obs, t_obs: float | None) -> float | None:
    """The clock of an observation: ``sim_time`` (seconds) when a simulator sends one (speed_rltoken.simboard), so
    the server's model of the board's queue follows the simulation's ticks whatever its real speed; else the arrival
    time the server measured (the real board)."""
    t = obs.get("sim_time") if isinstance(obs, dict) else None
    return float(t) if t is not None else t_obs
