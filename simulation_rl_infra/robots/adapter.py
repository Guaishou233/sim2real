"""Robot Asset Adapter：机型差异收敛层。"""

from __future__ import annotations

from typing import Callable

from .types import RobotAssetConfig

_REGISTRY: dict[str, Callable[[], RobotAssetConfig]] = {}


def _ensure_defaults() -> None:
    if _REGISTRY:
        return
    from . import openarm as openarm_spec
    from . import piper as piper_spec

    _REGISTRY.update(
        {
            "openarm_uni": openarm_spec.unimanual_config,
            "openarm_bi": openarm_spec.bimanual_config,
            "piper_uni": piper_spec.unimanual_config,
            "piper_bi": piper_spec.bimanual_config,
        }
    )


def list_robot_assets() -> list[str]:
    _ensure_defaults()
    return sorted(_REGISTRY.keys())


def get_robot_asset(robot_asset_id: str) -> RobotAssetConfig:
    _ensure_defaults()
    if robot_asset_id not in _REGISTRY:
        raise KeyError(
            f"Unknown robot_asset_id={robot_asset_id!r}. Available: {list_robot_assets()}"
        )
    return _REGISTRY[robot_asset_id]()


def register_robot_asset(robot_asset_id: str, factory: Callable[[], RobotAssetConfig]) -> None:
    _ensure_defaults()
    _REGISTRY[robot_asset_id] = factory


# 一期默认主用机型：OpenArm（Isaac Lab 内置资产可直接跑通）
DEFAULT_PRIMARY_ROBOT = "openarm_uni"
DEFAULT_BIMANUAL_ROBOT = "openarm_bi"
