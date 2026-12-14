"""Robot Asset Adapter：机型差异收敛层。

仿真挂载、关节位置 / 差分 IK、夹爪开合都从这里取，任务不再直接 import 某台臂的 ArticulationCfg。
"""

from __future__ import annotations

from typing import Any, Callable

from .types import RobotAssetConfig

_REGISTRY: dict[str, Callable[[], RobotAssetConfig]] = {}
_ARTICULATION: dict[str, Callable[..., Any]] = {}


def _ensure_defaults() -> None:
    if _REGISTRY:
        return
    from . import atom as atom_spec
    from . import openarm as openarm_spec
    from . import piper as piper_spec
    from . import lemo as lemo_spec

    _REGISTRY.update(
        {
            "atom_bi": atom_spec.bimanual_config,
            "openarm_uni": openarm_spec.unimanual_config,
            "openarm_bi": openarm_spec.bimanual_config,
            "piper_uni": piper_spec.unimanual_config,
            "piper_bi": piper_spec.bimanual_config,
            "lemo_bi": lemo_spec.bimanual_config,
        }
    )
    _ARTICULATION.update(
        {
            "atom_bi": atom_spec.bimanual_articulation_cfg,
            "openarm_uni": openarm_spec.unimanual_articulation_cfg,
            "openarm_bi": openarm_spec.bimanual_articulation_cfg,
            "piper_uni": piper_spec.unimanual_articulation_cfg,
            "piper_bi": piper_spec.bimanual_articulation_cfg,
            "lemo_bi": lemo_spec.bimanual_articulation_cfg,
        }
    )


def list_robot_assets() -> list[str]:
    _ensure_defaults()
    return sorted(_REGISTRY.keys())


def get_robot_asset(robot_asset_id: str) -> RobotAssetConfig:
    _ensure_defaults()
    robot_asset_id = resolve_robot_asset_id(robot_asset_id)
    if robot_asset_id not in _REGISTRY:
        raise KeyError(
            f"Unknown robot_asset_id={robot_asset_id!r}. Available: {list_robot_assets()}"
        )
    return _REGISTRY[robot_asset_id]()


def resolve_robot_asset_id(name: str) -> str:
    """接受已注册 asset_id 或机型短名；短名优先选择双臂资产。"""
    _ensure_defaults()
    for candidate in (name, f"{name}_bi", f"{name}_uni"):
        if candidate in _REGISTRY:
            return candidate
    raise KeyError(f"Unknown robot asset {name!r}. Available: {list_robot_assets()}")


def register_robot_asset(
    robot_asset_id: str,
    factory: Callable[[], RobotAssetConfig],
    articulation_factory: Callable[..., Any] | None = None,
) -> None:
    _ensure_defaults()
    _REGISTRY[robot_asset_id] = factory
    if articulation_factory is not None:
        _ARTICULATION[robot_asset_id] = articulation_factory


def get_articulation_cfg(robot_asset_id: str, *, high_pd: bool = True):
    """该机型的 Isaac ArticulationCfg。high_pd 是任务空间 / 关节伺服用的硬 PD。"""
    _ensure_defaults()
    robot_asset_id = resolve_robot_asset_id(robot_asset_id)
    if robot_asset_id not in _ARTICULATION:
        raise KeyError(
            f"No articulation cfg for robot_asset_id={robot_asset_id!r}. Available: {list_robot_assets()}"
        )
    return _detach_init_state(_ARTICULATION[robot_asset_id](high_pd=high_pd))


def _detach_init_state(cfg):
    """浅拷贝开局状态，避免任务改 joint_pos 时写回官方或上一次的共享配置。"""
    cfg = cfg.copy()
    init_state = getattr(cfg, "init_state", None)
    if init_state is not None and hasattr(init_state, "copy"):
        cfg.init_state = init_state.copy()
        joint_pos = getattr(cfg.init_state, "joint_pos", None)
        if isinstance(joint_pos, dict):
            cfg.init_state.joint_pos = dict(joint_pos)
    return cfg


def spawn_robot(
    env_cfg,
    robot_asset_id: str,
    *,
    high_pd: bool = True,
    prim_path: str = "{ENV_REGEX_NS}/Robot",
) -> None:
    """把机型 USD / PD 挂到 env_cfg.scene.robot。任务若要改开局角，在此之后改 init_state。"""
    env_cfg.scene.robot = get_articulation_cfg(robot_asset_id, high_pd=high_pd).replace(prim_path=prim_path)




DEFAULT_PRIMARY_ROBOT = "openarm_uni"
DEFAULT_BIMANUAL_ROBOT = "openarm_bi"
