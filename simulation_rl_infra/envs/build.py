"""三条环境构建线路。

- ``load_rl_cfg`` / ``make_rl_env``：翻箱环境，含奖励。
- ``build_scripted_cfg`` / ``make_scripted_env``：同一份配置，策略脚本线路。
- ``build_teleop_cfg`` / ``make_teleop_env``：同一份配置，遥操线路。

三条线路都从 ``rlinf/configs/env/<task>_<robot>.yaml`` 读取场景 USD、物理和机器人，
再走 Isaac Lab 标准链路（``SimulationContext`` + ``InteractiveScene``）。场景物理由
``physics_cfg`` 按 USD 对齐；机器人由 Asset Adapter 挂到 ``InteractiveScene``。
不要把一条线路的配置交给另一条，也不要在配置里另摆物体。
"""

from __future__ import annotations

from typing import Any

from simulation_rl_infra.envs.scene import resolve_task_scene
from simulation_rl_infra.envs.scene.cameras import load_robot_camera_profile
from simulation_rl_infra.envs.usd_task_env import UsdTaskCfg
from simulation_rl_infra.envs.usd_teleop_env import UsdTeleopCfg

_INSTRUCTION = "Flip the parcels on the conveyor."


def load_rl_cfg(env_id: str, *, device: str | None = None, num_envs: int | None = None):
    """从 Gym 注册表取出 RL 环境配置。调用前需先 ``register_tasks``。

    场景 USD 只有一份，多环境是它的克隆；``num_envs`` / ``device`` 显式覆盖时
    以参数为准。
    """
    from isaaclab_tasks.utils import load_cfg_from_registry

    cfg = load_cfg_from_registry(env_id, "env_cfg_entry_point")
    if num_envs is not None:
        count = max(1, int(num_envs))
        cfg.num_envs = count
        scene = getattr(cfg, "scene", None)
        if scene is not None and hasattr(scene, "num_envs"):
            scene.num_envs = count
    if device is not None:
        cfg.device = device
    return cfg


def make_rl_env(env_id: str, cfg: Any, **kwargs):
    """用 RL 配置构造翻箱环境。"""
    del env_id
    line = getattr(cfg, "line", "")
    if line in {"teleop", "scripted"}:
        raise TypeError(f"RL 线路不能使用 {line} 配置 {type(cfg).__name__}")
    from simulation_rl_infra.envs.usd_task_env import UsdTaskEnv

    return UsdTaskEnv(cfg, **kwargs)


def build_scripted_cfg(task: str, robot: str | None = None, usd_path: str | None = None) -> UsdTaskCfg:
    """策略脚本：读取任务配置里的场景 USD 和机器人。没有并行环境和桌面重搭。"""
    spec = resolve_task_scene(task, robot, usd_path)
    return UsdTaskCfg(
        usd_path=spec.usd_path,
        robot_prim_path=spec.robot_prim_path,
        task_name=task,
        robot_asset_id=(spec.robot_spawn.asset_id if spec.robot_spawn else ""),
        line="scripted",
        scene_asset_name=spec.asset_name,
        robot=spec.robot,
        robot_spawn=spec.robot_spawn,
        robot_spawns=spec.robot_spawns,
        physics_backend=spec.physics.backend,
        physics_parser=spec.physics.parser,
        control_hz=spec.control_hz,
        device=spec.physics.device,
        cameras=load_robot_camera_profile(spec.robot_spawns),
        num_envs=1,
        default_instruction=spec.instruction or _INSTRUCTION,
    )


def make_scripted_env(cfg: UsdTaskCfg, *, seed: int | None = None, render_mode: str | None = None):
    _require_line(cfg, "scripted")
    if seed is not None:
        cfg.seed = int(seed)
    from simulation_rl_infra.envs.usd_task_env import UsdTaskEnv

    return UsdTaskEnv(cfg, render_mode=render_mode, seed=seed)


def build_teleop_cfg(task: str, robot: str | None = None, usd_path: str | None = None) -> UsdTeleopCfg:
    """遥操：读取与 RL / 脚本相同的任务配置。"""
    spec = resolve_task_scene(task, robot, usd_path)
    return UsdTeleopCfg(
        usd_path=spec.usd_path,
        robot_prim_path=spec.robot_prim_path,
        robot=spec.robot,
        robot_spawn=spec.robot_spawn,
        robot_spawns=spec.robot_spawns,
        physics_backend=spec.physics.backend,
        physics_parser=spec.physics.parser,
        control_hz=spec.control_hz,
        device=spec.physics.device,
        cameras=load_robot_camera_profile(spec.robot_spawns),
        num_envs=1,
        task_name=task,
        robot_asset_id=(spec.robot_spawn.asset_id if spec.robot_spawn else ""),
        default_instruction=spec.instruction or _INSTRUCTION,
        scene_asset_name=spec.asset_name,
    )


def make_teleop_env(cfg: UsdTeleopCfg, *, seed: int | None = None):
    _require_line(cfg, "teleop")
    if not getattr(cfg, "usd_path", ""):
        raise TypeError("遥操配置必须带场景 USD 路径，不能用桌面配置重搭场景")
    if seed is not None:
        cfg.seed = int(seed)
    from simulation_rl_infra.envs.usd_teleop_env import UsdTeleopEnv

    return UsdTeleopEnv(cfg, seed=seed)


def _require_line(cfg, line: str) -> None:
    actual = getattr(cfg, "line", "")
    if actual != line:
        raise TypeError(f"需要 {line} 环境配置，收到 {type(cfg).__name__} line={actual!r}")
    fields = getattr(cfg, "__dataclass_fields__", {})
    banned = [name for name in ("rewards", "terminations", "episode_length_s") if name in fields]
    if banned:
        raise TypeError(f"{line} 配置不能带 {', '.join(banned)}")
