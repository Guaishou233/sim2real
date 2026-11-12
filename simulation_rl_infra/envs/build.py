"""三条环境构建线路。

- ``load_rl_cfg`` / ``make_rl_env``：Gym 注册的 ``ManagerBasedRLEnv``，含奖励和终止。
- ``build_scripted_cfg`` / ``make_scripted_env``：``ManagerBasedScriptedEnv``，按配置安装场景。
- ``build_teleop_cfg`` / ``make_teleop_env``：直接打开场景 USD，不再按配置重搭场景。

已写好的场景 USD 由 ``resolve_scenes`` 读取，并按 Isaac Sim 里点 Play 的方式播放。
脚本演示复用场景安装和策略观测，不实例化 RL 配置。
"""

from __future__ import annotations

from typing import Any

from simulation_rl_infra.envs.interaction_cfg import ScriptedTabletopEnvCfg
from simulation_rl_infra.envs.resolve_scenes import resolve_scene_usd
from simulation_rl_infra.envs.usd_teleop_env import UsdTeleopCfg
from simulation_rl_infra.tasks.rl_setup import apply_task_observations
from simulation_rl_infra.tasks.scene_install import install_task_scene


def load_rl_cfg(env_id: str, *, device: str | None = None, num_envs: int | None = None):
    """从 Gym 注册表取出 RL 环境配置。调用前需先 ``register_tasks``。"""
    if device is not None or num_envs is not None:
        from isaaclab_tasks.utils import parse_env_cfg

        return parse_env_cfg(env_id, device=device, num_envs=num_envs)
    from isaaclab_tasks.utils import load_cfg_from_registry

    return load_cfg_from_registry(env_id, "env_cfg_entry_point")


def make_rl_env(env_id: str, cfg: Any, **kwargs):
    """用 RL 配置构造已注册的 Gym 环境，并返回去掉包装后的环境。"""
    line = getattr(cfg, "line", "")
    if line in {"teleop", "scripted"}:
        raise TypeError(f"{env_id} 属于 RL 线路，不能使用 {line} 配置 {type(cfg).__name__}")
    import gymnasium as gym

    return gym.make(env_id, cfg=cfg, **kwargs).unwrapped


def build_scripted_cfg(task: str, robot: str) -> ScriptedTabletopEnvCfg:
    """脚本演示：单环境、固定控制频率、与训练相同的 policy 观测，没有奖励和终止。"""
    cfg = ScriptedTabletopEnvCfg()
    _install_interaction(cfg, task, robot)
    return cfg


def make_scripted_env(cfg: ScriptedTabletopEnvCfg, *, seed: int | None = None, render_mode: str | None = None):
    _require_line(cfg, "scripted")
    if seed is not None:
        cfg.seed = int(seed)
    from simulation_rl_infra.envs.scripted_env import ManagerBasedScriptedEnv

    return ManagerBasedScriptedEnv(cfg, render_mode=render_mode)


def build_teleop_cfg(task: str, robot: str, usd_path: str | None = None) -> UsdTeleopCfg:
    """遥操：打开场景 USD。``task`` / ``robot`` 不参与搭场景。"""
    del task, robot
    path = resolve_scene_usd(usd_path)
    return UsdTeleopCfg(usd_path=str(path))


def make_teleop_env(cfg: UsdTeleopCfg, *, seed: int | None = None):
    _require_line(cfg, "teleop")
    if not getattr(cfg, "usd_path", ""):
        raise TypeError("遥操配置必须带场景 USD 路径，不能用桌面配置重搭场景")
    if seed is not None:
        cfg.seed = int(seed)
    from simulation_rl_infra.envs.usd_teleop_env import UsdTeleopEnv

    return UsdTeleopEnv(cfg, seed=seed)


def _install_interaction(cfg, task: str, robot: str) -> None:
    install_task_scene(cfg, task, robot)
    cfg.scene.num_envs = 1
    apply_task_observations(cfg, task=task, robot=robot)
    if cfg.task_name != task or not str(cfg.robot_asset_id).startswith(robot):
        raise RuntimeError(
            f"场景安装后的任务标识是 {cfg.task_name}/{cfg.robot_asset_id}，请求的是 {task}/{robot}"
        )


def _require_line(cfg, line: str) -> None:
    actual = getattr(cfg, "line", "")
    if actual != line:
        raise TypeError(f"需要 {line} 环境配置，收到 {type(cfg).__name__} line={actual!r}")
    fields = getattr(cfg, "__dataclass_fields__", {})
    banned = [name for name in ("rewards", "terminations", "episode_length_s") if name in fields]
    if banned:
        raise TypeError(f"{line} 配置不能带 {', '.join(banned)}")
