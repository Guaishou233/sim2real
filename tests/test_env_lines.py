"""三条环境构建线路彼此独立。不启动仿真。"""

from __future__ import annotations

from pathlib import Path

from isaaclab.envs import ManagerBasedRLEnvCfg

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg, make_rl_env, make_scripted_env, make_teleop_env
from simulation_rl_infra.tasks.pick_place.openarm_env_cfg import OpenArmPickPlaceEnvCfg
from simulation_rl_infra.tasks.registry import ROBOTS, TASKS

ROOT = Path(__file__).resolve().parents[1]


def test_interaction_cfgs_are_not_rl_envs() -> None:
    for task in TASKS:
        for robot in ROBOTS:
            teleop = build_teleop_cfg(task, robot)
            scripted = build_scripted_cfg(task, robot)
            for cfg, line, class_name in (
                (teleop, "teleop", "ManagerBasedTeleEnv"),
                (scripted, "scripted", "ManagerBasedScriptedEnv"),
            ):
                assert cfg.line == line
                assert class_name in str(cfg.class_type)
                assert cfg.scene.num_envs == 1
                assert not isinstance(cfg, ManagerBasedRLEnvCfg)
                fields = cfg.__dataclass_fields__
                assert "rewards" not in fields
                assert "terminations" not in fields
                assert "episode_length_s" not in fields
                assert cfg.observations.policy.object_position is not None
                assert cfg.task_name == task
                assert cfg.robot_asset_id.startswith(robot)
            assert teleop.observations.policy.enable_corruption is False
            assert scripted.observations.policy.enable_corruption is True


def test_rl_cfg_keeps_rewards_and_parallel_envs() -> None:
    cfg = OpenArmPickPlaceEnvCfg()
    assert isinstance(cfg, ManagerBasedRLEnvCfg)
    assert cfg.scene.num_envs == 64
    assert cfg.episode_length_s == 20.0
    assert cfg.terminations.success is not None
    assert cfg.rewards.success_bonus is not None
    assert not hasattr(cfg, "line") or getattr(cfg, "line", "") not in {"teleop", "scripted"}


def test_builders_reject_the_wrong_line() -> None:
    teleop = build_teleop_cfg("pick_place", "piper")
    scripted = build_scripted_cfg("soft_lift", "openarm")
    try:
        make_rl_env("SimRL-Infra-PickPlace-Piper-v0", teleop)
        raise AssertionError("RL 线路接受了遥操配置")
    except TypeError:
        pass
    try:
        make_teleop_env(scripted)
        raise AssertionError("遥操线路接受了脚本配置")
    except TypeError:
        pass
    try:
        make_scripted_env(teleop)
        raise AssertionError("脚本线路接受了遥操配置")
    except TypeError:
        pass


def test_entry_scripts_use_their_own_builders() -> None:
    teleop = (ROOT / "scripts" / "teleop_demo.py").read_text(encoding="utf-8")
    record = (ROOT / "scripts" / "record_one_video.py").read_text(encoding="utf-8")
    play = (ROOT / "scripts" / "play_bc.py").read_text(encoding="utf-8")
    rlinf = (ROOT / "simulation_rl_infra" / "rlinf" / "tasks" / "base.py").read_text(encoding="utf-8")
    assert "load_cfg_from_registry" not in teleop
    assert "gym.make" not in teleop
    assert "build_teleop_cfg" in teleop
    assert "build_scripted_cfg" in teleop
    assert "make_teleop_env" in teleop
    assert "make_scripted_env" in teleop
    assert "build_scripted_cfg" in record
    assert "make_scripted_env" in record
    assert "load_rl_cfg" in play and "make_rl_env" in play
    assert "load_rl_cfg" in rlinf and "make_rl_env" in rlinf
    assert "gym.make" not in rlinf
