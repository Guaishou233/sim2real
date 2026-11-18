"""三条环境构建线路彼此独立。不启动仿真。"""

from __future__ import annotations

import inspect
from pathlib import Path

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg, make_rl_env, make_scripted_env, make_teleop_env
from simulation_rl_infra.envs.usd_task_env import task_cfg_from_rl
from simulation_rl_infra.tasks.box_flip.env_cfg import PiperBoxFlipEnvCfg
from simulation_rl_infra.tasks.registry import ROBOTS, TASKS

ROOT = Path(__file__).resolve().parents[1]


def test_interaction_cfgs_open_conveyor_belt() -> None:
    assert TASKS == ("box_flip",)
    assert ROBOTS == ("piper",)
    teleop = build_teleop_cfg("box_flip", "piper")
    scripted = build_scripted_cfg("box_flip", "piper")
    assert teleop.line == "teleop"
    assert scripted.line == "scripted"
    assert teleop.usd_path.endswith("ConveyorBelt.usd")
    assert scripted.usd_path == teleop.usd_path
    assert "ConveyorBeltdemo.usd" not in teleop.usd_path
    assert teleop.robot_prim_path == ""
    assert scripted.robot_prim_path == ""
    assert "UsdTeleopEnv" in teleop.class_type
    assert scripted.class_type.endswith("UsdTaskEnv")
    assert "rewards" not in teleop.__dataclass_fields__
    assert "rewards" not in scripted.__dataclass_fields__
    assert "terminations" not in scripted.__dataclass_fields__
    assert scripted.task_name == "box_flip"
    assert scripted.robot_asset_id == "lemo_bi"


def test_rl_cfg_reads_the_conveyor_scene() -> None:
    cfg = PiperBoxFlipEnvCfg()
    entered = task_cfg_from_rl(cfg)
    assert entered.line == "rl"
    assert entered.task_name == "box_flip"
    assert entered.usd_path.endswith("ConveyorBelt.usd")
    assert entered.robot_prim_path == ""


def test_builders_reject_the_wrong_line() -> None:
    teleop = build_teleop_cfg("box_flip", "piper")
    scripted = build_scripted_cfg("box_flip", "piper")
    try:
        make_rl_env("SimRL-Infra-BoxFlip-Piper-v0", teleop)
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


def test_runtime_scene_comes_from_the_task_usd() -> None:
    from simulation_rl_infra.envs.build import build_scripted_cfg as scripted_builder
    from simulation_rl_infra.envs.build import make_rl_env as rl_builder

    scripted_source = inspect.getsource(scripted_builder)
    rl_source = inspect.getsource(rl_builder)
    assert "resolve_task_scene" in scripted_source
    assert "install_task_scene" not in scripted_source
    assert "resolve_task_scene" in inspect.getsource(task_cfg_from_rl)
    assert "gym.make" not in rl_source
    assert "UsdTaskEnv" in rl_source


def test_entry_scripts_use_their_own_builders() -> None:
    teleop = (ROOT / "scripts" / "teleop_demo.py").read_text(encoding="utf-8")
    train = (ROOT / "scripts" / "train_rlinf.sh").read_text(encoding="utf-8")
    rlinf = (ROOT / "simulation_rl_infra" / "rlinf" / "tasks" / "base.py").read_text(encoding="utf-8")
    assert "load_cfg_from_registry" not in teleop
    assert "gym.make" not in teleop
    assert "build_teleop_cfg" in teleop
    assert "build_scripted_cfg" in teleop
    assert "make_teleop_env" in teleop
    assert "make_scripted_env" in teleop
    assert "ConveyorBelt.usd" in teleop
    assert "box_flip" in train
    assert "pick_place" not in train
    assert "--viz" in train
    assert "env.train.show_viewport=true" in train
    assert "show_viewport" in rlinf
    assert 'visualizer = ["kit"]' in rlinf
    assert "load_rl_cfg" in rlinf and "make_rl_env" in rlinf
    assert "gym.make" not in rlinf
