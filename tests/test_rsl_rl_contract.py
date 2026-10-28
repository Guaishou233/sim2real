"""RSL-RL 接线检查（不启动 Isaac）。"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_joints():
    path = ROOT / "simulation_rl_infra" / "tasks" / "mdp" / "joints.py"
    spec = importlib.util.spec_from_file_location("simrl_joints", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


match_joint_ids = _load_joints().match_joint_ids

TASKS = ROOT / "simulation_rl_infra" / "tasks"
EXPECTED_RSL = {
    "SimRL-Infra-PickPlace-OpenArm-v0": "PickPlacePPORunnerCfg",
    "SimRL-Infra-PickPlace-OpenArm-Play-v0": "PickPlacePPORunnerCfg",
    "SimRL-Infra-PickPlace-Piper-v0": "PickPlacePPORunnerCfg",
    "SimRL-Infra-PickPlace-Piper-Play-v0": "PickPlacePPORunnerCfg",
    "SimRL-Infra-BimanualBox-OpenArm-v0": "BimanualBoxPPORunnerCfg",
    "SimRL-Infra-BimanualBox-OpenArm-Play-v0": "BimanualBoxPPORunnerCfg",
    "SimRL-Infra-BimanualBox-Piper-v0": "BimanualBoxPPORunnerCfg",
    "SimRL-Infra-BimanualBox-Piper-Play-v0": "BimanualBoxPPORunnerCfg",
    "SimRL-Infra-SoftLift-OpenArm-v0": "SoftLiftPPORunnerCfg",
    "SimRL-Infra-SoftLift-OpenArm-Play-v0": "SoftLiftPPORunnerCfg",
    "SimRL-Infra-SoftLift-Piper-v0": "SoftLiftPPORunnerCfg",
    "SimRL-Infra-SoftLift-Piper-Play-v0": "SoftLiftPPORunnerCfg",
    "SimRL-Infra-NutThread-OpenArm-v0": "NutThreadPPORunnerCfg",
    "SimRL-Infra-NutThread-OpenArm-Play-v0": "NutThreadPPORunnerCfg",
    "SimRL-Infra-NutThread-Piper-v0": "NutThreadPPORunnerCfg",
    "SimRL-Infra-NutThread-Piper-Play-v0": "NutThreadPPORunnerCfg",
}
ENV_CALLS = {
    "pick_place/openarm_env_cfg.py": ('task="pick_place"', 'robot="openarm"'),
    "pick_place/piper_env_cfg.py": ('task="pick_place"', 'robot="piper"'),
    "bimanual_box/openarm_env_cfg.py": ('task="bimanual_box"', 'robot="openarm"'),
    "bimanual_box/piper_env_cfg.py": ('task="bimanual_box"', 'robot="piper"'),
    "soft_lift/openarm_env_cfg.py": ('task="soft_lift"', 'robot="openarm"'),
    "soft_lift/piper_env_cfg.py": ('task="soft_lift"', 'robot="piper"'),
    "nut_thread/openarm_env_cfg.py": ('task="nut_thread"', 'robot="openarm"'),
    "nut_thread/piper_env_cfg.py": ('task="nut_thread"', 'robot="piper"'),
}
# 定义在 Isaac Lab 里、本仓库只调用的函数。
EXTERNAL_SIGNATURES = {
    "last_action": ([], ["action_name"]),
    "root_height_below_minimum": (["minimum_height"], ["asset_cfg"]),
}


def test_match_joint_ids() -> None:
    names = ["openarm_left_finger_joint1", "openarm_right_finger_joint1", "openarm_left_joint1"]
    assert match_joint_ids(names, ["openarm_left_finger_joint.*"]) == [0]
    assert match_joint_ids(names, ["openarm_.*_finger_joint.*"]) == [0, 1]
    try:
        match_joint_ids(names, ["missing_joint"])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_gym_ids_point_at_task_ppo() -> None:
    text = (TASKS / "__init__.py").read_text(encoding="utf-8")
    blocks = text.split("gym.register(")[1:]
    found: dict[str, str] = {}
    for block in blocks:
        if 'id="' not in block:
            continue
        env_id = block.split('id="', 1)[1].split('"', 1)[0]
        if "rsl_rl_cfg_entry_point" not in block:
            continue
        entry = block.split("rsl_rl_cfg_entry_point", 1)[1]
        found[env_id] = entry
    missing = [env_id for env_id in EXPECTED_RSL if env_id not in found]
    assert not missing, missing
    for env_id, cfg_name in EXPECTED_RSL.items():
        assert cfg_name in found[env_id], (env_id, found[env_id])


def test_tasks_inherit_tabletop_base() -> None:
    for rel in ENV_CALLS:
        text = (TASKS / rel).read_text(encoding="utf-8")
        assert "BimanualTabletopEnvCfg" in text, rel
        assert "OpenArmReachEnvCfg" not in text, rel
        assert "reach_openarm_bi_env_cfg" not in text, rel
    bimanual = (TASKS / "common" / "bimanual.py").read_text(encoding="utf-8")
    assert "isaaclab_tasks.manager_based.manipulation.reach" not in bimanual


def test_env_cfgs_install_task_rl() -> None:
    for rel, needles in ENV_CALLS.items():
        text = (TASKS / rel).read_text(encoding="utf-8")
        assert "apply_task_rl(" in text, rel
        for needle in needles:
            assert needle in text, (rel, needle)


def test_ppo_cfg_covers_four_tasks() -> None:
    text = (TASKS / "agents" / "rsl_rl_ppo_cfg.py").read_text(encoding="utf-8")
    for name in (
        "PickPlacePPORunnerCfg",
        "BimanualBoxPPORunnerCfg",
        "SoftLiftPPORunnerCfg",
        "NutThreadPPORunnerCfg",
    ):
        assert f"class {name}" in text
    assert 'obs_groups = {"policy": ["policy"], "critic": ["policy"]}' in text
    assert "learning_rate=1.0e-4" in text
    assert "actor_obs_normalization=False" in text


def _signatures() -> dict[str, tuple[list[str], list[str]]]:
    found = dict(EXTERNAL_SIGNATURES)
    for path in (TASKS / "mdp").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            args = node.args.args
            defaults = node.args.defaults
            n_required = len(args) - len(defaults)
            # 第一个参数是 env，不算进 RewTerm.params。
            required = [arg.arg for arg in args[1:n_required]]
            optional = [arg.arg for arg in args[n_required:]]
            found[node.name] = (required, optional)
    return found


def _dict_keys(node: ast.AST, locals_: dict[str, set[str]]) -> set[str]:
    if isinstance(node, ast.Dict):
        keys = set()
        for key in node.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
        return keys
    if isinstance(node, ast.Name) and node.id in locals_:
        return locals_[node.id]
    raise AssertionError(f"unsupported params node: {ast.dump(node)}")


def test_reward_params_match_function_signatures() -> None:
    signatures = _signatures()
    tree = ast.parse((TASKS / "rl_setup.py").read_text(encoding="utf-8"))
    checked = 0
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        assigned: dict[str, set[str]] = {}
        for stmt in fn.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if isinstance(target, ast.Name):
                    assigned[target.id] = _dict_keys(stmt.value, assigned)
        for stmt in ast.walk(fn):
            if not isinstance(stmt, ast.Call) or not isinstance(stmt.func, ast.Name):
                continue
            if stmt.func.id not in {"RewTerm", "ObsTerm", "DoneTerm"}:
                continue
            func_node = next(kw.value for kw in stmt.keywords if kw.arg == "func")
            assert isinstance(func_node, ast.Attribute)
            name = func_node.attr
            assert name in signatures, name
            required, optional = signatures[name]
            params_kw = next((kw.value for kw in stmt.keywords if kw.arg == "params"), None)
            keys = set() if params_kw is None else _dict_keys(params_kw, assigned)
            missing = [arg for arg in required if arg not in keys]
            unknown = [key for key in keys if key not in required and key not in optional]
            assert not missing and not unknown, (name, missing, unknown, keys)
            checked += 1
    assert checked >= 20
