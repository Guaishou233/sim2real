#!/usr/bin/env python3
"""注册业务环境后启动 RLinf embodied 训练。参数原样交给 Hydra。"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _relax_hydra_version_base() -> None:
    """Hydra 1.4 不再接受 1.2 及更早的 version_base，RLinf 仍传入 1.1。"""
    import hydra.version as hydra_version

    minimum = getattr(hydra_version, "_MIN_SUPPORTED_VERSION_BASE", None)
    parse = getattr(hydra_version, "_parse_version", None)
    current = getattr(hydra_version, "_get_version", None)
    original = getattr(hydra_version, "setbase", None)
    if minimum is None or parse is None or current is None or original is None:
        return
    if getattr(original, "_simrl_relaxed", False):
        return
    floor = parse(minimum)
    unspecified = getattr(hydra_version, "_UNSPECIFIED_", None)

    def setbase(ver):
        if ver is not None and ver is not unspecified:
            try:
                if parse(current(str(ver))) < floor:
                    ver = None
            except (TypeError, ValueError):
                ver = None
        return original(ver)

    setbase._simrl_relaxed = True  # type: ignore[attr-defined]
    hydra_version.setbase = setbase


def _split_hydra_args(argv: list[str]) -> tuple[Path, str, list[str]]:
    config_path = None
    config_name = None
    overrides: list[str] = []
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--dry-run":
            index += 1
            continue
        if item == "--config-path":
            config_path = Path(argv[index + 1])
            index += 2
            continue
        if item.startswith("--config-path="):
            config_path = Path(item.split("=", 1)[1])
            index += 1
            continue
        if item == "--config-name":
            config_name = argv[index + 1]
            index += 2
            continue
        if item.startswith("--config-name="):
            config_name = item.split("=", 1)[1]
            index += 1
            continue
        overrides.append(item)
        index += 1
    if config_path is None or config_name is None:
        raise RuntimeError("dry-run 需要 --config-path 和 --config-name")
    return config_path, config_name, overrides


def dry_run(argv: list[str]) -> None:
    """拼好 Hydra 配置，构建策略，并走一次 PPO loss。不启动 Ray 或 Isaac。"""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf, open_dict
    from rlinf.config import EMBODIED_MODEL, SupportedModel
    from rlinf.models import get_model

    from simulation_rl_infra.physics_select import describe_physics_choice
    from simulation_rl_infra.rlinf.models.policy import exercise_ppo

    config_path, config_name, overrides = _split_hydra_args(argv)
    _relax_hydra_version_base()
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_path)):
        cfg = compose(config_name=config_name, overrides=overrides)
    model_type = str(cfg.actor.model.model_type)
    if SupportedModel(model_type) not in EMBODIED_MODEL:
        raise RuntimeError(f"{model_type} 没有注册进 RLinf embodied 模型")
    steps = int(cfg.env.train.max_steps_per_rollout_epoch)
    chunks = int(cfg.actor.model.num_action_chunks)
    if steps % chunks != 0:
        raise RuntimeError(f"max_steps_per_rollout_epoch={steps} 不能被 num_action_chunks={chunks} 整除")
    decisions = steps // chunks
    rollout = int(cfg.env.train.total_num_envs) * decisions
    if rollout % int(cfg.actor.global_batch_size) != 0:
        raise RuntimeError(
            f"rollout 样本数 {rollout} 不能被 global_batch_size={cfg.actor.global_batch_size} 整除"
        )

    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.actor.model, resolve=True))
    with open_dict(model_cfg):
        model_cfg.load_to_device = False
    model = get_model(model_cfg)
    loss = exercise_ppo(
        model,
        logprob_type=str(cfg.algorithm.logprob_type),
        reward_type=str(cfg.algorithm.reward_type),
        action_dim=int(cfg.actor.model.action_dim),
    )
    cameras = bool(cfg.env.train.get("enable_cameras", True))
    kind = getattr(model, "kind", model_type)
    train_physics = describe_physics_choice(cfg.env.train)
    eval_physics = describe_physics_choice(cfg.env.eval)
    print(
        f"[rlinf] dry-run ok model={model_type} kind={kind} "
        f"env={cfg.env.train.init_params.id} cameras={cameras} "
        f"steps={steps} chunk={chunks} loss={loss:.6f} "
        f"train_physics=({train_physics}) eval_physics=({eval_physics})"
    )


def main() -> None:
    root = Path(os.environ["SIMRL_ROOT"])
    rlinf = Path(os.environ["RLINF_DIR"])
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(rlinf))
    os.environ.setdefault("RLINF_EXT_MODULE", "simulation_rl_infra.rlinf.extension")

    _relax_hydra_version_base()
    from simulation_rl_infra.rlinf.extension import REGISTER_SIM_RL_INFRA_ENVS, register

    registered = register()
    missing = [env_id for env_id in REGISTER_SIM_RL_INFRA_ENVS if env_id not in registered]
    if missing:
        raise RuntimeError(f"business env was not registered into RLinf: {', '.join(missing)}")

    if "--dry-run" in sys.argv:
        dry_run(sys.argv[1:])
        return

    # Compose once before starting workers, so absent custom-model assets fail locally.
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_path, config_name, overrides = _split_hydra_args(sys.argv[1:])
    if config_name == "simrl_ppo_speed_rlt" and not any(arg.startswith("--") for arg in overrides):
        with initialize_config_dir(config_dir=str(config_path)):
            cfg = compose(config_name=config_name, overrides=overrides)
        from simulation_rl_infra.rlinf.models.speed_features import validate_feature_config
        from simulation_rl_infra.rlinf.models.speed_ppo import SpeedRltPPOPolicy
        if cfg.algorithm.logprob_type != "chunk_level" or cfg.algorithm.reward_type != "chunk_level":
            raise ValueError("Original Speed Actor PPO requires chunk-level likelihood and rewards")
        action = cfg.joint_action
        if action.mode != "absolute" or action.units != "degrees" or list(action.gripper_range) != [0, 100]:
            raise ValueError("Original Speed Actor uses absolute degrees and 0..100 gripper openings")
        # Validate native network dimensions/checkpoint format before starting distributed workers.
        SpeedRltPPOPolicy(OmegaConf.to_container(cfg.actor.model, resolve=True))
        validate_feature_config(OmegaConf.to_container(cfg.actor.model.features, resolve=True))

    train_py = rlinf / "examples" / "embodiment" / "train_embodied_agent.py"
    if not train_py.is_file():
        raise FileNotFoundError(f"RLinf train entry not found: {train_py}")
    sys.argv = [str(train_py), *sys.argv[1:]]
    spec = importlib.util.spec_from_file_location("train_embodied_agent", train_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {train_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
