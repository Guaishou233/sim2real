"""训练环境回合长度与脚本演示相位上限一致。"""

from __future__ import annotations

from pathlib import Path

from simulation_rl_infra.policy.horizon import (
    scripted_horizon_steps,
    training_episode_steps,
)

_ROOT = Path(__file__).resolve().parents[1] / "simulation_rl_infra" / "rlinf" / "configs" / "env"
_FILES = {
    ("pick_place", "openarm"): "pick_place.yaml",
    ("pick_place", "piper"): "pick_place_piper.yaml",
    ("bimanual_box", "openarm"): "bimanual_box.yaml",
    ("bimanual_box", "piper"): "bimanual_box_piper.yaml",
    ("soft_lift", "openarm"): "soft_lift.yaml",
    ("soft_lift", "piper"): "soft_lift_piper.yaml",
    ("nut_thread", "openarm"): "nut_thread.yaml",
    ("nut_thread", "piper"): "nut_thread_piper.yaml",
}
_WRIST = {"openarm": "openarm_right_hand", "piper": "left_link6"}
_IDS = {
    ("pick_place", "openarm"): "SimRL-Infra-PickPlace-OpenArm-v0",
    ("pick_place", "piper"): "SimRL-Infra-PickPlace-Piper-v0",
    ("bimanual_box", "openarm"): "SimRL-Infra-BimanualBox-OpenArm-v0",
    ("bimanual_box", "piper"): "SimRL-Infra-BimanualBox-Piper-v0",
    ("soft_lift", "openarm"): "SimRL-Infra-SoftLift-OpenArm-v0",
    ("soft_lift", "piper"): "SimRL-Infra-SoftLift-Piper-v0",
    ("nut_thread", "openarm"): "SimRL-Infra-NutThread-OpenArm-v0",
    ("nut_thread", "piper"): "SimRL-Infra-NutThread-Piper-v0",
}


def _field(text: str, key: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{key}:"):
            value = stripped.split(":", 1)[1].strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            return value
    raise AssertionError(key)


def test_training_env_matches_scripted_horizon() -> None:
    for (task, robot), name in _FILES.items():
        text = (_ROOT / name).read_text()
        steps = training_episode_steps(task, robot)
        assert steps % 16 == 0
        assert steps >= scripted_horizon_steps(task, robot)
        assert _field(text, "max_episode_steps") == str(steps)
        assert _field(text, "max_steps_per_rollout_epoch") == str(steps)
        assert _field(text, "enable_cameras") == "true"
        assert _field(text, "robot") == robot
        assert _field(text, "id") == _IDS[(task, robot)]
        assert _field(text, "parent") == _WRIST[robot]
        assert _field(text, "total_num_envs") == _field(text, "num_envs")
