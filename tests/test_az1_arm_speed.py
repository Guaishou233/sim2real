import math
from types import SimpleNamespace

import pytest

from scripts.eval_az1_box_flip import arm_target_speed_limit_deg_s, arm_target_step_radians, make_env


def test_az1_task_sets_one_degree_per_tick_without_changing_the_gripper(monkeypatch):
    from simulation_rl_infra.envs import usd_task_env

    monkeypatch.setattr(usd_task_env, "UsdTaskEnv", lambda cfg: cfg)
    cfg = make_env(SimpleNamespace(steps=430, device="cuda:0"))
    assert cfg.control_hz == 30
    assert cfg.action_adapter["max_step_radians"] == pytest.approx(math.radians(1))
    assert cfg.action_adapter["gripper_range"] == [0, 100]
    env = SimpleNamespace(cfg=cfg, action_spec=SimpleNamespace(max_step=cfg.action_adapter["max_step_radians"]))
    assert arm_target_speed_limit_deg_s(env) == pytest.approx(30)


def test_az1_arm_speed_respects_a_stricter_layout_and_optional_limits():
    assert arm_target_step_radians(0.005, 30) == 0.005
    assert arm_target_step_radians(None, 30) == pytest.approx(math.radians(1))
    assert arm_target_step_radians(0.15, None) == 0.15
    assert arm_target_step_radians(None, None) is None


@pytest.mark.parametrize("speed", [0, -0.1, float("nan"), float("inf"), True, "30"])
def test_az1_arm_speed_rejects_invalid_values(speed):
    with pytest.raises(ValueError, match="arm_target_speed_deg_s"):
        arm_target_step_radians(0.15, speed)
