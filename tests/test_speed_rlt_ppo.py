"""Joint calibration, simulation rewards and real RLinf PPO loss contracts."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
from simulation_rl_infra.envs.scene import resolve_task_scene
from simulation_rl_infra.robots.action_adapter import JointActionSpec
from simulation_rl_infra.rlinf.models.speed_ppo import SpeedRltPPOPolicy
from simulation_rl_infra.rlinf.tasks.box_flip import SimRLInfraBoxFlipEnv
from simulation_rl_infra.tasks.box_flip.reward import FlipRewardTracker
from simulation_rl_infra.tasks.box_flip.score import BoxPose

CONFIG = Path(__file__).resolve().parents[1] / "simulation_rl_infra/rlinf/configs"


class Robot:
    def __init__(self, bimanual=False):
        self.joint_names = ([f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)]
                            if bimanual else [f"joint{i}" for i in range(1, 9)])
        count = len(self.joint_names)
        self.data = SimpleNamespace(
            default_joint_pos=torch.zeros(2, count), joint_pos=torch.zeros(2, count),
            soft_joint_pos_limits=torch.tensor([-2.0, 2.0]).repeat(2, count, 1),
        )

    def set_joint_position_target(self, q, env_ids=None):
        if env_ids is None:
            self.target = q.clone()
        else:
            self.target[env_ids] = q


@pytest.mark.parametrize("layout,dim", [("dual", 14), ("single", 7)])
def test_action_roundtrip_and_partial_reset(layout, dim):
    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG / f"action/{layout}_joint.yaml"))
    cfg["max_step_radians"] = None
    cfg["arms"][0]["signs"] = [-1, 1, 1, 1, 1, 1]
    cfg["arms"][0]["offsets_radians"] = [0.2, 0, 0, 0, 0, 0]
    spawns = resolve_task_scene("box_flip", robot_asset_id="piper_bi").robot_spawns
    spec = JointActionSpec(cfg, spawns)
    # Trajectory metadata must reconstruct identical calibrated joint semantics.
    spec = JointActionSpec(spec.to_config(), spawns)
    robots = {"robot": Robot(bimanual=True)}
    first = robots["robot"]
    adapter = spec.bind(robots)
    action = torch.full((2, dim), 30.0)
    action[:, spec.gripper_indices] = 25.0
    adapter.apply(action)
    assert first.target[0, 0] == pytest.approx(-np.pi / 6 + 0.2)
    assert first.target[0, 6] == pytest.approx(0.01)
    assert first.target[0, 7] == pytest.approx(-0.01)
    for robot in robots.values():
        if hasattr(robot, "target"):
            robot.data.joint_pos = robot.target.clone()
    assert torch.allclose(adapter.observe(), action, atol=1e-5)
    previous = first.target.clone()
    adapter.reset([1])
    assert torch.equal(first.target[0], previous[0])
    assert not first.target[1].any()
    with pytest.raises(ValueError, match="finite actions"):
        adapter.apply(torch.full((2, dim), float("nan")))


def test_default_speed_config_binds_actions_and_cameras_to_the_scene_robot():
    train = OmegaConf.load(CONFIG / "train/simrl_ppo_speed_rlt.yaml")
    assert {"action@joint_action": "dual_joint"} in train.defaults
    assert {"cameras@camera_observations": "speed_three_rgb"} in train.defaults
    spawns = resolve_task_scene("box_flip").robot_spawns
    action = OmegaConf.to_container(OmegaConf.load(CONFIG / "action/dual_joint.yaml"))
    spec = JointActionSpec(action, spawns)
    assert spec.action_dim == 14
    assert all(arm.robot == "robot" for arm in spec.arms)
    assert spawns[0].asset_id == "lemo_bi"
    assert spec.arms[0].joints[0] == "L_arm_joint1"
    assert spec.arms[1].joints[0] == "R_arm_joint1"
    assert spec.arms[0].gripper == (("L_gripper_finger_left_joint", 0.0, 0.048),)
    assert spec.arms[1].gripper == (("R_gripper_finger_left_joint", 0.0, 0.048),)
    cameras = OmegaConf.load(CONFIG / "cameras/speed_three_rgb.yaml")
    for camera in cameras.values():
        if camera.get("robot"):
            assert camera.robot == spawns[0].name
    assert cameras.head_rgb.asset_camera == "head"
    assert cameras.left_wrist_rgb.asset_camera == "left_wrist"
    assert cameras.right_wrist_rgb.asset_camera == "right_wrist"


@pytest.mark.parametrize("build_cfg", [build_scripted_cfg, build_teleop_cfg])
def test_interactive_builders_share_the_visual_rl_camera_profile(build_cfg):
    expected = OmegaConf.to_container(OmegaConf.load(CONFIG / "cameras/speed_three_rgb.yaml"))
    assert build_cfg("box_flip", "lemo").cameras == expected
    assert build_cfg("box_flip", "piper_bi").cameras == {}


def test_two_arms_on_one_articulation():
    spawn = SimpleNamespace(name="robot", asset_id="piper_bi")
    cfg = {"arms": [{"robot": "robot", "asset_side": side} for side in ("left", "right")]}
    spec = JointActionSpec(cfg, [spawn])
    robot = Robot()
    robot.joint_names = [f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)]
    robot.data.default_joint_pos = torch.zeros(2, 16)
    robot.data.soft_joint_pos_limits = torch.tensor([-2., 2.]).repeat(2, 16, 1)
    adapter = spec.bind({"robot": robot})
    action = torch.zeros(2, 14)
    action[:, 0], action[:, 7], action[:, 13] = 10, -20, 100
    adapter.apply(action)
    assert robot.target[0, 0] == pytest.approx(np.deg2rad(10))
    assert robot.target[0, 8] == pytest.approx(np.deg2rad(-20))
    assert robot.target[0, 14] == pytest.approx(.04)


def pose(flipped=False, z=.84, y=0):
    return (BoxPose("box", (0, y, z), (0., 1., 0., 0.) if flipped else (1., 0., 0., 0.)),)


def test_sim_reward_success_stability_and_no_repeat_bonus():
    tracker = FlipRewardTracker(1, {"target_up_z": -.8, "stable_steps": 2, "max_linear_speed": .35})
    tracker.reset([pose()])
    reward, term, _, info = tracker.step([pose(True)], 1 / 30)
    assert reward[0] > 0 and not term[0] and not info["success"][0]
    assert not tracker.step([pose(True, y=.25 / 30)], 1 / 30)[1][0]
    reward, term, trunc, info = tracker.step([pose(True, y=.5 / 30)], 1 / 30)
    assert reward == [4.] and term == [True] and trunc == [False] and info["success"] == [True]
    assert tracker.step([pose(True)], 1 / 30)[0] == [0.]


def test_failure_wins_over_flip_and_timeout_is_truncation():
    tracker = FlipRewardTracker(2, {"max_episode_steps": 2, "stable_steps": 1})
    tracker.reset([pose(), pose()])
    reward, term, trunc, info = tracker.step([pose(True, z=.1), pose()], 1 / 30)
    assert reward == [-3., 0.] and term == [True, False] and not any(trunc)
    assert info["success"] == [False, False] and info["fallen"] == [True, False]
    tracker.reset([pose(), pose()], [0])
    _, term, trunc, _ = tracker.step([pose(), pose()], 1 / 30)
    assert not any(term) and trunc == [False, True]


def test_ppo_cached_latent_likelihood_and_frozen_grippers():
    model = SpeedRltPPOPolicy({"action_dim": 14})
    obs = model.exercise_obs("cpu")
    obs["ref_chunk"] += 20
    actions, info = model.predict_action_batch(obs, mode="train")
    out = model(forward_inputs=info["forward_inputs"])
    assert torch.equal(out["logprobs"], info["prev_logprobs"])
    assert torch.equal(actions[..., [6, 13]], obs["ref_chunk"][..., [6, 13]])
    assert (actions - obs["ref_chunk"]).abs().max() <= 3
    assert not out["logprobs"][..., [6, 13]].any()
    first = model.predict_action_batch(obs, mode="eval")[0]
    assert torch.equal(first, model.predict_action_batch(obs, mode="eval")[0])
    from simulation_rl_infra.rlinf.models.policy import exercise_ppo
    exercise_ppo(model, logprob_type="chunk_level", reward_type="chunk_level", action_dim=14)
    assert model.actor.net[-1].weight.grad.abs().sum() > 0
    assert model.value_head[-1].weight.grad.abs().sum() > 0


def test_rgb_proprio_and_success_metric_are_not_positive_reward():
    env = SimRLInfraBoxFlipEnv.__new__(SimRLInfraBoxFlipEnv)
    env.num_envs, env.task_description, env.device = 2, "flip", "cpu"
    obs = {"joint_state": torch.zeros(2, 14), "head_rgb": torch.zeros(2, 8, 8, 3, dtype=torch.uint8),
           "left_wrist_rgb": torch.ones(2, 8, 8, 3, dtype=torch.uint8),
           "right_wrist_rgb": torch.full((2, 8, 8, 3), 2, dtype=torch.uint8)}
    wrapped = env._wrap_obs({"policy": obs})
    assert torch.equal(wrapped["right_wrist_rgb"], obs["right_wrist_rgb"])
    assert wrapped["states"].shape == (2, 14)
    from rlinf.data.schema.embodied_types import EnvOutput
    from simulation_rl_infra.rlinf.models.speed_features import speed_observations
    transported = EnvOutput(obs=wrapped).to_dict()["obs"]
    restored = speed_observations(transported)
    assert torch.equal(restored["right_wrist_rgb"], obs["right_wrist_rgb"])
    env.returns, env.success_once = torch.zeros(2), torch.zeros(2, dtype=torch.bool)
    env.fail_once = torch.zeros(2, dtype=torch.bool)
    env._elapsed_steps = torch.ones(2)
    result = env._record_metrics(torch.tensor([.5, -3.]), torch.tensor([False, True]),
                                 {"success": [False, False], "fallen": [False, True]})
    assert not result["episode"]["success_once"].any()
    assert result["episode"]["failure_at_end"].tolist() == [False, True]
    del obs["right_wrist_rgb"]
    with pytest.raises(ValueError, match="right_wrist_rgb"):
        env._wrap_obs({"policy": obs})
