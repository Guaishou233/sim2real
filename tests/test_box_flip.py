"""传送带翻箱任务的场景、奖励和 RLinf 接线。不启动 Kit。"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from simulation_rl_infra.envs.box_flip_env import covers_env
from simulation_rl_infra.envs.scene.catalog import resolve_task_scene
from simulation_rl_infra.envs.usd_task_env import UsdTaskEnv
from simulation_rl_infra.rlinf.extension import REGISTER_SIM_RL_INFRA_ENVS
from simulation_rl_infra.rlinf.tasks.box_flip import SimRLInfraBoxFlipEnv
from simulation_rl_infra.tasks.box_flip.env_cfg import PiperBoxFlipEnvCfg
from simulation_rl_infra.tasks.box_flip.score import (
    BoxPose,
    body_up_z,
    observation_vector,
    pose_from_xyzw,
    score_boxes,
)
from simulation_rl_infra.tasks.registry import resolve_env_id

# 纯奖励测试用的三盒样本，不代表场景必须有三只盒子。
BOX_PATHS = ("/World/longbox_a10", "/World/longbox_a10_01", "/World/longbox_a10_02")


def _pose(path: str, quat, z: float = 0.84) -> BoxPose:
    return BoxPose(path, (2.1, -10.0, z), quat)


def _quat_x(degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) * 0.5
    return (math.cos(half), math.sin(half), 0.0, 0.0)


def test_upright_box_is_not_flipped() -> None:
    poses = tuple(_pose(path, (1.0, 0.0, 0.0, 0.0)) for path in BOX_PATHS)
    outcome = score_boxes(tuple(1.0 for _ in poses), poses)
    assert outcome.reward == 0.0
    assert outcome.success is False
    assert outcome.fallen is False
    assert body_up_z((1.0, 0.0, 0.0, 0.0)) == 1.0


def test_tipping_all_boxes_succeeds() -> None:
    upright = tuple(_pose(path, (1.0, 0.0, 0.0, 0.0)) for path in BOX_PATHS)
    tipped = tuple(_pose(path, _quat_x(90.0)) for path in BOX_PATHS)
    outcome = score_boxes(tuple(body_up_z(pose.quat_wxyz) for pose in upright), tipped)
    assert outcome.success is True
    assert all(outcome.flipped)
    assert outcome.reward > 1.0
    vector = observation_vector(tipped)
    assert len(vector) == 7


def test_fallen_box_is_not_success() -> None:
    poses = tuple(_pose(path, (1.0, 0.0, 0.0, 0.0), z=0.1) for path in BOX_PATHS)
    outcome = score_boxes(tuple(1.0 for _ in poses), poses)
    assert outcome.fallen is True
    assert outcome.success is False
    assert outcome.reward < 0.0


def test_physx_identity_quat_is_upright() -> None:
    pose = pose_from_xyzw(BOX_PATHS[0], (2.0, -10.0, 0.84, 0.0, 0.0, 0.0, 1.0))
    assert abs(body_up_z(pose.quat_wxyz) - 1.0) < 1.0e-6


def test_scene_is_conveyor_belt_usd() -> None:
    spec = resolve_task_scene("box_flip", "piper")
    assert spec.usd_path.endswith("assets/Sences/ConveyorBelt.usd")
    assert spec.robot_prim_path == ""
    assert resolve_env_id("box_flip", "piper") == "SimRL-Infra-BoxFlip-Piper-v0"
    env = UsdTaskEnv(PiperBoxFlipEnvCfg())
    assert env.cfg.usd_path.endswith("ConveyorBelt.usd")
    assert env.action_space.shape == (1, env.action_spec.action_dim)
    assert "ConveyorBeltdemo.usd" not in env.cfg.usd_path


def test_longbox_uses_one_cardboard_contact_surface():
    from pxr import Usd, UsdPhysics, UsdShade

    asset = Path(__file__).resolve().parents[1] / "assets/objects/longbox/longbox_a10.usd"
    stage = Usd.Stage.Open(str(asset), load=Usd.Stage.LoadNone)
    root = stage.GetDefaultPrim()
    stage.SetEditTarget(stage.GetSessionLayer())
    root.GetVariantSet("PhysicsVariant").SetVariantSelection("RigidBody")
    colliders = [
        prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    ]
    body, = colliders
    assert body.GetName() == "M_LongBox_A01_Body"
    assert UsdPhysics.MeshCollisionAPI(body).GetApproximationAttr().Get() == UsdPhysics.Tokens.convexHull
    material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
    assert material and material.GetPrim().GetName() == "cardboard"


def test_transfer_table_landing_surface_has_its_own_physics_material():
    from pxr import Usd, UsdPhysics, UsdShade

    from simulation_rl_infra.envs.scene.catalog import load_task_config

    scene = resolve_task_scene("box_flip")
    stage = Usd.Stage.Open(scene.usd_path)
    for path in load_task_config("box_flip")["az1_baseline"]["landing_surface_paths"]:
        collider = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendPath(path))
        material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
        contact = UsdPhysics.MaterialAPI(material.GetPrim())
        assert collider.HasAPI(UsdPhysics.CollisionAPI) and contact
        assert contact.GetStaticFrictionAttr().Get() == pytest.approx(0.15)
        assert contact.GetDynamicFrictionAttr().Get() == pytest.approx(0.15)


def test_reset_accepts_rlinf_env_ids() -> None:
    assert covers_env(None) is True
    assert covers_env(slice(None)) is True
    assert covers_env(torch.tensor([0], dtype=torch.int64)) is True
    assert covers_env(torch.tensor([1], dtype=torch.int64)) is False
    assert covers_env(torch.tensor([], dtype=torch.int64)) is False

    env = UsdTaskEnv(PiperBoxFlipEnvCfg())
    opened = {"n": 0}
    poses = torch.tensor([[[2.1, -10.0, 0.84, 0, 0, 0, 1]] * len(BOX_PATHS)])

    def open_scene(env_ids=None) -> None:
        opened["n"] += 1
        opened["ids"] = env_ids

    from types import SimpleNamespace
    dim = env.action_spec.action_dim
    env._env.action_adapter = SimpleNamespace(reset=lambda ids: None, observe=lambda: torch.zeros(1, dim))
    env._env.runtime.reset = open_scene
    env._env._bind_boxes = lambda: None
    env._env._read_poses = lambda: poses

    obs, info = env.reset(seed=0, env_ids=torch.tensor([0], dtype=torch.int64))
    assert opened["n"] == 1
    assert info == {}
    assert tuple(obs["policy"]["box_state"].shape) == (1, 7)

    skipped, _ = env.reset(seed=1, env_ids=torch.tensor([3], dtype=torch.int64))
    assert opened["n"] == 1
    assert skipped is obs


def test_rlinf_keeps_seven_dim_state() -> None:
    assert REGISTER_SIM_RL_INFRA_ENVS["SimRL-Infra-BoxFlip-Piper-v0"] is SimRLInfraBoxFlipEnv
    env = SimRLInfraBoxFlipEnv.__new__(SimRLInfraBoxFlipEnv)
    env.num_envs = 1
    env.task_description = "Flip the parcels on the conveyor."
    env.enable_cameras = False
    wrapped = env._wrap_obs({"policy": {"box_state": torch.zeros(1, 7), "joint_state": torch.zeros(1, 14)}})
    assert tuple(wrapped["states"].shape) == (1, 7)
    assert wrapped["task_descriptions"] == ["Flip the parcels on the conveyor."]


def test_batched_box_state_and_rewards_survive_partial_reset_and_live_buffer_updates():
    from simulation_rl_infra.tasks.box_flip.reward import FlipRewardCfg, TensorFlipRewardTracker
    from simulation_rl_infra.tasks.box_flip.score import box_observations

    poses = torch.zeros(2, 2, 7)
    poses[..., 2] = 0.84
    poses[..., 6] = 1
    poses[:, 1, 0] = 2
    tracker = TensorFlipRewardTracker(FlipRewardCfg(stable_steps=1, max_episode_steps=3))
    tracker.reset(poses)
    first_obs = box_observations(poses)
    poses[0, 0, 3:] = torch.tensor([0, 1, 0, 0])
    poses[1, 1, 2] = 0.1
    rewards, done, timeout, _ = tracker.step(poses, 1 / 30)
    assert rewards.tolist() == [2, -3]
    assert done.tolist() == [False, True] and not timeout.any()
    assert box_observations(poses)[:, 0].tolist() == [2, 0]
    assert first_obs[:, 0].tolist() == [0, 0]
    poses[1, 1, 2] = 0.84
    tracker.reset(poses, [1])
    rewards, _, _, _ = tracker.step(poses, 1 / 30)
    assert rewards.tolist() == [1, 0]
    _, _, timeout, _ = tracker.step(poses, 1 / 30)
    assert timeout.tolist() == [True, False]


def test_landing_contact_and_elapsed_time_gate_stable_completion():
    from simulation_rl_infra.tasks.box_flip.reward import FlipRewardCfg, TensorFlipRewardTracker

    tracker = TensorFlipRewardTracker(FlipRewardCfg(target_up_z=-.8, stable_steps=2,
                                                   time_cost_per_second=.3, landing_surface_paths=("worktop",)))
    inverted = torch.tensor([[[0., 0., .85, 1., 0., 0., 0.]]])
    tracker.reset(inverted)
    for landed in (False, True, False, True):
        rew, done, _, _ = tracker.step(inverted, 1 / 30, landed=torch.tensor([[landed]]))
        assert rew.item() == pytest.approx(-.01)
        assert not done.item()
    rew, done, _, flags = tracker.step(inverted, 1 / 30, landed=torch.tensor([[True]]))
    assert done.item() and flags["success"].item()
    assert rew.item() == pytest.approx(3.99)
    assert tracker.step(inverted, 1 / 30, landed=torch.tensor([[True]]))[0].item() == 0


def test_continuous_playback_scores_a_parcel_after_the_old_time_limit():
    from simulation_rl_infra.tasks.box_flip.reward import FlipRewardCfg, TensorFlipRewardTracker

    tracker = TensorFlipRewardTracker(FlipRewardCfg(max_episode_steps=None, stable_steps=1))
    upright = torch.tensor([[[0., 0., .85, 0., 0., 0., 1.]]])
    tracker.reset(upright)
    tracker.steps.fill_(720)
    _, done, timeout, _ = tracker.step(upright, 1 / 30)
    assert not done.item() and not timeout.item()
    upside_down = upright.clone()
    upside_down[..., 3:] = torch.tensor([1., 0., 0., 0.])
    tracker.step(upside_down, 1 / 30)
    _, done, timeout, flags = tracker.step(upside_down, 1 / 30)
    assert done.item() and flags["success"].item() and not timeout.item()
