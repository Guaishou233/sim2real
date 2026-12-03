import math
from types import SimpleNamespace

import pytest

from scripts.eval_az1_box_flip import ROOT, arm_target_speed_limit_deg_s, arm_target_step_radians, make_env


def test_board_clock_recovers_from_a_series_of_slow_ticks(monkeypatch):
    from scripts import eval_az1_box_flip as evaluator

    now = 0.0

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(evaluator, "time", SimpleNamespace(perf_counter=lambda: now, sleep=advance))
    clock = evaluator.BoardClock(SimpleNamespace(runtime=SimpleNamespace(sim=SimpleNamespace(has_gui=False))))
    for _ in range(30):
        advance(0.055)
        clock.finish_tick()
    for _ in range(60):
        advance(0.012)
        clock.finish_tick()
    assert clock.timing(90)["realtime_factor"] == pytest.approx(1.0)


def test_az1_task_uses_original_joint_layout_limit(monkeypatch):
    from simulation_rl_infra.envs import usd_task_env

    monkeypatch.setattr(usd_task_env, "UsdTaskEnv", lambda cfg: cfg)
    cfg = make_env(SimpleNamespace(steps=430, device="cuda:0"))
    assert cfg.control_hz == 30
    assert cfg.action_adapter["max_step_radians"] == pytest.approx(0.15)
    assert cfg.action_adapter["gripper_range"] == [0, 100]
    env = SimpleNamespace(cfg=cfg, action_spec=SimpleNamespace(max_step=cfg.action_adapter["max_step_radians"]))
    assert arm_target_speed_limit_deg_s(env) == pytest.approx(math.degrees(0.15) * 30)


def test_frozen_and_main_scenes_use_one_box_collider_and_original_textures(monkeypatch):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    from simulation_rl_infra.envs import usd_task_env
    from simulation_rl_infra.envs.scene import load_physics_scene
    from simulation_rl_infra.envs.scene.physics_cfg import physics_steps_per_action
    from simulation_rl_infra.envs.scene.read import is_deformable_body
    from simulation_rl_infra.tasks.box_flip.score import scene_box_paths

    monkeypatch.setattr(usd_task_env, "UsdTaskEnv", lambda cfg: cfg)
    args = SimpleNamespace(steps=300, device="cuda:0", continuous=True)
    cfg = make_env(args)
    assert cfg.reward_config["max_episode_steps"] is None
    scenes = ROOT / "assets/Sences"
    # At two substeps per tick the fixed panel below the infeed took most of the parcel load.
    scene_hz = load_physics_scene(scenes / "ConveyorBelt.usd").time_steps_per_second
    assert load_physics_scene(cfg.usd_path).time_steps_per_second == scene_hz
    assert physics_steps_per_action(1 / scene_hz, cfg.control_hz) == 4
    args.scene_usd = scenes / "ConveyorBeltSurface.usda"
    assert make_env(args).usd_path == str(args.scene_usd)
    original = Usd.Stage.Open(str(args.scene_usd))
    path = "/World/Object_point/Parcel"
    original_mesh = UsdGeom.Mesh(original.GetPrimAtPath("/World/Object_point/longbox_a10/Shell/SimMesh"))
    original_look, _ = UsdShade.MaterialBindingAPI(original_mesh).ComputeBoundMaterial()
    original_shader = original_look.ComputeSurfaceSource("mdl")[0]
    for filename in (cfg.usd_path, str(scenes / "ConveyorBeltParcels.usda")):
        stage = Usd.Stage.Open(filename)
        assert not stage.GetCompositionErrors()
        body = stage.GetPrimAtPath(path)
        prims = list(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
        assert [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [body]
        assert not any(is_deformable_body(p) for p in prims)
        assert scene_box_paths("/World", filename) == (path,)
        assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == pytest.approx(0.05)
        collider, = (p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI))
        assert collider.IsA(UsdGeom.Cube)
        assert UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get()
        assert UsdGeom.Cube(collider).GetSizeAttr().Get() == 1
        assert tuple(collider.GetAttribute("xformOp:scale").Get()) == pytest.approx((0.10, 0.18, 0.12))

        mesh = UsdGeom.Mesh(body)
        assert mesh.ComputeVisibility() == UsdGeom.Tokens.inherited
        marker = UsdGeom.Xformable(body.GetParent())
        assert Gf.IsClose(mesh.ComputeLocalToWorldTransform(0), marker.ComputeLocalToWorldTransform(0), 1e-7)
        for name in ("faceVertexCounts", "faceVertexIndices", "primvars:st"):
            assert body.GetAttribute(name).Get() == original_mesh.GetPrim().GetAttribute(name).Get()
        assert UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").GetInterpolation() == UsdGeom.Tokens.faceVarying
        look, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        shader = look.ComputeSurfaceSource("mdl")[0]
        for field in ("info:mdl:sourceAsset", "inputs:diffuse_texture", "inputs:normalmap_texture", "inputs:ORM_texture"):
            asset = shader.GetPrim().GetAttribute(field).Get()
            assert asset.resolvedPath and asset.resolvedPath == original_shader.GetPrim().GetAttribute(field).Get().resolvedPath
        material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(material).GetDynamicFrictionAttr().Get() == pytest.approx(0.7)
        assert material.GetPrim().GetAttribute("physxMaterial:compliantContactStiffness").Get() == pytest.approx(160000)


def test_az1_arm_speed_respects_a_stricter_layout_and_optional_limits():
    assert arm_target_step_radians(0.005, 30) == 0.005
    assert arm_target_step_radians(None, 30) == pytest.approx(math.radians(1))
    assert arm_target_step_radians(0.15, None) == 0.15
    assert arm_target_step_radians(None, None) is None


@pytest.mark.parametrize("speed", [0, -0.1, float("nan"), float("inf"), True, "30"])
def test_az1_arm_speed_rejects_invalid_values(speed):
    with pytest.raises(ValueError, match="arm_target_speed_deg_s"):
        arm_target_step_radians(0.15, speed)
