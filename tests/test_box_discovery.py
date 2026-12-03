"""箱子名册由 USD 决定，覆盖数量、嵌套刚体和每环境路径映射。"""

import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs.usd_task_env import UsdTaskEnv
from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg
from simulation_rl_infra.tasks.box_flip.score import scene_box_paths


def _scene(tmp_path, count):
    path = tmp_path / "boxes.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Scene").GetPrim()
    stage.SetDefaultPrim(root)
    for index in range(count):
        prim = UsdGeom.Cube.Define(stage, f"/Scene/Parcels/longbox_{index:02}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
    stage.GetRootLayer().Save()
    return stage, path


@pytest.mark.parametrize("count", [1, 3, 5])
def test_reads_actual_box_count_and_maps_each_environment(tmp_path, count):
    stage, path = _scene(tmp_path, count)
    for env in range(2):
        root = f"/World/envs/env_{env}/ConveyorBelt"
        assert scene_box_paths(root, str(path)) == tuple(
            f"{root}/Parcels/longbox_{index:02}" for index in range(count)
        )


def test_discovers_nested_body_without_selecting_other_scene_objects(tmp_path):
    stage, path = _scene(tmp_path, 0)
    body = UsdGeom.Cube.Define(stage, "/Scene/longbox_custom/Body").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    for name in ("conveyor", "tool", "longbox_kinematic", "longbox_disabled", "longbox_inactive"):
        prim = UsdGeom.Cube.Define(stage, "/Scene/" + name).GetPrim()
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        if name.endswith("kinematic"):
            rb.CreateKinematicEnabledAttr(True)
        elif name.endswith("disabled"):
            rb.CreateRigidBodyEnabledAttr(False)
        elif name.endswith("inactive"):
            prim.SetActive(False)
    UsdGeom.Cube.Define(stage, "/Scene/longbox_visual_only")
    stage.GetRootLayer().Save()
    assert scene_box_paths("", str(path)) == ("/longbox_custom/Body",)


def test_empty_scene_reports_actionable_error(tmp_path):
    stage, path = _scene(tmp_path, 0)
    with pytest.raises(ValueError, match="没有可用的 longbox 快递盒动态刚体"):
        scene_box_paths("/World/envs/env_0/ConveyorBelt", str(path))


def test_discovers_one_deformable_root_and_ignores_disabled_shell(tmp_path):
    from pxr import Sdf

    stage, path = _scene(tmp_path, 0)
    for name, enabled in (("longbox_shell", True), ("longbox_disabled", False)):
        body = UsdGeom.Xform.Define(stage, "/Scene/" + name).GetPrim()
        body.AddAppliedSchema("OmniPhysicsDeformableBodyAPI")
        body.CreateAttribute("omniphysics:deformableBodyEnabled", Sdf.ValueTypeNames.Bool).Set(enabled)
        UsdGeom.Mesh.Define(stage, body.GetPath().AppendChild("Surface"))
    stage.GetRootLayer().Save()
    assert scene_box_paths("", str(path)) == ("/longbox_shell",)


def test_backing_is_registered_with_its_owner_and_never_scored_as_a_second_box():
    from pathlib import Path
    from types import SimpleNamespace
    from simulation_rl_infra.envs.scene.rigid_bodies import configure_rigid_bodies

    scene = Path(__file__).resolve().parents[1] / "assets/Sences/experiments/ConveyorBeltDeformable.usda"
    shell, core = "/Object_point/longbox_a10/Shell", "/Object_point/longbox_a10/Backing"
    cfg = SimpleNamespace(stage=SimpleNamespace(prim_path="/World/envs/env_.*/ConveyorBelt"))
    bindings, supports = configure_rigid_bodies(cfg, scene)
    assert scene_box_paths("", str(scene)) == (shell,)
    assert supports == {shell: (core,)}
    assert shell in bindings and core in bindings


def test_task_environment_uses_current_usd_box_roster():
    env = UsdTaskEnv(BoxFlipEnvCfg(num_envs=2))
    try:
        assert len(env.env_box_paths) == 2
        for root, paths in zip(env.runtime.env_roots, env.env_box_paths):
            assert paths == scene_box_paths(root, env.usd_path)
        assert len(set(env.box_paths)) == len(env.box_paths)
    finally:
        env.close()


def test_missing_rigid_object_binding_reports_box_path():
    from types import SimpleNamespace
    from simulation_rl_infra.envs.box_flip_env import BoxFlipEnv

    env = BoxFlipEnv.__new__(BoxFlipEnv)
    env.usd_path = "test.usd"
    env.box_suffixes = ("/longbox_00",)
    env.runtime = SimpleNamespace(bodies=SimpleNamespace(assets={}))
    with pytest.raises(RuntimeError, match="未绑定任务刚体.*longbox_00"):
        env._bind_boxes()
