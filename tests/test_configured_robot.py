"""机型由配置选择；同一 USD 生成点支持不同资产和嵌套连杆。"""

from dataclasses import replace

import numpy as np
import pytest
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
from simulation_rl_infra.envs.scene import build_scene_cfg, env_scene_root, load_task_config, resolve_task_scene
from simulation_rl_infra.envs.scene import catalog
from simulation_rl_infra.envs.scene.cameras import install_cameras, load_robot_camera_profile
from simulation_rl_infra.envs.scene.robot_mounts import prepare_robot_mounts
from simulation_rl_infra.envs.scene.runtime import SceneRuntime
from simulation_rl_infra.envs.usd_task_env import robot_key, task_cfg_from_rl
from simulation_rl_infra.robots import get_robot_asset, get_articulation_cfg
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config
from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg


@pytest.fixture
def task_config(tmp_path, monkeypatch):
    raw = load_task_config("box_flip")
    path = tmp_path / "box_flip_piper.yaml"
    monkeypatch.setattr(catalog, "TASK_CONFIG_DIR", tmp_path)

    def write(asset_id, **robot_options):
        raw["robot"].update(asset_id=asset_id, **robot_options)
        path.write_text(yaml.safe_dump(raw))

    return write


@pytest.mark.parametrize("asset_id,family", [("piper_bi", "piper"), ("lemo_bi", "lemo"), ("lemo", "lemo")])
def test_changing_only_asset_id_switches_all_three_entrypoints(task_config, asset_id, family):
    task_config(asset_id)
    spec = resolve_task_scene("box_flip")
    # 旧 piper 配置文件名也不能把修改后的配置强制切回 Piper。
    assert resolve_task_scene("box_flip", "piper") == spec
    for cfg in (build_teleop_cfg("box_flip"), build_scripted_cfg("box_flip"), task_cfg_from_rl(BoxFlipEnvCfg())):
        assert cfg.robot == family
        assert cfg.robot_asset_id == f"{family}_bi"
        assert cfg.robot_spawns == spec.robot_spawns
        assert len(cfg.robot_spawns) == 1
        assert cfg.robot_spawn.prim_path.endswith(f"/robopoint/{family}")
        assert cfg.robot_spawn.spawn_point == "/World/robopoint"
        assert cfg.robot_spawn.arm_gravity_feedforward == (family == "lemo")
        assert JointActionSpec(default_joint_config(cfg.robot_spawns), cfg.robot_spawns).action_dim == 14
    scene = build_scene_cfg(spec)
    assert scene.robot.spawn.usd_path == get_robot_asset(spec.robot_spawn.asset_id).urdf_or_usd_path
    assert scene.robot.init_state.pos == pytest.approx((0, 0, 0))
    assert scene.robot.init_state.rot == pytest.approx((0, 0, 0, 1))
    assert scene.robot_left is None and scene.robot_right is None


def test_explicit_machine_selection_reuses_the_same_scene():
    default = resolve_task_scene("box_flip")
    spec = resolve_task_scene("box_flip", "lemo")
    assert spec.usd_path == default.usd_path
    assert spec.robot_spawn.asset_id == "lemo_bi"
    assert spec.robot_spawn.base_pos == default.robot_spawn.base_pos
    assert spec.robot_spawn.base_rot == default.robot_spawn.base_rot
    assert task_cfg_from_rl(BoxFlipEnvCfg(robot_asset_id="lemo")).robot_spawn == spec.robot_spawn


def test_registered_machine_has_no_piper_or_openarm_name_requirement(task_config, monkeypatch):
    from simulation_rl_infra.robots import adapter

    asset = replace(get_robot_asset("piper_uni"), robot_asset_id="test_machine", family="test_machine")
    monkeypatch.setitem(adapter._REGISTRY, asset.robot_asset_id, lambda: asset)
    task_config(asset.robot_asset_id, arm_spacing=None)
    cfg = BoxFlipEnvCfg()
    assert robot_key(cfg.robot_asset_id) == "test_machine"
    assert task_cfg_from_rl(cfg).robot_spawn.prim_path.endswith("/robopoint/test_machine")


def test_unknown_asset_fails_before_starting_simulation(task_config):
    task_config("missing_machine")
    with pytest.raises(KeyError, match="missing_machine"):
        resolve_task_scene("box_flip")


def test_lemo_observations_bind_to_the_three_asset_cameras():
    spec = resolve_task_scene("box_flip", "lemo")
    runtime = SceneRuntime(spec, device="cuda:0")
    profile = load_robot_camera_profile(runtime.robot_spawns)
    install_cameras(runtime, profile)

    asset = get_robot_asset("lemo")
    stage = Usd.Stage.Open(asset.urdf_or_usd_path)
    expected = {
        "head_rgb": "head_camera",
        "left_wrist_rgb": "left_wrist_camera",
        "right_wrist_rgb": "right_wrist_camera",
    }
    assert profile.keys() == expected.keys()
    for observation_name, camera_name in expected.items():
        sensor = getattr(runtime.scene_cfg, observation_name)
        assert sensor.spawn is None
        assert sensor.update_latest_camera_pose
        assert (sensor.width, sensor.height) == (640, 400)
        assert (profile[observation_name]["width"], profile[observation_name]["height"]) == (224, 224)
        assert sensor.prim_path.startswith(spec.robot_spawn.prim_path + "/")
        relative = sensor.prim_path.removeprefix(spec.robot_spawn.prim_path + "/")
        camera = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendPath(relative))
        assert camera.IsA(UsdGeom.Camera)
        assert camera.GetName() == camera_name


def test_extra_scene_camera_and_robot_camera_requests():
    runtime = SceneRuntime(resolve_task_scene("box_flip", "lemo"), device="cuda:0")
    for config in (
        {"robot": "robot", "body": "ee"},
        {"robot": "robot", "asset_camera": "left_wrist", "position": [0, 0, 0.1]},
        {"robot": "robot", "asset_camera": "unregistered"},
    ):
        with pytest.raises(ValueError):
            install_cameras(runtime, {"extra_wrist_rgb": config})
        assert not hasattr(runtime.scene_cfg, "extra_wrist_rgb")
    install_cameras(runtime, {"overview": {"position": [1.5, 0, 2.0], "focal_length": 20.0}})
    overview = runtime.scene_cfg.overview
    assert overview.prim_path == "{ENV_REGEX_NS}/overview"
    assert overview.spawn.focal_length == 20.0
    assert overview.offset.pos == (1.5, 0, 2.0)


def test_lemo_passive_grippers_follow_asset_metadata():
    asset = get_robot_asset("lemo")
    cfg = get_articulation_cfg("lemo")
    for side, prefix in (("left", "L"), ("right", "R")):
        assert asset.gripper_command(side, "open") == {f"{prefix}_gripper_finger_left_joint": 0.048}
        assert asset.gripper_command(side, "close") == {f"{prefix}_gripper_finger_left_joint": 0.0}
    assert cfg.spawn.mass_props is None and cfg.spawn.rigid_props is None
    assert cfg.actuators["arms"].stiffness is None
    assert all("rIght" not in name for name in cfg.actuators["grippers"].joint_names_expr)


def test_lemo_mount_world_anchors_include_each_environment_origin():
    spec = resolve_task_scene("box_flip", "lemo")
    cfg = build_scene_cfg(spec, num_envs=2)
    stage = Usd.Stage.CreateInMemory()
    roots = []
    for i, origin in enumerate(((13, 26, 0), (-13, 0, 0))):
        env = UsdGeom.Xform.Define(stage, f"/World/envs/env_{i}")
        env.AddTranslateOp().Set(origin)
        scene = stage.DefinePrim(env_scene_root(i))
        scene.GetReferences().AddReference(spec.usd_path)
        xform = UsdGeom.Xformable(scene)
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="testPose").Set(Gf.Matrix4d(1))
        root = f"{env_scene_root(i)}/robopoint/lemo"
        robot = stage.DefinePrim(root)
        robot.GetReferences().AddReference(cfg.robot.spawn.usd_path)
        roots.append(root)
    prepare_robot_mounts(stage, tuple(roots))
    cache = UsdGeom.XformCache()
    for root in roots:
        base = stage.GetPrimAtPath(f"{root}/Geometry/base_link")
        point = stage.GetPrimAtPath(root).GetParent()
        position = cache.GetLocalToWorldTransform(point).ExtractTranslation()
        np.testing.assert_allclose(cache.GetLocalToWorldTransform(base).ExtractTranslation(), position, atol=1e-9)
        np.testing.assert_allclose(cache.GetLocalToWorldTransform(base), cache.GetLocalToWorldTransform(point), atol=1e-9)
        joint = stage.GetPrimAtPath(f"{root}/Physics/root_joint")
        assert joint.GetRelationship("physics:body0").GetTargets() == []
        assert joint.HasAPI(UsdPhysics.ArticulationRootAPI)
        assert not base.HasAPI(UsdPhysics.ArticulationRootAPI)
        np.testing.assert_allclose(joint.GetAttribute("physics:localPos0").Get(), position, atol=1e-6)
        rotation = cache.GetLocalToWorldTransform(point).RemoveScaleShear().ExtractRotationQuat()
        anchor = joint.GetAttribute("physics:localRot0").Get()
        np.testing.assert_allclose(
            Gf.Matrix3d(Gf.Quatd(anchor)), Gf.Matrix3d(rotation), atol=1e-6,
        )
    source = Usd.Stage.Open(cfg.robot.spawn.usd_path)
    source_joint = source.GetPrimAtPath("/LEMO/Physics/root_joint")
    assert source_joint.GetRelationship("physics:body0").GetTargets() == [source.GetDefaultPrim().GetPath()]
    assert source_joint.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not source.GetPrimAtPath("/LEMO/Geometry/base_link").HasAPI(UsdPhysics.ArticulationRootAPI)


def test_default_lemo_inherits_130_degree_spawn_heading():
    """朝向按用户指定的 Z=130° 设置，机器人不叠加局部旋转。"""
    spec = resolve_task_scene("box_flip")
    assert spec.robot_spawn.asset_id == "lemo_bi"
    stage = Usd.Stage.Open(spec.usd_path)
    cache = UsdGeom.XformCache()
    point = cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/robopoint"))
    yaw = np.deg2rad(130.0)
    np.testing.assert_allclose(point.TransformDir(Gf.Vec3d(1, 0, 0)),
                               (np.cos(yaw), np.sin(yaw), 0), atol=1e-7)
    assert build_scene_cfg(spec).robot.init_state.rot == pytest.approx((0, 0, 0, 1))
    # 原生资产的双臂零位末端确实在 +X 一侧，不能只验证自定义的前向常量。
    asset = get_robot_asset("lemo")
    source = Usd.Stage.Open(asset.urdf_or_usd_path)
    base = cache.GetLocalToWorldTransform(source.GetPrimAtPath("/LEMO/Geometry/base_link"))
    for side in ("left", "right"):
        ee = cache.GetLocalToWorldTransform(source.GetPrimAtPath(f"/LEMO/{asset.ee_prim_path(side)}"))
        local_forward = ee.ExtractTranslation() - base.ExtractTranslation()
        assert local_forward[0] > 0
