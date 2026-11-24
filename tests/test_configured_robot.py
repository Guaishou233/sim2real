"""机型由配置选择；同一 USD 生成点支持不同资产和嵌套连杆。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
from simulation_rl_infra.envs.scene import build_scene_cfg, env_scene_root, load_task_config, resolve_task_scene
from simulation_rl_infra.envs.scene import catalog
from simulation_rl_infra.envs.scene.cameras import camera_parent_path, resolve_camera_config
from simulation_rl_infra.envs.scene.robot_mounts import prepare_robot_mounts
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


def test_lemo_wrist_cameras_and_passive_grippers_follow_asset_metadata():
    spec = resolve_task_scene("box_flip", "lemo")
    runtime = SimpleNamespace(robot_spawns=spec.robot_spawns)
    asset = get_robot_asset("lemo")
    cfg = get_articulation_cfg("lemo")
    source = Usd.Stage.Open(asset.urdf_or_usd_path)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for side, prefix in (("left", "L"), ("right", "R")):
        path = camera_parent_path(runtime, {"robot": "robot", "body": "ee", "asset_side": side})
        assert path.endswith(asset.ee_prim_path(side))
        link = source.GetPrimAtPath(f"/LEMO/{asset.ee_prim_path(side)}")
        assert link.IsValid()
        assert asset.gripper_command(side, "open") == {f"{prefix}_gripper_finger_left_joint": 0.048}
        assert asset.gripper_command(side, "close") == {f"{prefix}_gripper_finger_left_joint": 0.0}
        camera = resolve_camera_config(runtime, {"robot": "robot", "asset_camera": f"{side}_wrist"})
        assert camera["asset_side"] == side
        assert camera["projection"] == "opencv_fisheye"
        assert camera_parent_path(runtime, camera).endswith(asset.ee_prim_path(side))
        x, y, z, w = camera["rotation_xyzw"]
        optical = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        pitch = np.deg2rad(35.3 if side == "left" else 31.93)
        np.testing.assert_allclose(optical.TransformDir(Gf.Vec3d(0, 0, 1)),
                                   (np.cos(pitch), 0, -np.sin(pitch)), atol=1e-7)
        np.testing.assert_allclose(optical.TransformDir(Gf.Vec3d(1, 0, 0)), (0, -1, 0), atol=1e-7)
        expected_position = [0.0882, 0.0, 0.0793] if side == "left" else [0.0869, -0.0012, 0.0698]
        assert camera["position"] == pytest.approx(expected_position)
        assert camera["fx"] == pytest.approx(203.718 if side == "left" else 178.9)
        shell = link.GetChild("arm_link6")
        assert shell.IsA(UsdGeom.Mesh)
        shell_top = bounds.ComputeRelativeBound(shell, link).ComputeAlignedRange().GetMax()[2]
        assert camera["position"][2] - shell_top >= 0.015  # 为镜头留至少 15 mm 的安装余量。
    head = resolve_camera_config(runtime, {"robot": "robot", "asset_camera": "head", "height": 224})
    assert head["projection"] == "opencv_fisheye"
    assert head["render_width"] == 640 and head["render_height"] == 400
    assert head["height"] == 224
    assert camera_parent_path(runtime, head).endswith("Geometry/base_link")
    assert head["position"] == pytest.approx([0.05020383706470044, 0.0, 0.5479948201283344])
    x, y, z, w = head["rotation_xyzw"]
    optical_to_base = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    pitch = np.deg2rad(42.0)
    np.testing.assert_allclose(optical_to_base.TransformDir(Gf.Vec3d(0, 0, 1)),
                               (np.cos(pitch), 0, -np.sin(pitch)), atol=1e-7)
    np.testing.assert_allclose(optical_to_base.TransformDir(Gf.Vec3d(1, 0, 0)), (0, -1, 0), atol=1e-7)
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
    assert source.GetPrimAtPath("/LEMO/Physics/root_joint").GetRelationship("physics:body0").GetTargets()
    assert source.GetPrimAtPath("/LEMO/Geometry/base_link").HasAPI(UsdPhysics.ArticulationRootAPI)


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
