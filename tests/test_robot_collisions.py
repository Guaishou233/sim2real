"""共享任务碰撞设置覆盖资产默认值，并在基座锚点迁移后保留。"""

import math
from pathlib import Path

import pytest
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
from simulation_rl_infra.envs.scene import build_scene_cfg, catalog, load_task_config, resolve_task_scene
from simulation_rl_infra.envs.scene.robot_mounts import move_articulation_root, prepare_robot_mounts
from simulation_rl_infra.envs.scene.robot_collisions import prepare_robot_collision_filters
from simulation_rl_infra.envs.scene.runtime import SceneRuntime
from simulation_rl_infra.envs.usd_task_env import task_cfg_from_rl
from simulation_rl_infra.robots import get_articulation_cfg, get_robot_asset
from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg


def _rigid_owner(prim):
    while prim and not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    assert prim
    return prim


def test_default_lemo_uses_sdf_on_every_collision_mesh():
    stage = Usd.Stage.Open(get_robot_asset("lemo").urdf_or_usd_path)
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    names = {"base_link"}
    for side in ("L", "R"):
        names.update(f"{side}_arm_link{i}" for i in range(1, 7))
        names.update(f"{side}_{link}" for link in (
            "arm_base_link", "gripper_finger_left_link", "gripper_finger_rIght_link", "camera_link",
        ))
    assert len(colliders) == len(names)
    assert {p.GetParent().GetName() for p in colliders} == names
    for prim in colliders:
        assert prim.IsA(UsdGeom.Mesh)
        assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "sdf"
        schemas = prim.GetMetadata("apiSchemas").GetAppliedItems()
        assert {"PhysxSDFMeshCollisionAPI", "NewtonSDFCollisionAPI"}.issubset(schemas)
        assert "NewtonMeshCollisionAPI" not in schemas


@pytest.mark.parametrize("asset_id", ["lemo_bi", "piper_bi", "openarm_bi"])
@pytest.mark.parametrize("enabled", [True, False])
def test_task_collision_setting_reaches_every_line_and_asset(tmp_path, monkeypatch, asset_id, enabled):
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    raw = load_task_config("box_flip")
    assert raw["robot"]["self_collisions"] is False
    raw["robot"].update(asset_id=asset_id, self_collisions=enabled, arm_spacing=None)
    (tmp_path / "box_flip_piper.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(catalog, "TASK_CONFIG_DIR", tmp_path)
    cfgs = (build_teleop_cfg("box_flip"), build_scripted_cfg("box_flip"), task_cfg_from_rl(BoxFlipEnvCfg()))
    spec = resolve_task_scene("box_flip")
    for cfg in cfgs:
        assert cfg.robot_spawns == spec.robot_spawns
        assert cfg.robot_spawn.self_collisions is enabled
    robot = build_scene_cfg(spec).robot
    fragments = robot.spawn.articulation_props
    physx = next(f for f in fragments if isinstance(f, PhysxArticulationCfg))
    newton = next(f for f in fragments if isinstance(f, NewtonArticulationCfg))
    assert physx.enabled_self_collisions is enabled
    assert newton.self_collision_enabled is enabled
    # 只覆盖碰撞开关；保留 Piper / OpenArm 的求解器参数及资产刚体配置。
    source = get_articulation_cfg(asset_id)
    for fragment in source.spawn.articulation_props or []:
        if isinstance(fragment, PhysxArticulationCfg):
            assert physx.solver_position_iteration_count == fragment.solver_position_iteration_count
            assert physx.solver_velocity_iteration_count == fragment.solver_velocity_iteration_count
    assert robot.spawn.rigid_props == source.spawn.rigid_props
    assert robot.spawn.mass_props == source.spawn.mass_props
    assert robot.spawn.collision_props == source.spawn.collision_props


@pytest.mark.parametrize("enabled", [True, False])
def test_lemo_collision_setting_survives_mount_anchor_relocation(tmp_path, monkeypatch, enabled):
    from isaaclab.sim.schemas import apply_articulation_root_properties

    raw = load_task_config("box_flip")
    raw["robot"]["self_collisions"] = enabled
    (tmp_path / "box_flip_piper.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(catalog, "TASK_CONFIG_DIR", tmp_path)
    cfg = build_scene_cfg(resolve_task_scene("box_flip"))
    stage = Usd.Stage.CreateInMemory()
    root = "/World/Robot"
    stage.DefinePrim(root).GetReferences().AddReference(cfg.robot.spawn.usd_path)
    source_root = stage.GetPrimAtPath(f"{root}/Physics/root_joint")
    assert source_root.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert source_root.GetAttribute("newton:selfCollisionEnabled").Get() is False
    assert apply_articulation_root_properties(f"{root}/.*", cfg.robot.spawn.articulation_props, stage=stage)
    prepare_robot_mounts(stage, (root,))
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1
    assert str(roots[0].GetPath()) == f"{root}/Physics/root_joint"
    assert roots[0].GetAttribute("physxArticulation:enabledSelfCollisions").Get() is enabled
    assert roots[0].GetAttribute("newton:selfCollisionEnabled").Get() is enabled


def test_collision_setting_rejects_quoted_boolean(tmp_path, monkeypatch):
    raw = load_task_config("box_flip")
    raw["robot"]["self_collisions"] = "false"
    (tmp_path / "box_flip_piper.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(catalog, "TASK_CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError, match="robot.self_collisions"):
        resolve_task_scene("box_flip")


def test_legacy_body_root_moves_its_authored_settings_to_the_fixed_joint():
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/Robot/Base").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.ArticulationRootAPI.Apply(body)
    body.AddAppliedSchema("PhysxArticulationAPI")
    body.AddAppliedSchema("NewtonArticulationRootAPI")
    body.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(12)
    body.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
    joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/BaseMount").GetPrim()
    move_articulation_root(body, joint)
    assert body.HasAPI(UsdPhysics.RigidBodyAPI)
    assert not body.HasAPI(UsdPhysics.ArticulationRootAPI)
    schemas = joint.GetMetadata("apiSchemas").GetAppliedItems()
    assert {"PhysicsArticulationRootAPI", "PhysxArticulationAPI", "NewtonArticulationRootAPI"} <= set(schemas)
    assert joint.GetAttribute("physxArticulation:solverPositionIterationCount").Get() == 12
    assert joint.GetAttribute("newton:selfCollisionEnabled").Get() is True


def test_lemo_filters_only_declared_internal_shapes_in_each_environment():
    asset = get_robot_asset("lemo")
    cfg = build_scene_cfg(resolve_task_scene("box_flip"))
    assert len(asset.self_collision_filtered_pairs) == 8
    assert cfg.robot.spawn.self_collision_filtered_pairs == tuple(asset.self_collision_filtered_pairs)
    # 配置仍可由 Isaac Lab 序列化，过滤信息随机器人一起保存。
    assert cfg.to_dict()["robot"]["spawn"]["self_collision_filtered_pairs"]
    stage = Usd.Stage.CreateInMemory()
    runtime = SceneRuntime(resolve_task_scene("box_flip"), num_envs=2)
    roots = runtime.robot_roots
    for root in roots:
        stage.DefinePrim(root).GetReferences().AddReference(asset.urdf_or_usd_path)
    # runtime 必须补齐所有克隆，不能只依赖源 spawner 上的过滤。
    runtime._prepare_robot_collisions(stage)
    for root in roots:
        actual_pairs = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            rel = prim.GetRelationship("physics:filteredPairs")
            if not rel:
                continue
            # 过滤不能落到嵌套刚体根，否则会连带屏蔽后续连杆。
            assert prim.HasAPI(UsdPhysics.CollisionAPI)
            assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
            for path in rel.GetTargets():
                assert str(path).startswith(root + "/")
                target = stage.GetPrimAtPath(path)
                assert target.HasAPI(UsdPhysics.CollisionAPI)
                assert not target.HasAPI(UsdPhysics.RigidBodyAPI)
                actual_pairs.append((_rigid_owner(prim).GetName(), _rigid_owner(target).GetName()))
        assert set(actual_pairs) == set(asset.self_collision_filtered_pairs)
        assert all(first[0] == second[0] for first, second in actual_pairs)
    source = Usd.Stage.Open(asset.urdf_or_usd_path)
    assert not any(p.GetRelationship("physics:filteredPairs") for p in source.Traverse())


def test_nested_body_filter_does_not_disable_descendant_colliders():
    stage = Usd.Stage.CreateInMemory()
    root = "/Robot"
    for path in ("/Robot/A", "/Robot/A/B", "/Robot/A/B/C"):
        UsdPhysics.RigidBodyAPI.Apply(stage.DefinePrim(path, "Xform"))
        UsdPhysics.CollisionAPI.Apply(stage.DefinePrim(path + "/shape", "Cube"))
    prepare_robot_collision_filters(stage, (root,), (("A", "B"),))
    a = stage.GetPrimAtPath("/Robot/A/shape")
    assert a.GetRelationship("physics:filteredPairs").GetTargets() == ["/Robot/A/B/shape"]
    assert not stage.GetPrimAtPath("/Robot/A/B/C/shape").GetRelationship("physics:filteredPairs")
    assert not stage.GetPrimAtPath("/Robot/A").GetRelationship("physics:filteredPairs")
    prepare_robot_collision_filters(stage, (root,), (("A", "B"),), body_endpoints=True)
    assert stage.GetPrimAtPath("/Robot/A").GetRelationship("physics:filteredPairs").GetTargets() == ["/Robot/A/B"]
    assert not stage.GetPrimAtPath("/Robot/A/B/C").GetRelationship("physics:filteredPairs")
    with pytest.raises(ValueError, match="missing"):
        prepare_robot_collision_filters(stage, (root,), (("A", "missing"),))


def _assert_description_cameras(stage, asset):
    metadata_dir = Path(asset.urdf_or_usd_path).parents[1] / "config"
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    cameras = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Camera)]
    assert len(cameras) == 3
    for prefix, role, mount_path in (
        ("L", "left_wrist", asset.ee_prim_path("left")),
        ("R", "right_wrist", asset.ee_prim_path("right")),
        ("head", "head", asset.body_prim_paths["base"]),
    ):
        mount = stage.GetPrimAtPath(root.GetPath().AppendPath(mount_path))
        housing = mount.GetChild(f"{prefix}_camera_link")
        optical = housing.GetChild(f"{prefix}_camera_optical_frame")
        camera = optical.GetChild(f"{role}_camera")
        assert camera.IsA(UsdGeom.Camera)
        assert _rigid_owner(camera) == mount
        colliders = [prim for prim in Usd.PrimRange(housing) if prim.HasAPI(UsdPhysics.CollisionAPI)]
        assert len(colliders) == (0 if prefix == "head" else 1)
        for collider in colliders:
            assert collider.IsA(UsdGeom.Mesh)
            assert UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get()
        if prefix != "head":
            assert not any(mount.GetChild(name) for name in ("CameraBracket", "CameraHousing", "CameraLensGuard"))

        transform, _ = cache.ComputeRelativeTransform(camera, mount)
        origin = (0.04749, 0.0, 0.55059) if prefix == "head" else (0.08504, 0.0, 0.05898)
        pitch = math.radians(59 if prefix == "head" else 28)
        assert Gf.IsClose(transform.ExtractTranslation(), Gf.Vec3d(*origin), 1e-6)
        assert Gf.IsClose(transform.TransformDir(Gf.Vec3d(0, 0, -1)),
                          Gf.Vec3d(math.cos(pitch), 0, -math.sin(pitch)), 1e-6)
        assert Gf.IsClose(transform.TransformDir(Gf.Vec3d(1, 0, 0)), Gf.Vec3d(0, -1, 0), 1e-6)

        info = yaml.safe_load((metadata_dir / f"{prefix}_camera_info.yaml").read_text())
        k = info["camera_matrix"]["data"]
        d = info["distortion_coefficients"]["data"]
        lens = "omni:lensdistortion:opencvFisheye"
        assert camera.GetAttribute("omni:lensdistortion:model").Get() == "opencvFisheye"
        assert tuple(camera.GetAttribute(f"{lens}:imageSize").Get()) == (info["image_width"], info["image_height"])
        for field, value in zip(("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"),
                                (k[0], k[4], k[2], k[5], *d), strict=True):
            assert camera.GetAttribute(f"{lens}:{field}").Get() == pytest.approx(value)


def test_lemo_description_cameras():
    asset = get_robot_asset("lemo")
    _assert_description_cameras(Usd.Stage.Open(asset.urdf_or_usd_path), asset)


def test_precise_candidate_camera_hardware():
    asset = get_robot_asset("lemo")
    candidate = Path(asset.urdf_or_usd_path).with_name("LEMO_precise_physx.usd")
    if not candidate.is_file():
        pytest.skip("Optional SDF collision asset has not been generated")
    _assert_description_cameras(Usd.Stage.Open(str(candidate)), asset)
