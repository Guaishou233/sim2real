"""共享任务碰撞设置覆盖资产默认值，并在基座锚点迁移后保留。"""

from pathlib import Path

import pytest
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
from simulation_rl_infra.envs.scene import build_scene_cfg, catalog, load_task_config, resolve_task_scene
from simulation_rl_infra.envs.scene.robot_mounts import prepare_robot_mounts
from simulation_rl_infra.envs.scene.robot_collisions import prepare_robot_collision_filters
from simulation_rl_infra.envs.scene.runtime import SceneRuntime
from simulation_rl_infra.envs.usd_task_env import task_cfg_from_rl
from simulation_rl_infra.robots import get_articulation_cfg, get_robot_asset
from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg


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
def test_lemo_collision_setting_survives_mount_root_relocation(tmp_path, monkeypatch, enabled):
    from isaaclab.sim.schemas import apply_articulation_root_properties

    raw = load_task_config("box_flip")
    raw["robot"]["self_collisions"] = enabled
    (tmp_path / "box_flip_piper.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(catalog, "TASK_CONFIG_DIR", tmp_path)
    cfg = build_scene_cfg(resolve_task_scene("box_flip"))
    stage = Usd.Stage.CreateInMemory()
    root = "/World/Robot"
    stage.DefinePrim(root).GetReferences().AddReference(cfg.robot.spawn.usd_path)
    source_root = stage.GetPrimAtPath(f"{root}/Geometry/base_link")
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
                actual_pairs.append((prim.GetParent().GetName(), target.GetParent().GetName()))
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


@pytest.mark.parametrize("filename", ["LEMO.usd", "LEMO_precise_physx.usd"])
def test_wrist_hardware_protects_the_optical_center_and_clears_its_view(filename):
    asset = get_robot_asset("lemo")
    stage = Usd.Stage.Open(str(Path(asset.urdf_or_usd_path).with_name(filename)))
    cache = UsdGeom.XformCache()
    for side in ("left", "right"):
        cam = asset.camera_calibrations[f"{side}_wrist"]
        origin = Gf.Vec3d(*cam["position"])
        x, y, z, w = cam["rotation_xyzw"]
        forward = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z))).TransformDir(Gf.Vec3d(0, 0, 1))
        wrist = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendPath(asset.ee_prim_path(side)))
        assert wrist.HasAPI(UsdPhysics.RigidBodyAPI)
        for name in ("CameraBracket", "CameraHousing", "CameraLensGuard"):
            prim = wrist.GetChild(name)
            assert prim.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        guard = UsdGeom.Sphere(wrist.GetChild("CameraLensGuard"))
        transform, _ = cache.ComputeRelativeTransform(guard.GetPrim(), wrist)
        assert Gf.IsClose(transform.ExtractTranslation(), origin, 1e-7)
        assert guard.GetRadiusAttr().Get() > cam.get("clipping_range", (0.01, 50.0))[0]
        assert guard.ComputeVisibility() == UsdGeom.Tokens.invisible
        for name in ("CameraBracket", "CameraHousing", "CameraLensBarrel"):
            shape = UsdGeom.Boundable(wrist.GetChild(name))
            assert shape.ComputeVisibility() == UsdGeom.Tokens.inherited
            # Check all corners in the wrist frame, including the inclined mounting bracket.
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(shape, Usd.TimeCode.Default())
            bounds = Gf.Range3d(*(Gf.Vec3d(v) for v in extent))
            transform, _ = cache.ComputeRelativeTransform(shape.GetPrim(), wrist)
            assert all(Gf.Dot(transform.Transform(bounds.GetCorner(i)) - origin, forward) < 0 for i in range(8))
