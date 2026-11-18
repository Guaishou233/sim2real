"""双臂中心距需要同时改变视觉、碰撞和物理约束，且不移动公共基座。"""

import numpy as np
import pytest
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
from simulation_rl_infra.envs.scene import build_scene_cfg, catalog, load_task_config, resolve_task_scene
from simulation_rl_infra.envs.scene.robot_layout import apply_arm_spacing
from simulation_rl_infra.envs.usd_task_env import task_cfg_from_rl
from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg


def _config(tmp_path, monkeypatch, **robot):
    raw = load_task_config("box_flip")
    raw["robot"].update(robot)
    (tmp_path / "box_flip_piper.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(catalog, "TASK_CONFIG_DIR", tmp_path)


@pytest.mark.parametrize("asset_id", ["lemo_bi", "piper_bi"])
def test_spacing_reaches_all_entrypoints_and_serialized_spawner(tmp_path, monkeypatch, asset_id):
    _config(tmp_path, monkeypatch, asset_id=asset_id, arm_spacing=0.9)
    for cfg in (build_teleop_cfg("box_flip"), build_scripted_cfg("box_flip"), task_cfg_from_rl(BoxFlipEnvCfg())):
        assert cfg.robot_spawn.arm_spacing == 0.9
    scene = build_scene_cfg(resolve_task_scene("box_flip"))
    assert scene.to_dict()["robot"]["spawn"]["arm_spacing"] == 0.9
    assert len(scene.robot.spawn.arm_mount_joint_paths) == 2


@pytest.mark.parametrize("value", [0, -0.1, float("nan"), float("inf"), True, "0.9", [0.9]])
def test_invalid_spacing_fails_before_simulation(tmp_path, monkeypatch, value):
    _config(tmp_path, monkeypatch, arm_spacing=value)
    with pytest.raises(ValueError, match="robot.arm_spacing"):
        resolve_task_scene("box_flip")


@pytest.mark.parametrize("robot", [{"asset_id": "piper_uni"}, {"asset_id": "openarm_bi"}, {"mode": "split"}])
def test_unsupported_layout_rejected_explicitly(tmp_path, monkeypatch, robot):
    _config(tmp_path, monkeypatch, arm_spacing=0.9, **robot)
    with pytest.raises(ValueError, match="robot.arm_spacing"):
        resolve_task_scene("box_flip")


@pytest.mark.parametrize("asset_id,native", [("lemo_bi", 0.75), ("piper_bi", 0.32)])
@pytest.mark.parametrize("spacing", [None, 0.6, 0.9])
def test_real_asset_bodies_and_joint_anchors_move_together(asset_id, native, spacing):
    asset = get_robot_asset(asset_id)
    source = Usd.Stage.Open(asset.urdf_or_usd_path)
    source_text = source.GetRootLayer().ExportToString()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    paths = tuple(asset.arm_mount_joint_paths[side] for side in ("left", "right"))
    # 在多个平移、旋转后的环境里验证，避免误把左右臂间距当成世界 Y 偏移。
    for index, position in enumerate(((13, 26, 0.8), (-13, 0, 0.8))):
        root = f"/World/env_{index}/Robot"
        prim = stage.DefinePrim(root)
        prim.GetReferences().AddReference(asset.urdf_or_usd_path)
        pose = UsdGeom.Xformable(prim)
        pose.ClearXformOpOrder()
        pose.AddTranslateOp().Set(position)
        pose.AddOrientOp(opSuffix="testHeading").Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), 130).GetQuat()))
        before = UsdGeom.XformCache()
        bodies = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        old = {p.GetPath(): before.GetLocalToWorldTransform(p) for p in bodies}
        mounts = [UsdPhysics.FixedJoint(stage.GetPrimAtPath(f"{root}/{p}")) for p in paths]
        bases = [j.GetBody1Rel().GetTargets()[0] for j in mounts]
        old_mid = sum((old[p].ExtractTranslation() for p in bases), Gf.Vec3d(0)) / 2
        apply_arm_spacing(stage, root, spacing, paths)
        cache = UsdGeom.XformCache()
        positions = [cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p)).ExtractTranslation() for p in bases]
        assert (positions[0] - positions[1]).GetLength() == pytest.approx(native if spacing is None else spacing)
        np.testing.assert_allclose((positions[0] + positions[1]) / 2, old_mid, atol=1e-8)
        for j in mounts:
            parent = j.GetBody0Rel().GetTargets()[0]
            np.testing.assert_allclose(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent)), old[parent], atol=1e-8)
        # 所有关节两端的世界锚点仍重合：可发现只移网格、漏移扁平连杆或锚点的错误。
        for p in Usd.PrimRange(prim):
            if not p.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(p)
            targets = [rel.GetTargets() for rel in (j.GetBody0Rel(), j.GetBody1Rel())]
            if any(len(t) != 1 for t in targets):
                continue
            anchors = [cache.GetLocalToWorldTransform(stage.GetPrimAtPath(t[0])).Transform(Gf.Vec3d(a.Get()))
                       for t, a in zip(targets, (j.GetLocalPos0Attr(), j.GetLocalPos1Attr()))]
            np.testing.assert_allclose(anchors[0], anchors[1], atol=2e-6, err_msg=str(p.GetPath()))
        for body in bodies:
            path = body.GetPath()
            new = cache.GetLocalToWorldTransform(body)
            np.testing.assert_allclose(new.ExtractRotationMatrix(), old[path].ExtractRotationMatrix(), atol=1e-8)
            if spacing is None:
                np.testing.assert_allclose(new, old[path], atol=1e-8)
        once = stage.GetRootLayer().ExportToString()
        apply_arm_spacing(stage, root, spacing, paths)
        assert stage.GetRootLayer().ExportToString() == once
    assert source.GetRootLayer().ExportToString() == source_text
