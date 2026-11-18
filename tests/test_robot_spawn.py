"""生成点局部挂载、PhysX 世界坐标复位；用真实 USD 合成而不启动 Kit。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pxr import Gf, Usd, UsdGeom

from simulation_rl_infra.envs.scene import build_scene_cfg, env_scene_root, resolve_task_scene
from simulation_rl_infra.envs.scene.runtime import SceneRuntime
from simulation_rl_infra.envs.scene import robot_spawn_point_pose


def _set_pose(prim, pos, rot):
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    matrix = Gf.Matrix4d(1.0)
    matrix.SetRotate(Gf.Quatd(rot[3], Gf.Vec3d(*rot[:3])))
    matrix.SetTranslateOnly(Gf.Vec3d(*pos))
    xform.AddTransformOp(opSuffix="testPose").Set(matrix)


def _spawn_stage(spec=None):
    spec = spec or resolve_task_scene("box_flip", robot_asset_id="piper_bi")
    cfg = build_scene_cfg(spec, num_envs=3)
    stage = Usd.Stage.CreateInMemory()
    for index, origin in enumerate(((13.0, 26.0, 0.0), (13.0, 0.0, 0.0), (-13.0, 0.0, 0.0))):
        env = UsdGeom.Xform.Define(stage, f"/World/envs/env_{index}")
        env.AddTranslateOp().Set(origin)
        scene = stage.DefinePrim(env_scene_root(index))
        scene.GetReferences().AddReference(spec.usd_path)
        # UsdFileCfg 会用 init_state 覆盖引用根的变换（源 /World 带 Y=1）。
        _set_pose(scene, cfg.stage.init_state.pos, cfg.stage.init_state.rot)
        for spawn in spec.robot_spawns:
            robot_cfg = getattr(cfg, spawn.name)
            path = spawn.prim_path.replace("{ENV_REGEX_NS}", f"/World/envs/env_{index}")
            robot = stage.DefinePrim(path)
            robot.GetReferences().AddReference(robot_cfg.spawn.usd_path)
            _set_pose(robot, robot_cfg.init_state.pos, robot_cfg.init_state.rot)
    return spec, stage


def test_piper_bases_coincide_with_spawn_points_in_each_environment():
    spec, stage = _spawn_stage()
    cache = UsdGeom.XformCache()
    for spawn in spec.robot_spawns:
        for index in range(3):
            path = spawn.prim_path.replace("{ENV_REGEX_NS}", f"/World/envs/env_{index}")
            robot = stage.GetPrimAtPath(path)
            point_pos = cache.GetLocalToWorldTransform(robot.GetParent()).ExtractTranslation()
            for prim in (robot, stage.GetPrimAtPath(f"{path}/world")):
                assert tuple(cache.GetLocalToWorldTransform(prim).ExtractTranslation()) == pytest.approx(tuple(point_pos))
                np.testing.assert_allclose(
                    cache.GetLocalToWorldTransform(prim),
                    cache.GetLocalToWorldTransform(robot.GetParent()),
                    atol=1e-9,
                )
            assert tuple(UsdGeom.Xformable(robot).GetLocalTransformation().ExtractTranslation()) == pytest.approx((0, 0, 0))
            bases = [
                cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{path}/{side}_base_link")).ExtractTranslation()
                for side in ("left", "right")
            ]
            np.testing.assert_allclose(np.mean(bases, axis=0), point_pos, atol=1e-9)


def test_robot_follows_moved_and_rotated_point_and_parent(tmp_path):
    source = resolve_task_scene("box_flip", "piper").usd_path
    path = tmp_path / "moved_scene.usda"
    authored = Usd.Stage.CreateNew(str(path))
    authored.GetRootLayer().subLayerPaths = [source]
    authored.SetDefaultPrim(authored.GetPrimAtPath("/World"))
    _set_pose(authored.GetPrimAtPath("/World"), (3, -2, 1), (0, 0, 2**-0.5, 2**-0.5))
    _set_pose(authored.GetPrimAtPath("/World/robopoint"), (1, 4, 0.8), (0.5, 0.5, 0.5, 0.5))
    authored.GetRootLayer().Save()

    spec = resolve_task_scene("box_flip", usd_path=path, robot_asset_id="piper_bi")
    expected = UsdGeom.XformCache().GetLocalToWorldTransform(authored.GetPrimAtPath("/World/robopoint"))
    rotation = expected.RemoveScaleShear().ExtractRotationQuat()
    assert spec.robot_spawn.base_pos == pytest.approx(tuple(expected.ExtractTranslation()))
    assert spec.robot_spawn.base_rot == pytest.approx((rotation.GetReal(), *rotation.GetImaginary()))

    _, stage = _spawn_stage(spec)
    cache = UsdGeom.XformCache()
    for index in range(3):
        root = f"{env_scene_root(index)}/robopoint"
        np.testing.assert_allclose(
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{root}/piper/world")),
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root)),
            atol=1e-9,
        )


def test_missing_spawn_point_fails_with_its_path():
    with pytest.raises(ValueError, match="没有机器人生成点.*missing"):
        robot_spawn_point_pose(None, "/World/missing")


class _Robot:
    def __init__(self):
        self.data = SimpleNamespace(
            default_joint_pos=torch.arange(48, dtype=torch.float32).reshape(3, 16),
            default_joint_vel=torch.zeros(3, 16),
            default_root_state=torch.zeros(3, 13),
        )
        self.pose = torch.full((3, 7), -100.0)

    def reset(self, env_ids):
        self.rows = slice(None) if env_ids is None else env_ids

    def write_joint_position_to_sim_index(self, *, position, env_ids):
        assert position.shape == self.data.default_joint_pos[self.rows].shape

    def write_joint_velocity_to_sim_index(self, *, velocity, env_ids):
        assert velocity.shape == self.data.default_joint_vel[self.rows].shape

    def set_joint_position_target(self, target, *, env_ids):
        assert torch.equal(target, self.data.default_joint_pos[self.rows])

    def write_root_pose_to_sim_index(self, *, root_pose, env_ids):
        self.pose[self.rows] = root_pose

    def write_root_velocity_to_sim_index(self, *, root_velocity, env_ids):
        assert root_velocity.shape == self.data.default_root_state[self.rows, 7:].shape


@pytest.mark.parametrize("env_ids", [None, [2, 0], [1], []])
def test_robot_reset_uses_composed_world_poses_and_only_selected_envs(env_ids):
    spec, stage = _spawn_stage()
    runtime = SceneRuntime.__new__(SceneRuntime)
    runtime.num_envs = 3
    runtime.device = "cpu"
    runtime.robot_spawns = spec.robot_spawns
    runtime.robots = {spawn.name: _Robot() for spawn in spec.robot_spawns}
    runtime._capture_robot_poses(stage)
    runtime._reset_robots(env_ids)
    selected = range(3) if env_ids is None else env_ids
    cache = UsdGeom.XformCache()
    for spawn in spec.robot_spawns:
        robot = runtime.robots[spawn.name]
        for index in range(3):
            if index not in selected:
                assert torch.all(robot.pose[index] == -100.0)
                continue
            path = spawn.prim_path.replace("{ENV_REGEX_NS}", f"/World/envs/env_{index}")
            point = stage.GetPrimAtPath(path).GetParent()
            matrix = cache.GetLocalToWorldTransform(point)
            position = matrix.ExtractTranslation()
            rotation = matrix.RemoveScaleShear().ExtractRotationQuat()
            np.testing.assert_allclose(robot.pose[index, :3], position, atol=1e-6)
            np.testing.assert_allclose(robot.pose[index, 3:], (*rotation.GetImaginary(), rotation.GetReal()), atol=1e-6)
        assert torch.count_nonzero(robot.data.default_root_state) == 0
