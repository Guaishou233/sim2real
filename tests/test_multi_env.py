"""多环境：场景克隆、传送带代理、环境号归一。不启动仿真。"""

from __future__ import annotations

import pytest
from pxr import Usd, UsdGeom

from simulation_rl_infra.envs.scene import (
    as_env_ids,
    build_scene_cfg,
    default_env_spacing,
    env_scene_root,
    env_scene_roots,
    prepare_conveyors,
    resolve_scene_usd,
    resolve_task_scene,
    scene_footprint,
)
from simulation_rl_infra.tasks.box_flip.score import scene_box_paths


def _multi_env_stage(num_envs: int, spacing: float = 3.0) -> Usd.Stage:
    """把 ConveyorBelt.usd 引用到多个 env 根下，模拟 InteractiveScene 的克隆。"""
    stage = Usd.Stage.CreateInMemory()
    source = str(resolve_scene_usd(None))
    for index in range(num_envs):
        # 每环境一个父节点承载间距，场景引用挂在它的子节点上（和 cloner 一致）
        origin = UsdGeom.Xform.Define(stage, f"/World/envs/env_{index}")
        origin.AddTranslateOp().Set((0.0, spacing * index, 0.0))
        prim = stage.DefinePrim(env_scene_root(index))
        prim.GetReferences().AddReference(source)
    return stage


def test_env_roots_and_env_ids() -> None:
    assert env_scene_roots(2) == (
        "/World/envs/env_0/ConveyorBelt",
        "/World/envs/env_1/ConveyorBelt",
    )
    assert as_env_ids(None, 4) is None
    assert as_env_ids(2, 4) == [2]
    assert as_env_ids(slice(1, 3), 4) == [1, 2]
    assert as_env_ids([0, 3], 4) == [0, 3]


def test_scene_cfg_scales_to_many_envs() -> None:
    spec = resolve_task_scene("box_flip", "piper")
    assert build_scene_cfg(spec, num_envs=4).num_envs == 4
    assert build_scene_cfg(spec, num_envs=1).num_envs == 1
    with pytest.raises(ValueError):
        build_scene_cfg(spec, num_envs=0)


def test_default_spacing_fits_the_whole_scene() -> None:
    """整份 USD 都是克隆对象，间距必须容得下整个仓库，不能只容下传送带。"""
    size_x, size_y = scene_footprint()
    assert size_x > 20.0 and size_y > 20.0
    assert default_env_spacing() > max(size_x, size_y)
    spec = resolve_task_scene("box_flip", "piper")
    assert build_scene_cfg(spec, num_envs=4).env_spacing == pytest.approx(default_env_spacing())
    assert build_scene_cfg(spec, num_envs=4, env_spacing=40.0).env_spacing == pytest.approx(40.0)


def test_prepare_conveyors_builds_one_proxy_set_per_env() -> None:
    roots = env_scene_roots(2)
    stage = _multi_env_stage(2)
    surfaces = prepare_conveyors(stage, roots)

    assert len(surfaces) == 12
    per_env = {root: [item for item in surfaces if item.prim_path.startswith(root)] for root in roots}
    assert all(len(items) == 6 for items in per_env.values())
    # 第二个环境整体沿 +Y 平移了一个 env_spacing
    for first, second in zip(
        sorted(per_env[roots[0]], key=lambda item: item.prim_path),
        sorted(per_env[roots[1]], key=lambda item: item.prim_path),
    ):
        assert second.min_xy[0] == pytest.approx(first.min_xy[0])
        assert second.min_xy[1] == pytest.approx(first.min_xy[1] + 3.0)
        assert second.top_z == pytest.approx(first.top_z)

    for root in roots:
        for index in range(len(per_env[root])):
            assert stage.GetPrimAtPath(f"{root}/ConveyorProxy_{index}").IsValid()


def test_box_paths_cover_every_env() -> None:
    suffixes = scene_box_paths("")
    paths = [path for root in env_scene_roots(3) for path in scene_box_paths(root)]
    assert len(paths) == 3 * len(suffixes)
    assert len(set(paths)) == len(paths)
    for root in env_scene_roots(3):
        assert all(root + suffix in paths for suffix in suffixes)
