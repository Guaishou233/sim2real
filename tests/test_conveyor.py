"""传送带：静态碰撞代理 + 运行时切向速度。不启动仿真。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs.scene import (
    ConveyorModel,
    ConveyorSurface,
    prepare_conveyors,
    resolve_scene_usd,
    rotate_vector,
)
from simulation_rl_infra.envs.scene.conveyor import (
    HANDOFF_SETTLE_STEPS,
    _authored_rotation,
    _inside,
    initial_surface_index,
)

ROOT = Path(__file__).resolve().parents[1]
BELTS = {
    "/World/ConveyorBelt_A09_PR_NVD_01/Geometry/SM_ConveyorBelt_A09_Belt_01",
    "/World/ConveyorBelt_A06_PR_NVD_01/Geometry/SM_ConveyorBelt_A06_Belt_01",
}
PROXY_ROOT = "/World/envs/env_0/ConveyorBelt"


def _open_stage() -> Usd.Stage:
    return Usd.Stage.Open(str(resolve_scene_usd(None)))


def test_rotate_vector_matches_quaternion_rotation() -> None:
    identity = (1.0, 0.0, 0.0, 0.0)
    assert rotate_vector(identity, (1.0, 2.0, 3.0)) == pytest.approx((1.0, 2.0, 3.0))
    # 绕 +Z 转 90°：(1,0,0) -> (0,1,0)
    half = math.sqrt(0.5)
    ninety = (half, 0.0, 0.0, half)
    assert rotate_vector(ninety, (1.0, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)


def test_inside_uses_belt_top_and_minor_margin() -> None:
    surface = ConveyorSurface(
        prim_path="/belt",
        min_xy=(1.0, -2.0),
        max_xy=(2.0, -1.0),
        top_z=0.808,
        velocity=(0.0, 0.25, 0.0),
    )
    assert _inside(surface, (1.5, -1.5, 0.808))
    # 允许 2 cm 的水平边缘容差
    assert _inside(surface, (2.015, -1.5, 0.808))
    assert not _inside(surface, (2.5, -1.5, 0.808))
    # 远离带面高度的点不算
    assert not _inside(surface, (1.5, -1.5, 0.2))
    assert not _inside(surface, (1.5, -1.5, 1.5))


def test_prepare_conveyors_turns_belts_into_static_proxies() -> None:
    stage = _open_stage()
    surfaces = prepare_conveyors(stage, PROXY_ROOT)

    assert {surface.prim_path for surface in surfaces} == BELTS
    assert all(surface.velocity == pytest.approx((0.0, 0.25, 0.0)) for surface in surfaces)
    # 当前 USD 的下游带面比上游低，不再假定两条带都在同一高度。
    expected_tops = {"ConveyorBelt_A09_PR_NVD_01": 0.80805, "ConveyorBelt_A06_PR_NVD_01": 0.72249}
    assert all(surface.top_z == pytest.approx(expected_tops[surface.name], abs=1e-3) for surface in surfaces)

    for surface in surfaces:
        prim = stage.GetPrimAtPath(surface.prim_path)
        # 去掉运动学刚体（GPU 下运动学 Mesh 不产生接触）
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not prim.GetAttribute("physics:kinematicEnabled").Get()
        assert prim.GetAttribute("physics:velocity").Get() == pytest.approx((0.0, 0.0, 0.0))
        assert prim.GetAttribute("physics:collisionEnabled").Get() is False

    for index in range(len(surfaces)):
        proxy = stage.GetPrimAtPath(f"{PROXY_ROOT}/ConveyorProxy_{index}")
        assert proxy.IsValid()
        assert proxy.HasAPI(UsdPhysics.CollisionAPI)
        approx = UsdPhysics.MeshCollisionAPI(proxy).GetApproximationAttr().Get()
        assert approx == "convexHull"
        # 代理只负责碰撞，视口里不可见
        assert UsdGeom.Imageable(proxy).GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
        # 代理是静态的：没有刚体 API，且没有缩放
        assert not proxy.HasAPI(UsdPhysics.RigidBodyAPI)
        world = UsdGeom.Xformable(proxy).GetLocalTransformation()
        assert world.ExtractTranslation()[2] == pytest.approx(surfaces[index].top_z - 0.1, abs=1e-4)

    # 代理不再被当成传送带重复处理
    assert len(prepare_conveyors(stage, PROXY_ROOT)) == 0


def test_conveyor_model_is_inert_without_surfaces() -> None:
    model = ConveyorModel([])
    assert model.enabled is False
    assert model.lock_rotation is True
    assert model.lock_lateral is True
    model.reset_state()
    model.apply(1.0 / 60.0)
    model.bind(None, _open_stage())
    assert model.enabled is False
    loose = ConveyorModel([], lock_rotation=False, lock_lateral=False)
    assert loose.lock_rotation is False
    assert loose.lock_lateral is False


def test_authored_rotation_reads_usd_pose() -> None:
    stage = _open_stage()
    prim = stage.GetPrimAtPath("/World/longbox_a10")
    assert _authored_rotation(prim) == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)


def test_fully_supported_requires_the_whole_box_on_the_belt() -> None:
    surface = ConveyorSurface(
        prim_path="/belt",
        min_xy=(1.0, -2.0),
        max_xy=(2.0, -1.0),
        top_z=0.808,
        velocity=(0.0, 0.25, 0.0),
    )
    model = ConveyorModel([surface])
    model._half_extents = np.array([[0.05, 0.10, 0.05]], dtype=np.float32)
    assert model._fully_supported(surface, (1.5, -1.5, 0.808), 0)
    # 中心离带边不足半个箱长：箱子已经悬空，不能锁姿态，否则会「回正」
    assert not model._fully_supported(surface, (1.5, -1.05, 0.808), 0)
    assert not model._fully_supported(surface, (1.5, -1.95, 0.808), 0)
    assert not model._fully_supported(surface, (1.02, -1.5, 0.808), 0)


# ----------------------------------------------------------------------
# 交接（handoff）：机械臂放下之前不碰盒子，落稳之后才随带移动
# ----------------------------------------------------------------------

BELT = ConveyorSurface(
    prim_path="/World/ConveyorBelt_A06_PR_NVD_01/Geometry/SM_ConveyorBelt_A06_Belt_01",
    min_xy=(1.72, -6.25),
    max_xy=(2.62, -4.25),
    top_z=0.808,
    velocity=(0.0, 0.25, 0.0),
    name="ConveyorBelt_A06_PR_NVD_01",
)
# longbox 的刚体原点在盒子底面，包围盒中心在原点上方 0.078。
BOX_HALF = (0.078, 0.129, 0.078)
BOX_OFFSET = (0.0, 0.0, 0.078)
FLIPPED = (0.0, 1.0, 0.0, 0.0)  # 绕 Y 转 180°：翻过来的盒子


class _FakeRigidBodyView:
    """最小刚体视图：只实现 ``ConveyorModel.apply`` 用到的读写。"""

    def __init__(self, transforms, velocities=None) -> None:
        self.transforms = np.asarray(transforms, dtype=np.float32).copy()
        self.velocities = (
            np.zeros((len(self.transforms), 6), dtype=np.float32)
            if velocities is None
            else np.asarray(velocities, dtype=np.float32).copy()
        )
        self.velocity_writes: list[np.ndarray] = []
        self.transform_writes: list[np.ndarray] = []

    def get_transforms(self):
        return self.transforms.copy()

    def get_velocities(self):
        return self.velocities.copy()

    def set_velocities(self, values, indices):
        rows = np.asarray(indices)
        self.velocity_writes.append(rows.copy())
        self.velocities[rows] = np.asarray(values, dtype=np.float32)[rows]

    def set_transforms(self, values, indices):
        rows = np.asarray(indices)
        self.transform_writes.append(rows.copy())
        self.transforms[rows] = np.asarray(values, dtype=np.float32)[rows]


def _pose(x: float, y: float, z: float, quat=(0.0, 0.0, 0.0, 1.0)) -> list[float]:
    return [x, y, z, quat[0], quat[1], quat[2], quat[3]]


def _box_model(transforms, *, engaged: bool = False) -> ConveyorModel:
    model = ConveyorModel([BELT])
    model._view = _FakeRigidBodyView(transforms)
    count = len(transforms)
    model._paths = [f"/World/envs/env_0/ConveyorBelt/longbox_{index}" for index in range(count)]
    model._local_offsets = np.tile(BOX_OFFSET, (count, 1)).astype(np.float32)
    model._local_half = np.tile(BOX_HALF, (count, 1)).astype(np.float32)
    model._half_extents = model._local_half.copy()
    model._engaged = np.full(count, engaged, dtype=bool)
    model._surface_of = np.full(count, 0 if engaged else -1, dtype=np.int32)
    model._settled = np.zeros(count, dtype=np.int32)
    model._hold_rotations = np.asarray([row[3:7] for row in transforms], dtype=np.float32)
    model._hold_lateral = np.asarray([row[0] for row in transforms], dtype=np.float32)
    model._initial_engaged = model._engaged.copy()
    model._initial_surface_of = model._surface_of.copy()
    model._initial_hold_rotations = model._hold_rotations.copy()
    model._initial_hold_lateral = model._hold_lateral.copy()
    model._last_set = np.zeros((count, 6), dtype=np.float32)
    return model


def test_handoff_leaves_a_carried_box_to_physics() -> None:
    """机械臂还托着（或箱子在空中）时，模型一步都不能写。"""
    model = _box_model([_pose(2.1, -5.5, 0.95)])
    for _ in range(5):
        model.apply(1.0 / 60.0)

    view = model._view
    assert view.velocity_writes == []
    assert view.transform_writes == []
    assert model.status()[0]["engaged"] is False


def test_handoff_carries_the_box_only_after_it_rests() -> None:
    model = _box_model([_pose(2.1, -5.5, 0.808)])
    view = model._view
    for _ in range(HANDOFF_SETTLE_STEPS - 1):
        model.apply(1.0 / 60.0)
    # 还没连续落稳够步数：仍然不写
    assert view.velocity_writes == []

    model.apply(1.0 / 60.0)
    assert model.status()[0]["engaged"] is True
    assert model.status()[0]["surface_name"] == "ConveyorBelt_A06_PR_NVD_01"
    assert view.velocities[0, 1] == pytest.approx(0.25)
    assert view.transform_writes[-1].tolist() == [0]


def test_handoff_keeps_the_pose_the_arm_placed() -> None:
    """翻过来放下的盒子沿用落稳时的朝向与横向位置，不会被「回正」。"""
    # 翻转后原点在盒子上表面：0.808 + 0.156
    model = _box_model([_pose(2.05, -5.5, 0.964, FLIPPED)])
    view = model._view
    for _ in range(HANDOFF_SETTLE_STEPS):
        model.apply(1.0 / 60.0)

    assert model.status()[0]["engaged"] is True
    assert view.transforms[0, 3:7] == pytest.approx(FLIPPED)
    assert view.transforms[0, 0] == pytest.approx(2.05)
    # 输送方向照常是带速
    assert view.velocities[0, 1] == pytest.approx(0.25)


def test_handoff_releases_a_box_the_arm_lifts_again() -> None:
    model = _box_model([_pose(2.1, -5.5, 0.808)], engaged=True)
    view = model._view
    model.apply(1.0 / 60.0)
    assert view.velocity_writes

    # 机械臂把盒子提起来：立刻交还物理
    view.transforms[0, 2] = 0.88
    writes_before = len(view.velocity_writes)
    model.apply(1.0 / 60.0)
    assert len(view.velocity_writes) == writes_before
    assert model.status()[0]["engaged"] is False

    # 还在手上，不能被重新接管
    model.apply(1.0 / 60.0)
    assert len(view.velocity_writes) == writes_before
    assert model.status()[0]["engaged"] is False


def test_handoff_releases_a_box_that_leaves_the_belt() -> None:
    model = _box_model([_pose(2.1, -5.5, 0.808)], engaged=True)
    view = model._view
    # 被带到带尾之外
    view.transforms[0, 1] = -4.15
    writes_before = len(view.velocity_writes)
    model.apply(1.0 / 60.0)
    assert len(view.velocity_writes) == writes_before
    assert model.status()[0]["engaged"] is False


def test_handoff_releases_a_box_being_rotated_on_the_belt() -> None:
    """机械臂在带面上翻箱子时不能和被它抢位姿。"""
    model = _box_model([_pose(2.1, -5.5, 0.808)], engaged=True)
    view = model._view
    model.apply(1.0 / 60.0)
    writes_before = len(view.velocity_writes)

    half = math.radians(10.0)
    view.transforms[0, 3:7] = (0.0, 0.0, math.sin(half), math.cos(half))  # 绕 Z 转 20°
    model.apply(1.0 / 60.0)
    assert len(view.velocity_writes) == writes_before
    assert model.status()[0]["engaged"] is False


def test_reset_state_restores_the_initial_handoff_state() -> None:
    model = _box_model([_pose(2.1, -5.5, 0.808)], engaged=True)
    model.apply(1.0 / 60.0)
    model._hold_lateral[0] = 1.0
    model._settled[0] = 3

    model.reset_state()

    assert model._engaged.tolist() == [True]
    assert model._surface_of.tolist() == [0]
    assert float(model._hold_lateral[0]) == pytest.approx(2.1)
    assert int(model._settled[0]) == 0
    assert float(model._last_set[0, 1]) == 0.0


def test_reset_state_can_target_specific_bodies() -> None:
    """多环境里只复位被 reset 的那个环境。"""
    model = _box_model([_pose(2.1, -5.5, 0.808), _pose(2.2, -4.8, 0.808)], engaged=True)
    model.apply(1.0 / 60.0)
    model._hold_lateral[:] = 1.0

    model.reset_state((model._paths[1],))

    assert float(model._hold_lateral[0]) == pytest.approx(1.0)
    assert float(model._hold_lateral[1]) == pytest.approx(2.2)

    model.reset_state(())
    assert float(model._hold_lateral[0]) == pytest.approx(1.0)

    model.reset_state()
    assert float(model._hold_lateral[0]) == pytest.approx(2.1)


def test_initial_surface_index_only_matches_boxes_starting_on_a_belt() -> None:
    a09 = ConveyorSurface(
        prim_path="/World/ConveyorBelt_A09_PR_NVD_01/Geometry/SM_ConveyorBelt_A09_Belt_01",
        min_xy=(1.73, -11.31),
        max_xy=(2.63, -7.34),
        top_z=0.808,
        velocity=(0.0, 0.25, 0.0),
        name="ConveyorBelt_A09_PR_NVD_01",
    )
    # 三只 longbox 的开局包围盒中心就在上游带面上
    assert initial_surface_index([a09, BELT], (2.12, -10.59, 0.919), BOX_HALF) == 0
    # 两条带之间的空档
    assert initial_surface_index([a09, BELT], (2.1, -7.0, 0.919), BOX_HALF) == -1


def test_prepare_conveyors_names_the_two_belts() -> None:
    surfaces = prepare_conveyors(_open_stage(), PROXY_ROOT)
    assert {surface.name for surface in surfaces} == {
        "ConveyorBelt_A09_PR_NVD_01",
        "ConveyorBelt_A06_PR_NVD_01",
    }
