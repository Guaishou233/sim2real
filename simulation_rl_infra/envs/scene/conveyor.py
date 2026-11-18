"""传送带模型：把 USD 里的运动学传送带改成静态碰撞 + 运行时切向速度。

背景（Isaac Lab 3 / PhysX GPU 实测）：

- USD 里传送带是「运动学刚体 + Mesh 碰撞 + ``physics:velocity``」；
- 同一个场景在 Isaac Sim GUI（直接 attach PhysX）里，盒子会停在带上并被 0.25 m/s
  带走；
- 走 ``SimulationContext`` 后，运动学 Mesh 在 GPU 下不产生接触；给运动学体加
  ``physics:velocity`` 或 ``PhysxSurfaceVelocityAPI`` 会让它彻底不接触。

因此这里做三件事：

1. 生成阶段把带速度的运动学刚体改成**静态碰撞体**（接触恢复正常）；
2. 每步给**已经被带面接住**的动态刚体一个**切向速度收敛**，复现 GUI 里 0.25 m/s
   的输送；
3. 维护交接（handoff）状态机：机械臂搬运、空中飞行、离开带面时一步都不写，
   盒子落稳到带面上才接管，并以落稳时的位姿为参考（翻过来的盒子不会被回正）。

切向速度只改水平分量，不改竖直速度，也不改质量/摩擦/碰撞。代理是 invisible
的纯碰撞体；接管中的箱子在整块压在带面上时钉住姿态与横向位置，只沿 +Y 平移。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


# 交接（handoff）判据：机械臂把盒子放到带面上之后，盒子必须真的落稳才由带面接管。
# 条件不满足时一步都不写，盒子完全交给物理。
HANDOFF_SETTLE_STEPS = 2  # 连续满足条件的物理步数，避免刚接触、还在弹时接管
HANDOFF_MAX_VERTICAL_SPEED = 0.05  # m/s
HANDOFF_MAX_ANGULAR_SPEED = 0.25  # rad/s
HANDOFF_BOTTOM_TOLERANCE = 0.03  # 盒子底面离带面的允许误差（m）
HANDOFF_RELEASE_LIFT = 0.05  # 底面离带面超过这个量视为被抬起，交还物理（m）
HANDOFF_RELEASE_ROTATION = 0.17  # 已接管后被转动超过这个角度就交还物理（rad，约 10°）


@dataclass(frozen=True)
class ConveyorSurface:
    """一条传送带的接触区域与表面速度。"""

    prim_path: str
    min_xy: tuple[float, float]
    max_xy: tuple[float, float]
    top_z: float
    velocity: tuple[float, float, float]
    name: str = "那speed RLtoken的模型集成到~/Desktop/simplatform_lab3.0/simulation_rl_infra 这个项目有可行性吗？先给我一个你的方案。那/home/ubuntu/Desktop/simplatform_lab3.0/Speed-RLtoken的模型集成到~/Desktop/simplatform_lab3.0/simulation_rl_infra 这个项目只进行模型的强化学习有可行性吗？如果可行先给我一个你的方案，否则给出不行的原因。"


def prepare_conveyors(stage, proxy_roots) -> list[ConveyorSurface]:
    """收集带速度的运动学刚体，并换成静态碰撞代理。

    原来的传送带是「0.01 缩放的网格 + 运动学刚体」，在 PhysX GPU 下既不能接触，
    也不能带速度。这里：

    - 记录表面区域和速度；
    - 关掉刚体自身及其拥有的子网格碰撞（保留外观）；
    - 在未缩放的根下建一个**静态盒体网格代理**（世界坐标、无缩放）；
    - 去掉原来的 RigidBodyAPI。

    只改内存里的 stage（session layer），不写回 USD 文件。
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    roots = [proxy_roots] if isinstance(proxy_roots, str) else list(proxy_roots)
    roots = [str(root).rstrip("/") for root in roots]
    counters: dict[str, int] = {root: 0 for root in roots}
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    surfaces: list[ConveyorSurface] = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if not prim.GetAttribute("physics:kinematicEnabled").Get():
            continue
        velocity = prim.GetAttribute("physics:velocity").Get()
        if velocity is None or all(abs(float(value)) < 1.0e-9 for value in velocity):
            continue
        root = _owner_root(str(prim.GetPath()), roots) if len(roots) > 1 else roots[0]
        if root is None:
            continue
        rng = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        mn, mx = rng.GetMin(), rng.GetMax()
        _spawn_static_proxy(stage, root, counters[root], mn, mx)
        counters[root] += 1
        surfaces.append(
            ConveyorSurface(
                prim_path=str(prim.GetPath()),
                min_xy=(float(mn[0]), float(mn[1])),
                max_xy=(float(mx[0]), float(mx[1])),
                top_z=float(mx[2]),
                velocity=(float(velocity[0]), float(velocity[1]), float(velocity[2])),
                name=_surface_name(str(prim.GetPath())),
            )
        )
        # 刚体可以挂在 Part Xform 上，碰撞则在 Collision 子网格上。
        # 不向没有 CollisionAPI 的父节点写属性，也不能留下子网格与代理重复碰撞。
        for collider in _owned_colliders(prim):
            UsdPhysics.CollisionAPI(collider).CreateCollisionEnabledAttr(False)
        body = UsdPhysics.RigidBodyAPI(prim)
        body.CreateVelocityAttr((0.0, 0.0, 0.0))
        body.CreateKinematicEnabledAttr(False)
        prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    return surfaces


def _owned_colliders(body):
    """包含刚体自身的碰撞，遇到独立子刚体时停止遍历其子树。"""
    from pxr import Usd, UsdPhysics

    colliders = []
    descendants = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
    for prim in descendants:
        if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            descendants.PruneChildren()
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(prim)
    return colliders


def _surface_name(path: str) -> str:
    """从带面网格路径里取出所属传送带的名字（如 ``ConveyorBelt_A06_PR_NVD_01``）。"""
    parts = [part for part in path.split("/") if part]
    for part in reversed(parts[:-1]):
        if part.startswith("ConveyorBelt"):
            return part
    return parts[-1] if parts else path


def _owner_root(path: str, roots: list[str]) -> str | None:
    """返回这个 prim 属于哪个环境根（取最长匹配）。"""
    match: str | None = None
    for root in roots:
        if path == root or path.startswith(root + "/"):
            if match is None or len(root) > len(match):
                match = root
    return match


def _spawn_static_proxy(stage, proxy_root: str, index: int, mn, mx):
    """在未缩放根下建一个世界坐标的静态盒体碰撞代理，返回代理 prim。"""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    path = f"{proxy_root}/ConveyorProxy_{index}"
    thickness = 0.2
    top = float(mx[2])
    hx = (float(mx[0]) - float(mn[0])) / 2.0
    hy = (float(mx[1]) - float(mn[1])) / 2.0
    cz = top - thickness / 2.0
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(
        [
            (-hx, -hy, -thickness / 2), (hx, -hy, -thickness / 2),
            (hx, hy, -thickness / 2), (-hx, hy, -thickness / 2),
            (-hx, -hy, thickness / 2), (hx, -hy, thickness / 2),
            (hx, hy, thickness / 2), (-hx, hy, thickness / 2),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    center = Gf.Vec3d(
        (float(mn[0]) + float(mx[0])) / 2.0,
        (float(mn[1]) + float(mx[1])) / 2.0,
        float(cz),
    )
    # 环境根自带平移（cloner 的 env_origins），所以代理要写回父级局部坐标，
    # 否则环境偏移会被叠加两次，盒子和代理就错位了。
    root_prim = stage.GetPrimAtPath(proxy_root)
    if root_prim.IsValid():
        to_parent = UsdGeom.Xformable(root_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        center = to_parent.Transform(center)
    UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(
        (float(center[0]), float(center[1]), float(center[2]))
    )
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    # 代理只负责碰撞，不参与渲染：设成 invisible，PhysX 仍然照常解析。
    UsdGeom.Imageable(mesh.GetPrim()).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    return mesh.GetPrim()


def _authored_pose(prim) -> tuple[np.ndarray, np.ndarray]:
    """USD 里写好的世界位置与朝向（xyzw）。PhysX 只改 fabric，不动 stage 上的 xform。"""
    from pxr import Usd, UsdGeom

    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    quat = matrix.ExtractRotationQuat()
    imaginary = quat.GetImaginary()
    translation = matrix.ExtractTranslation()
    position = np.array([float(translation[0]), float(translation[1]), float(translation[2])], dtype=np.float32)
    rotation = np.array(
        [float(imaginary[0]), float(imaginary[1]), float(imaginary[2]), float(quat.GetReal())],
        dtype=np.float32,
    )
    return position, rotation


def _authored_rotation(prim) -> np.ndarray:
    """只要 USD 里写好的世界朝向（xyzw）。"""
    return _authored_pose(prim)[1]


def rotate_vector(quat_wxyz: tuple[float, float, float, float], vector: tuple[float, float, float]):
    """用四元数旋转向量。"""
    w, x, y, z = quat_wxyz
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _quat_matrix(quat_xyzw: tuple[float, float, float, float]):
    """``(qx, qy, qz, qw)`` 对应的 3×3 旋转矩阵。"""
    x, y, z, w = quat_xyzw
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _rotate_xyzw(quat_xyzw: tuple[float, float, float, float], vector: tuple[float, float, float]):
    """``rotate_vector`` 收 wxyz；USD / PhysX 视图都是 xyzw。"""
    qx, qy, qz, qw = quat_xyzw
    return rotate_vector((qw, qx, qy, qz), vector)


def _unrotate_xyzw(quat_xyzw: tuple[float, float, float, float], vector: tuple[float, float, float]):
    """反向旋转（四元数共轭），把世界偏移转到刚体局部坐标系。"""
    qx, qy, qz, qw = quat_xyzw
    return rotate_vector((qw, -qx, -qy, -qz), vector)


def _angle_between_xyzw(a, b) -> float:
    """两个朝向之间的夹角（rad），取绝对值避免 q 与 -q 表示同一朝向。"""
    dot = abs(sum(float(x) * float(y) for x, y in zip(a, b)))
    return 2.0 * math.acos(min(1.0, dot))


def _supported(surface: ConveyorSurface, center, hx: float, hy: float) -> bool:
    """箱子的水平投影是否整块落在带面内。"""
    return (
        surface.min_xy[0] + hx <= center[0] <= surface.max_xy[0] - hx
        and surface.min_xy[1] + hy <= center[1] <= surface.max_xy[1] - hy
    )


def initial_surface_index(surfaces: list[ConveyorSurface], center, half_extents) -> int:
    """开局位姿是否已经压在带面上：命中带面的下标，没有则 -1。"""
    for index, surface in enumerate(surfaces):
        if not _inside(surface, center):
            continue
        if _supported(surface, center, float(half_extents[0]), float(half_extents[1])):
            return index
    return -1


class ConveyorModel:
    """带面输送 + 交接（handoff）：只接管「稳稳落在带面上」的刚体。

    每个动态刚体有一个接管状态：

    - **已接管**：按带速沿切向驱动，整块压在带面上时把姿态与横向位置钉在**接管
      那一刻**的位姿上（不是 USD 开局位姿），所以机械臂翻过来放下的盒子不会被
      「回正」；
    - **未接管**：完全交给物理。机械臂搬运、箱子在空中、从上游带尾翻落时都不写
      速度、不写位姿。

    机械臂把盒子放到下游带面之后，盒子要满足「底面贴着带面 + 竖直速度与角速度
    都很小」连续 ``HANDOFF_SETTLE_STEPS`` 步才被接管；被重新拿起（盒心抬高）、
    被在带上转动、或离开带面范围就立刻交还物理。
    """

    def __init__(
        self,
        surfaces: list[ConveyorSurface],
        *,
        lock_rotation: bool = True,
        lock_lateral: bool = True,
    ) -> None:
        self.surfaces = list(surfaces)
        self.lock_rotation = bool(lock_rotation)
        self.lock_lateral = bool(lock_lateral)
        self._lateral_axes = [
            1 if abs(float(surface.velocity[0])) >= abs(float(surface.velocity[1])) else 0
            for surface in self.surfaces
        ]
        self._view: Any = None
        self._paths: list[str] = []
        self._local_offsets: np.ndarray | None = None
        self._local_half: np.ndarray | None = None
        self._half_extents: np.ndarray | None = None
        self._engaged = np.zeros(0, dtype=bool)
        self._surface_of = np.zeros(0, dtype=np.int32)
        self._settled = np.zeros(0, dtype=np.int32)
        self._hold_rotations = np.zeros((0, 4), dtype=np.float32)
        self._hold_lateral = np.zeros(0, dtype=np.float32)
        self._initial_engaged = np.zeros(0, dtype=bool)
        self._initial_surface_of = np.zeros(0, dtype=np.int32)
        self._initial_hold_rotations = np.zeros((0, 4), dtype=np.float32)
        self._initial_hold_lateral = np.zeros(0, dtype=np.float32)
        self._last_set = np.zeros((0, 6), dtype=np.float32)
        self._device = "cuda:0"
        self._enabled = bool(self.surfaces)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def status(self) -> list[dict[str, Any]]:
        """调试/评测用：每个动态刚体当前是否被带面接管。"""
        rows = []
        for index, path in enumerate(self._paths):
            surface_index = int(self._surface_of[index]) if index < self._surface_of.size else -1
            rows.append(
                {
                    "path": path,
                    "engaged": bool(self._engaged[index]) if index < self._engaged.size else False,
                    "surface": surface_index,
                    "surface_name": (
                        self.surfaces[surface_index].name
                        if 0 <= surface_index < len(self.surfaces)
                        else ""
                    ),
                }
            )
        return rows

    def _ensure_state(self, count: int) -> None:
        """没走 ``bind`` 时把状态数组补齐（一律视为未接管）。"""
        if self._engaged.shape[0] == count:
            return
        self._engaged = np.zeros(count, dtype=bool)
        self._surface_of = np.full(count, -1, dtype=np.int32)
        self._settled = np.zeros(count, dtype=np.int32)
        self._hold_rotations = np.zeros((count, 4), dtype=np.float32)
        self._hold_lateral = np.zeros(count, dtype=np.float32)
        self._last_set = np.zeros((count, 6), dtype=np.float32)

    def bind(self, sim, stage, device: str = "cuda:0", exclude_prefixes: tuple[str, ...] = ()) -> None:
        """绑定场景内所有动态刚体，并记录碰撞中心相对刚体原点的偏移。

        ``exclude_prefixes`` 用来跳过由 Articulation 自己管理的机器人刚体。
        开局就压在带面上的刚体直接接管（参考位姿取 USD 开局位姿），其余的从
        「未接管」开始，等机械臂把它放稳到带面上再接。
        """
        from pxr import Usd, UsdGeom, UsdPhysics

        if not self._enabled:
            return
        paths = []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if prim.GetAttribute("physics:kinematicEnabled").Get():
                continue
            path = str(prim.GetPath())
            if exclude_prefixes and path.startswith(exclude_prefixes):
                continue
            paths.append(path)
        if not paths:
            self._enabled = False
            return
        view = sim.physics_sim_view.create_rigid_body_view(paths)
        view_paths = [str(path) for path in view.prim_paths]
        if len(view_paths) != len(paths):
            self._enabled = False
            return
        count = len(view_paths)
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        offsets = np.zeros((count, 3), dtype=np.float32)
        half_extents = np.zeros((count, 3), dtype=np.float32)
        surface_of = np.full(count, -1, dtype=np.int32)
        hold_rotations = np.zeros((count, 4), dtype=np.float32)
        hold_lateral = np.zeros(count, dtype=np.float32)
        for index, path in enumerate(view_paths):
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            bound = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
            center = bound.GetMidpoint()
            low, high = bound.GetMin(), bound.GetMax()
            # 记录箱子自身的包围盒半尺寸：判断「整块箱子是否都压在带面上」用。
            half_extents[index] = (
                (float(high[0]) - float(low[0])) / 2.0,
                (float(high[1]) - float(low[1])) / 2.0,
                (float(high[2]) - float(low[2])) / 2.0,
            )
            position, rotation = _authored_pose(prim)
            world_offset = (
                float(center[0]) - float(position[0]),
                float(center[1]) - float(position[1]),
                float(center[2]) - float(position[2]),
            )
            # 世界偏移转到刚体局部坐标系（开局朝向一般接近单位四元数）
            offsets[index] = _unrotate_xyzw(
                (float(rotation[0]), float(rotation[1]), float(rotation[2]), float(rotation[3])),
                world_offset,
            )
            hold_rotations[index] = rotation
            center_point = (float(center[0]), float(center[1]), float(center[2]))
            surface_index = initial_surface_index(self.surfaces, center_point, half_extents[index])
            surface_of[index] = surface_index
            if surface_index >= 0:
                hold_lateral[index] = float(position[self._lateral_axes[surface_index]])
            else:
                hold_lateral[index] = float(position[0])
        self._view = view
        self._paths = view_paths
        self._local_offsets = offsets
        self._local_half = half_extents.copy()
        self._half_extents = half_extents
        self._engaged = surface_of >= 0
        self._surface_of = surface_of
        self._settled = np.zeros(count, dtype=np.int32)
        self._hold_rotations = hold_rotations
        self._hold_lateral = hold_lateral
        self._initial_engaged = self._engaged.copy()
        self._initial_surface_of = self._surface_of.copy()
        self._initial_hold_rotations = self._hold_rotations.copy()
        self._initial_hold_lateral = self._hold_lateral.copy()
        self._last_set = np.zeros((count, 6), dtype=np.float32)
        self._device = device

    def reset_state(self, paths: tuple[str, ...] | None = None) -> None:
        """把接管状态恢复到开局：上游带面上的箱子重新接管，其余交还物理。

        ``paths`` 只复位指定刚体（多环境里 ``reset(env_ids=...)`` 用）；``None`` 表示全部。
        """
        if self._engaged.size == 0:
            return
        if paths is None:
            rows = np.arange(self._engaged.size)
        else:
            wanted = set(paths)
            rows = np.asarray(
                [index for index, path in enumerate(self._paths) if path in wanted],
                dtype=np.int64,
            )
        if rows.size == 0:
            return
        self._engaged[rows] = self._initial_engaged[rows]
        self._surface_of[rows] = self._initial_surface_of[rows]
        self._hold_rotations[rows] = self._initial_hold_rotations[rows]
        self._hold_lateral[rows] = self._initial_hold_lateral[rows]
        self._settled[rows] = 0
        self._last_set[rows] = 0.0

    def _fully_supported(self, surface: ConveyorSurface, center, index: int) -> bool:
        """箱子是否整块压在带面上（用 USD 包围盒半尺寸判断，不看重心）。"""
        if self._half_extents is None:
            return True
        return _supported(
            surface,
            center,
            float(self._half_extents[index, 0]),
            float(self._half_extents[index, 1]),
        )

    def _body_geometry(self, transforms, index: int) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """当前位姿下的世界包围盒中心与半尺寸（随朝向旋转）。"""
        offsets = self._local_offsets
        halves = self._local_half if self._local_half is not None else self._half_extents
        if offsets is None or halves is None:
            return (
                (float(transforms[index, 0]), float(transforms[index, 1]), float(transforms[index, 2])),
                (0.0, 0.0, 0.0),
            )
        rot = _quat_matrix(
            (
                float(transforms[index, 3]),
                float(transforms[index, 4]),
                float(transforms[index, 5]),
                float(transforms[index, 6]),
            )
        )
        offset = offsets[index]
        half = halves[index]
        center = (
            float(transforms[index, 0]) + rot[0][0] * float(offset[0]) + rot[0][1] * float(offset[1]) + rot[0][2] * float(offset[2]),
            float(transforms[index, 1]) + rot[1][0] * float(offset[0]) + rot[1][1] * float(offset[1]) + rot[1][2] * float(offset[2]),
            float(transforms[index, 2]) + rot[2][0] * float(offset[0]) + rot[2][1] * float(offset[1]) + rot[2][2] * float(offset[2]),
        )
        extent = (
            abs(rot[0][0]) * float(half[0]) + abs(rot[0][1]) * float(half[1]) + abs(rot[0][2]) * float(half[2]),
            abs(rot[1][0]) * float(half[0]) + abs(rot[1][1]) * float(half[1]) + abs(rot[1][2]) * float(half[2]),
            abs(rot[2][0]) * float(half[0]) + abs(rot[2][1]) * float(half[1]) + abs(rot[2][2]) * float(half[2]),
        )
        return center, extent

    def _stays_engaged(self, index: int, center, extent, transforms) -> bool:
        """已接管的刚体是否还在带面上、且没被机械臂插手。"""
        surface = self.surfaces[int(self._surface_of[index])]
        if not _inside(surface, center):
            return False
        # 被提起来：盒子已经离开带面，剩下的路交给物理
        if center[2] - float(extent[2]) > surface.top_z + HANDOFF_RELEASE_LIFT:
            return False
        # 被在带面上转动/翻动：机械臂接管，不能和它抢位姿
        drift = _angle_between_xyzw(transforms[index, 3:7], self._hold_rotations[index])
        if drift > HANDOFF_RELEASE_ROTATION:
            return False
        return True

    def _try_engage(self, index: int, center, extent, transforms, velocities) -> bool:
        """盒子是否已经稳稳落在某条带面上；是则接管并以当前位姿为参考。"""
        if abs(float(velocities[index, 2])) > HANDOFF_MAX_VERTICAL_SPEED:
            self._settled[index] = 0
            return False
        if float(np.linalg.norm(velocities[index, 3:6])) > HANDOFF_MAX_ANGULAR_SPEED:
            self._settled[index] = 0
            return False
        bottom = center[2] - float(extent[2])
        for surface_index, surface in enumerate(self.surfaces):
            if abs(bottom - surface.top_z) > HANDOFF_BOTTOM_TOLERANCE:
                continue
            if not _supported(surface, center, float(extent[0]), float(extent[1])):
                continue
            # 连续若干步都满足才算落稳：机械臂刚接触、箱子还在弹的时候不接管
            self._settled[index] += 1
            if int(self._settled[index]) < HANDOFF_SETTLE_STEPS:
                return False
            self._engage(index, surface_index, transforms)
            return True
        self._settled[index] = 0
        return False

    def _engage(self, index: int, surface_index: int, transforms) -> None:
        """接管：以落稳那一刻的位姿作为锁定参考（可能是翻过来的朝向）。"""
        self._engaged[index] = True
        self._surface_of[index] = surface_index
        self._hold_rotations[index] = transforms[index, 3:7]
        self._hold_lateral[index] = float(transforms[index, self._lateral_axes[surface_index]])
        self._last_set[index] = 0.0
        self._settled[index] = 0

    def _release(self, index: int) -> None:
        """交还物理：不再写速度、不再写位姿。"""
        self._engaged[index] = False
        self._surface_of[index] = -1
        self._settled[index] = 0
        self._last_set[index] = 0.0

    def apply(self, dt: float) -> None:
        """推进交接状态机：只给「已经被带面接住」的刚体写速度与位姿。"""
        del dt  # 速度按绝对值写回，不依赖步长
        if not self._enabled or self._view is None or self._local_offsets is None:
            return
        transforms = _as_numpy(self._view.get_transforms())
        if transforms.shape[0] == 0:
            return
        self._ensure_state(int(transforms.shape[0]))
        velocities = _as_numpy(self._view.get_velocities())
        driven: list[int] = []
        locked: list[int] = []
        for index in range(transforms.shape[0]):
            center, extent = self._body_geometry(transforms, index)
            if self._engaged[index]:
                if not self._stays_engaged(index, center, extent, transforms):
                    self._release(index)
                    continue
            elif not self._try_engage(index, center, extent, transforms, velocities):
                # 还没落稳（机械臂搬运中、空中、刚离开上游带）：一步都不写
                continue
            surface = self.surfaces[int(self._surface_of[index])]
            # 把目标速度提前抛出，经这一步摩擦削减后整步平均落在带速上。
            for axis in (0, 1):
                target = float(surface.velocity[axis])
                loss = float(self._last_set[index, axis]) - float(velocities[index, axis])
                value = target + loss if self._last_set[index, axis] > 0.0 else target
                velocities[index, axis] = value
                self._last_set[index, axis] = value
            # 带面摩擦还会长出绕 Z 的角速度：只清速度仍会一点点转过去，
            # 所以整块压在带面上时连带把角速度清掉、姿态与横向写回接管时的值。
            # 只有整块箱子都压住带面时才锁：重心一过带边物理要把它翻下去，
            # 这时再写回参考朝向就会出现「瞬间回正」的跳变。
            if _supported(surface, center, float(extent[0]), float(extent[1])):
                velocities[index, 3:6] = 0.0
                locked.append(index)
            driven.append(index)
        if not driven:
            return
        indices = np.asarray(driven, dtype=np.uint32)
        # 底层 PhysX 张量后端要求传全量数组 + 索引：行长必须等于刚体总数。
        _set_state(self._view, "set_velocities", velocities, indices, self._device)
        if not locked:
            return
        if self.lock_rotation:
            for index in locked:
                transforms[index, 3:7] = self._hold_rotations[index]
        if self.lock_lateral:
            for index in locked:
                axis = self._lateral_axes[int(self._surface_of[index])]
                transforms[index, axis] = self._hold_lateral[index]
        locked_indices = np.asarray(locked, dtype=np.uint32)
        _set_state(self._view, "set_transforms", transforms, locked_indices, self._device)


def _inside(surface: ConveyorSurface, point: tuple[float, float, float]) -> bool:
    margin = 0.02
    if not (surface.min_xy[0] - margin <= point[0] <= surface.max_xy[0] + margin):
        return False
    if not (surface.min_xy[1] - margin <= point[1] <= surface.max_xy[1] + margin):
        return False
    # 碰撞中心在带面之上、且不超过一个箱子的高度
    return surface.top_z - 0.05 <= point[2] <= surface.top_z + 0.30


def _as_numpy(values) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    elif hasattr(values, "numpy") and not isinstance(values, np.ndarray):
        values = values.numpy()
    return np.array(values, dtype=np.float32, copy=True)


def _set_state(view, method: str, values: np.ndarray, indices: np.ndarray, device: str = "cuda:0") -> None:
    """写刚体状态。warp 前端只收 ``wp.array``，torch/numpy 前端收 ndarray。"""
    setter = getattr(view, method)
    try:
        setter(values, indices)
        return
    except TypeError:
        pass
    import warp as wp

    warp_device = device if device.startswith("cuda") else "cpu"
    setter(
        wp.array(np.ascontiguousarray(values, dtype=np.float32), dtype=wp.float32, device=warp_device),
        wp.array(np.ascontiguousarray(indices, dtype=np.uint32), dtype=wp.uint32, device=warp_device),
    )
