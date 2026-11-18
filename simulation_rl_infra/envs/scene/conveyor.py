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
import torch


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


def spawn_conveyor_scene(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Newton imports physics inside InteractiveScene construction, before sim.reset()."""
    from isaaclab.sim.utils import clone
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

    @clone
    def spawn_source(path, source_cfg, translation, orientation):
        prim = spawn_from_usd_file(path, source_cfg.usd_path, source_cfg, translation, orientation)
        prepare_conveyors(prim.GetStage(), path, source=prim)
        return prim

    return spawn_source(prim_path, cfg, translation, orientation)


def cloned_conveyors(stage, roots):
    """Read the original belt geometry and authored velocity after Newton clones the source."""
    from pxr import Usd, UsdGeom

    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    surfaces = []
    for root in roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            velocity = prim.GetCustomDataByKey("simrl:beltVelocity")
            if velocity is not None:
                bounds = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
                surfaces.append(_surface(prim, bounds.GetMin(), bounds.GetMax(), velocity))
    return surfaces


def _surface(prim, mn, mx, velocity):
    path = str(prim.GetPath())
    return ConveyorSurface(prim_path=path, min_xy=(mn[0], mn[1]), max_xy=(mx[0], mx[1]),
                           top_z=mx[2], velocity=tuple(velocity), name=_surface_name(path))


def prepare_conveyors(stage, proxy_roots, *, source=None) -> list[ConveyorSurface]:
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
    for prim in Usd.PrimRange(source or stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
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
        surfaces.append(_surface(prim, mn, mx, velocity))
        if source is not None:
            prim.SetCustomDataByKey("simrl:beltVelocity", velocity)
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
        if part.startswith("ConveyorBelt") and part != "ConveyorBelt":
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
        self._bodies = None
        self._paths = []
        self._enabled = bool(surfaces)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def bind(self, bodies, stage, env_roots) -> None:
        """Capture USD geometry before the first step, with one row per body instance."""
        from pxr import Usd, UsdGeom

        if not self.enabled:
            return
        if not bodies.paths:
            self._enabled = False
            return
        self._bodies = bodies
        self._paths = bodies.paths
        poses = bodies.initial_poses
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        offsets, halves = [], []
        for path in self._paths:
            prim = stage.GetPrimAtPath(path)
            # Measure in the rigid body's frame, keeping USD scale in the geometry.
            bound = bbox.ComputeWorldBound(prim)
            body_to_world = xforms.GetLocalToWorldTransform(prim).RemoveScaleShear()
            bound.Transform(body_to_world.GetInverse())
            bounds = bound.ComputeAlignedRange()
            offsets.append(tuple(bounds.GetMidpoint()))
            halves.append(tuple((bounds.GetMax() - bounds.GetMin()) * 0.5))
        self._local_offsets = poses.new_tensor(offsets)
        self._local_half = poses.new_tensor(halves)
        # Every cloned environment has the same set of belts. Match by path so order
        # of USD traversal cannot couple bodies to belts in a different environment.
        belts_by_env = [[i for i, s in enumerate(self.surfaces) if s.prim_path.startswith(root + "/")]
                        for root in env_roots]
        width = max(map(len, belts_by_env), default=0)
        if width == 0:
            raise ValueError("传送带路径与绑定的环境根不匹配")
        candidates = [ids + [-1] * (width - len(ids)) for ids in belts_by_env]
        self._candidates = torch.tensor(candidates, dtype=torch.long, device=poses.device).repeat(len(bodies.assets), 1)
        self._min = poses.new_tensor([s.min_xy for s in self.surfaces])
        self._max = poses.new_tensor([s.max_xy for s in self.surfaces])
        self._top = poses.new_tensor([s.top_z for s in self.surfaces])
        self._velocity = poses.new_tensor([s.velocity[:2] for s in self.surfaces])
        self._lateral_axes = (self._velocity[:, 0].abs() >= self._velocity[:, 1].abs()).long()
        centers, extents = self._geometry(poses)
        inside, supported = self._on_surfaces(centers, extents)
        self._surface_of = self._first_surface(inside & supported)
        self._hold_rotations = poses[:, 3:].clone()
        self._hold_xy = poses[:, :2].clone()
        self._initial_surface_of = self._surface_of.clone()
        self._initial_poses = poses
        self._settled = torch.zeros_like(self._surface_of)
        self._last_set = torch.zeros_like(self._hold_xy)

    def _geometry(self, poses):
        from isaaclab.utils.math import matrix_from_quat

        rotation = matrix_from_quat(poses[:, 3:])
        centers = poses[:, :3] + (rotation @ self._local_offsets.unsqueeze(-1)).squeeze(-1)
        extents = (rotation.abs() @ self._local_half.unsqueeze(-1)).squeeze(-1)
        return centers, extents

    def _on_surfaces(self, centers, extents):
        ids = self._candidates
        xy = centers[:, None, :2]
        low, high = self._min[ids], self._max[ids]
        top = self._top[ids]
        z = centers[:, 2:3]
        inside = ((xy >= low - 0.02) & (xy <= high + 0.02)).all(-1)
        inside &= (ids >= 0) & (z >= top - 0.05) & (z <= top + 0.30)
        half = extents[:, None, :2]
        supported = ((xy >= low + half) & (xy <= high - half)).all(-1) & (ids >= 0)
        return inside, supported

    def _first_surface(self, mask):
        column = mask.long().argmax(dim=1, keepdim=True)
        first = self._candidates.gather(1, column).flatten()
        return torch.where(mask.any(dim=1), first, -1)

    def status(self) -> list[dict[str, Any]]:
        if not self._paths:
            return []
        return [{"path": path, "engaged": i >= 0, "surface": i,
                 "surface_name": self.surfaces[i].name if i >= 0 else ""}
                for path, i in zip(self._paths, self._surface_of.tolist())]

    def reset_state(self, paths: tuple[str, ...] | None = None) -> None:
        if not self._paths:
            return
        if paths is None:
            rows = slice(None)
        else:
            wanted = set(paths)
            rows = [i for i, path in enumerate(self._paths) if path in wanted]
        self._surface_of[rows] = self._initial_surface_of[rows]
        self._hold_rotations[rows] = self._initial_poses[rows, 3:]
        self._hold_xy[rows] = self._initial_poses[rows, :2]
        self._settled[rows] = 0
        self._last_set[rows] = 0

    def reset_envs(self, env_ids=None):
        if env_ids is None or not self._paths:
            self.reset_state()
            return
        wanted = set(env_ids)
        self.reset_state(tuple(path for i, path in enumerate(self._paths)
                               if i % self._bodies.num_envs in wanted))

    def apply(self, dt: float) -> None:
        """Commit velocities and poses only for instances taken over by a belt."""
        if self._bodies is None:
            return
        poses = self._bodies.poses()
        velocities = self._bodies.velocities()
        centers, extents = self._geometry(poses)
        inside, supported = self._on_surfaces(centers, extents)
        bottom = centers[:, 2] - extents[:, 2]
        old = self._surface_of
        engaged = old >= 0
        current = self._candidates == old[:, None]
        keep = engaged & (inside & current).any(dim=1)
        keep &= bottom <= self._top[old] + HANDOFF_RELEASE_LIFT
        dot = (poses[:, 3:] * self._hold_rotations).sum(-1).abs()
        keep &= dot >= math.cos(HANDOFF_RELEASE_ROTATION / 2)

        settled = velocities[:, 2].abs() <= HANDOFF_MAX_VERTICAL_SPEED
        settled &= torch.linalg.vector_norm(velocities[:, 3:], dim=-1) <= HANDOFF_MAX_ANGULAR_SPEED
        resting = supported & ((bottom[:, None] - self._top[self._candidates]).abs() <= HANDOFF_BOTTOM_TOLERANCE)
        candidate = self._first_surface(resting)
        self._settled = torch.where(~engaged & settled & (candidate >= 0), self._settled + 1, 0)
        acquire = self._settled >= HANDOFF_SETTLE_STEPS
        self._settled.masked_fill_(acquire, 0)
        self._surface_of = torch.where(keep, old, torch.where(acquire, candidate, -1))
        self._hold_rotations = torch.where(acquire[:, None], poses[:, 3:], self._hold_rotations)
        self._hold_xy = torch.where(acquire[:, None], poses[:, :2], self._hold_xy)

        active = self._surface_of >= 0
        surface = self._surface_of.clamp_min(0)
        locked = active & (supported & (self._candidates == surface[:, None])).any(dim=1)
        target = self._velocity[surface]
        loss = torch.where(keep[:, None] & (self._last_set > 0), self._last_set - velocities[:, :2], 0)
        # poses() and velocities() return independent batched tensors.
        velocities[:, :2] = target + loss
        self._last_set = torch.where(active[:, None], velocities[:, :2], 0)
        velocities[locked, 3:] = 0
        self._bodies.write(active, velocities=velocities)
        if self.lock_rotation:
            poses[:, 3:] = self._hold_rotations
        if self.lock_lateral:
            axis = self._lateral_axes[surface, None]
            poses.scatter_(1, axis, self._hold_xy.gather(1, axis))
        self._bodies.write(locked, poses=poses)


def _inside(surface: ConveyorSurface, point: tuple[float, float, float]) -> bool:
    margin = 0.02
    if not (surface.min_xy[0] - margin <= point[0] <= surface.max_xy[0] + margin):
        return False
    if not (surface.min_xy[1] - margin <= point[1] <= surface.max_xy[1] + margin):
        return False
    # 碰撞中心在带面之上、且不超过一个箱子的高度
    return surface.top_z - 0.05 <= point[2] <= surface.top_z + 0.30
