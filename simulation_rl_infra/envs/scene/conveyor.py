"""Drive flat belt colliders before the physics step. The solver transports cargo by contact."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import numpy as np

# Effective mass and depth of the driven support, independent of cargo mass.
PLATE_MASS_KG = 100.0
PLATE_THICKNESS_M = 0.20
# Fixed support panels in the USD can sit just 3 mm below the belt surface.
NEWTON_CONTACT_MARGIN_M = 0.005


@dataclass(frozen=True)
class ConveyorSurface:
    prim_path: str
    min_xy: tuple[float, float]
    max_xy: tuple[float, float]
    top_z: float
    velocity: tuple[float, float, float]
    name: str = ""
    proxy_path: str = ""


def _belt_prims(root):
    from pxr import Usd, UsdPhysics

    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        body = UsdPhysics.RigidBodyAPI(prim)
        if body.GetRigidBodyEnabledAttr().Get() and body.GetKinematicEnabledAttr().Get():
            velocity = body.GetVelocityAttr().Get()
            if velocity and any(abs(v) > 1.e-9 for v in velocity):
                yield prim


def configure_conveyors(cfg, usd_path, *, kinematic: bool):
    """Register belt plates separately from task objects, before InteractiveScene is constructed."""
    from isaaclab.assets import RigidObjectCfg
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    bindings = {}
    for index, _ in enumerate(_belt_prims(stage.GetDefaultPrim())):
        suffix = f"/ConveyorProxy_{index}"
        key = f"conveyor_plate_{index}"
        setattr(cfg, key, RigidObjectCfg(prim_path=cfg.stage.prim_path + suffix, spawn=None))
        bindings[suffix] = key
    if bindings:
        cfg.stage.spawn.func = partial(spawn_conveyor_scene, kinematic=kinematic)
    return bindings


def spawn_conveyor_scene(prim_path, cfg, translation=None, orientation=None, *, kinematic=False, **kwargs):
    """Prepare the source environment before either backend clones/imports the physics model."""
    from isaaclab.sim.utils import clone
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

    @clone
    def spawn_source(path, source_cfg, translation, orientation):
        prim = spawn_from_usd_file(path, source_cfg.usd_path, source_cfg, translation, orientation)
        prepare_conveyors(prim.GetStage(), path, kinematic=kinematic)
        return prim

    return spawn_source(prim_path, cfg, translation, orientation)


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


def _plate_geometry(prim, colliders, bbox, xforms, velocity):
    """Fit the horizontal rectangle in belt coordinates, including diagonally authored meshes."""
    from pxr import UsdGeom

    direction = np.array(velocity[:2], dtype=float)
    horizontal_speed = np.linalg.norm(direction)
    if horizontal_speed < 1.e-9 or abs(velocity[2]) > 1.e-6:
        raise ValueError(f"Expected a horizontal conveyor velocity at {prim.GetPath()}, got {velocity}")
    direction /= horizontal_speed
    across = np.array([-direction[1], direction[0]])
    axes = np.column_stack((direction, across))
    geometry = []
    for collider in colliders:
        if collider.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(collider).GetPointsAttr().Get()
            if points is not None and len(points):
                transform = np.asarray(xforms.GetLocalToWorldTransform(collider))
                geometry.append(np.asarray(points) @ transform[:3, :3] + transform[3, :3])
                continue
        bound = bbox.ComputeWorldBound(collider)
        geometry.append([bound.GetMatrix().Transform(bound.GetRange().GetCorner(i)) for i in range(8)])
    if not geometry:
        raise ValueError(f"Conveyor has no collision geometry: {prim.GetPath()}")
    points = np.concatenate(geometry)
    xy = points[:, :2] @ axes
    low, high = xy.min(axis=0), xy.max(axis=0)
    center_xy = axes @ ((low + high) / 2)
    center = (*center_xy, points[:, 2].max() - PLATE_THICKNESS_M / 2)
    return center, (*(high - low), PLATE_THICKNESS_M), math.atan2(direction[1], direction[0])


def _spawn_plate(stage, root, index, belt, colliders, bbox, xforms, velocity, kinematic):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    center, size, yaw = _plate_geometry(belt, colliders, bbox, xforms, velocity)
    box = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(f"ConveyorProxy_{index}"))
    pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), math.degrees(yaw)))
    pose.SetTranslateOnly(Gf.Vec3d(*center))
    # Author the world-space fit in the clone parent's local coordinates.
    box.AddTransformOp().Set(pose * xforms.GetLocalToWorldTransform(root).GetInverse())
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    box.CreateSizeAttr(1.0)
    box.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
    box.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    plate = box.GetPrim()
    UsdPhysics.CollisionAPI.Apply(plate)
    UsdPhysics.RigidBodyAPI.Apply(plate).CreateKinematicEnabledAttr(kinematic)
    UsdPhysics.MassAPI.Apply(plate).CreateMassAttr(PLATE_MASS_KG)
    if kinematic:
        # Resolve near-rest contact against the moving top before the stationary backing.
        plate.CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Float).Set(NEWTON_CONTACT_MARGIN_M)
    else:
        # Typed authored attributes also work when inspecting USD outside Kit.
        plate.AddAppliedSchema("PhysxRigidBodyAPI")
        plate.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
        plate.CreateAttribute("physxRigidBody:lockedRotAxis", Sdf.ValueTypeNames.Int).Set(7)
        locked = 4  # Z, plus the transverse axis on axis-aligned belts.
        if abs(velocity[0]) < 1.e-9:
            locked |= 1
        if abs(velocity[1]) < 1.e-9:
            locked |= 2
        plate.CreateAttribute("physxRigidBody:lockedPosAxis", Sdf.ValueTypeNames.Int).Set(locked)
    material, _ = UsdShade.MaterialBindingAPI(colliders[0]).ComputeBoundMaterial("physics")
    if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        UsdShade.MaterialBindingAPI.Apply(plate).Bind(material, materialPurpose="physics")
    plate.SetCustomDataByKey("simrl:beltVelocity", velocity)
    plate.SetCustomDataByKey("simrl:sourceBelt", str(belt.GetPath().MakeRelativePath(root.GetPath())))
    return plate


def _static_colliders(root, bbox):
    """Ignore machine hardware when driving plates. Keep cargo and robot collision pairs."""
    from pxr import Usd, UsdPhysics
    from .read import is_deformable_body

    result = []
    prims = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    for prim in prims:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or is_deformable_body(prim):
            prims.PruneChildren()
        elif prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            result.append((prim.GetPath(), bbox.ComputeWorldBound(prim).ComputeAlignedRange()))
    return result


def prepare_conveyors(stage, proxy_roots, *, source=None, kinematic=False) -> list[ConveyorSurface]:
    """Replace source belt colliders on the runtime stage; keep independent bodies and visuals."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    roots = [proxy_roots] if isinstance(proxy_roots, str) else list(proxy_roots)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"],
                             useExtentsHint=False, ignoreVisibility=True)
    xforms = UsdGeom.XformCache()
    changed = []
    for path in roots:
        root = stage.GetPrimAtPath(path)
        if len(roots) == 1:
            search_root = source or root or stage.GetPseudoRoot()
        else:
            if not root or (source and not root.GetPath().HasPrefix(source.GetPath())):
                continue
            search_root = root
        belts = list(_belt_prims(search_root))
        if not belts:
            continue
        static = _static_colliders(search_root, bbox)
        if not root:
            root = stage.DefinePrim(path, "Xform")
        plates = []
        for index, belt in enumerate(belts):
            body = UsdPhysics.RigidBodyAPI(belt)
            velocity = body.GetVelocityAttr().Get()
            colliders = [prim for prim in _owned_colliders(belt)
                         if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()]
            plate = _spawn_plate(stage, root, index, belt, colliders, bbox, xforms, velocity, kinematic)
            plates.append(plate)
            for collider in colliders:
                UsdPhysics.CollisionAPI(collider).CreateCollisionEnabledAttr(False)
            body.CreateVelocityAttr((0, 0, 0))
            body.CreateKinematicEnabledAttr(False)
            belt.RemoveAPI(UsdPhysics.RigidBodyAPI)
        for index, plate in enumerate(plates):
            bounds = bbox.ComputeWorldBound(plate).ComputeAlignedRange()
            # Include nearby housings and rollers across the small per-step displacement.
            margin = Gf.Vec3d(0.1)
            area = Gf.Range3d(bounds.GetMin() - margin, bounds.GetMax() + margin)
            excluded = [p for p, rng in static if not Gf.Range3d.GetIntersection(area, rng).IsEmpty()]
            excluded.extend(other.GetPath() for other in plates[index + 1:])
            UsdPhysics.FilteredPairsAPI.Apply(plate).CreateFilteredPairsRel().SetTargets(excluded)
        changed.extend(cloned_conveyors(stage, [path]))
    return changed


def cloned_conveyors(stage, roots) -> list[ConveyorSurface]:
    from pxr import Usd, UsdGeom

    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"], useExtentsHint=False, ignoreVisibility=True)
    surfaces = []
    for path in roots:
        root = stage.GetPrimAtPath(path)
        for plate in root.GetChildren():
            velocity = plate.GetCustomDataByKey("simrl:beltVelocity")
            if velocity is None:
                continue
            source = root.GetPath().AppendPath(plate.GetCustomDataByKey("simrl:sourceBelt"))
            bounds = bbox.ComputeWorldBound(plate).ComputeAlignedRange()
            low, high = bounds.GetMin(), bounds.GetMax()
            name = next((p.name for p in source.GetPrefixes()[::-1]
                         if p.name.startswith("ConveyorBelt") and p.name != "ConveyorBelt"), source.name)
            surfaces.append(ConveyorSurface(
                str(source), (low[0], low[1]), (high[0], high[1]), high[2],
                tuple(velocity), name, str(plate.GetPath()),
            ))
    return surfaces


class ConveyorModel:
    """Return each plate to its authored pose and set its world-space belt velocity."""

    def __init__(self, surfaces):
        self.surfaces = surfaces
        self._drives = []

    @property
    def enabled(self) -> bool:
        return bool(self.surfaces)

    def bind(self, plates) -> None:
        plates.validate()
        velocities = {surface.proxy_path: surface.velocity for surface in self.surfaces}
        if set(plates.paths) != set(velocities):
            raise ValueError("Registered belt rigid bodies do not match the cloned conveyor plates")
        self._drives.clear()
        for i, asset in enumerate(plates.assets.values()):
            rows = slice(i * plates.num_envs, (i + 1) * plates.num_envs)
            poses = plates.initial_poses[rows]
            speeds = poses.new_zeros((plates.num_envs, 6))
            speeds[:, :3] = poses.new_tensor([velocities[p] for p in plates.paths[rows]])
            self._drives.append((asset, poses, speeds))

    def drive(self, env_ids=None) -> None:
        """Write only plate state, before integration or during a selective reset."""
        if env_ids is not None and len(env_ids) == 0:
            return
        rows = slice(None) if env_ids is None else env_ids
        for asset, poses, speeds in self._drives:
            asset.write_root_link_pose_to_sim_index(root_pose=poses[rows], env_ids=env_ids)
            asset.write_root_com_velocity_to_sim_index(root_velocity=speeds[rows], env_ids=env_ids)

    def status(self):
        return [{"path": s.proxy_path, "surface_name": s.name, "velocity": s.velocity} for s in self.surfaces]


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
