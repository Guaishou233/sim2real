"""Drive belt plates and discharge rollers. The solver transports cargo by contact."""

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
    roller_path: str = ""
    roller_omega: tuple[float, float, float] = (0., 0., 0.)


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
    """Register driven supports separately from task objects, before creating InteractiveScene."""
    from isaaclab.assets import RigidObjectCfg
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    bindings = {}
    for index, belt in enumerate(_belt_prims(stage.GetDefaultPrim())):
        names = [(f"/ConveyorProxy_{index}", f"conveyor_plate_{index}")]
        if belt.GetRelationship("simrl:dischargeRoller").GetTargets():
            names.append((f"/ConveyorRoller_{index}", f"conveyor_roller_{index}"))
        for suffix, key in names:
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


def _set_proxy_pose(shape, root, xforms, center, yaw):
    from pxr import Gf

    pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), math.degrees(yaw)))
    pose.SetTranslateOnly(Gf.Vec3d(*center))
    shape.AddTransformOp().Set(pose * xforms.GetLocalToWorldTransform(root).GetInverse())


def _spawn_discharge_roller(stage, root, index, source, bbox, xforms, center, size, yaw, velocity, kinematic):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    # The CAD axle locates the top tangent. The belt, including its covering,
    # supplies the outer radius and working width.
    axle = np.asarray(bbox.ComputeWorldBound(source).ComputeAlignedRange().GetMidpoint())
    direction = np.array([math.cos(yaw), math.sin(yaw)])
    along = (axle[:2] - center[:2]) @ direction
    trim = size[0] / 2 - along
    radius = center[2] + size[2] / 2 - axle[2]
    if not (0 < trim < size[0] / 2 and 0 < radius < size[1] / 2):
        raise ValueError(f"Discharge axle outside downstream belt end: {source.GetPath()}")
    capsule = UsdGeom.Capsule.Define(stage, root.GetPath().AppendChild(f"ConveyorRoller_{index}"))
    capsule.CreateAxisAttr("Y")
    capsule.CreateRadiusAttr(radius)
    capsule.CreateHeightAttr(size[1] - 2 * radius)
    half = Gf.Vec3f(radius, size[1] / 2, radius)
    capsule.CreateExtentAttr([-half, half])
    center_xy = np.asarray(center[:2])
    axle_center = (*(center_xy + along * direction), axle[2])
    _set_proxy_pose(capsule, root, xforms, axle_center, yaw)
    capsule.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    roller = capsule.GetPrim()
    UsdPhysics.CollisionAPI.Apply(roller)
    UsdPhysics.RigidBodyAPI.Apply(roller).CreateKinematicEnabledAttr(kinematic)
    if kinematic:
        roller.CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Float).Set(NEWTON_CONTACT_MARGIN_M)
    else:
        roller.AddAppliedSchema("PhysxRigidBodyAPI")
        roller.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
        roller.CreateAttribute("physxRigidBody:lockedPosAxis", Sdf.ValueTypeNames.Int).Set(7)
    omega = Gf.Vec3d(-velocity[1] / radius, velocity[0] / radius, 0.)
    roller.SetCustomDataByKey("simrl:angularVelocityRad", omega)
    UsdPhysics.CollisionAPI(source).CreateCollisionEnabledAttr(False)
    plate_center = (*(center_xy - trim / 2 * direction), center[2])
    return roller, plate_center, (size[0] - trim, *size[1:])


def _spawn_plate(stage, root, index, belt, colliders, bbox, xforms, velocity, kinematic):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    center, size, yaw = _plate_geometry(belt, colliders, bbox, xforms, velocity)
    roller = None
    targets = belt.GetRelationship("simrl:dischargeRoller").GetTargets()
    if targets:
        target, = targets
        source = stage.GetPrimAtPath(target)
        if not source or not source.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Missing discharge collider {target} on {belt.GetPath()}")
        roller, center, size = _spawn_discharge_roller(
            stage, root, index, source, bbox, xforms, center, size, yaw, velocity, kinematic)
    box = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(f"ConveyorProxy_{index}"))
    _set_proxy_pose(box, root, xforms, center, yaw)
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
        if roller:
            UsdShade.MaterialBindingAPI.Apply(roller).Bind(material, materialPurpose="physics")
    plate.SetCustomDataByKey("simrl:beltVelocity", velocity)
    plate.SetCustomDataByKey("simrl:sourceBelt", str(belt.GetPath().MakeRelativePath(root.GetPath())))
    if roller:
        plate.CreateRelationship("simrl:rollerProxy").SetTargets([roller.GetPath()])
        return [plate, roller]
    return [plate]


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
        supports = []
        for index, belt in enumerate(belts):
            body = UsdPhysics.RigidBodyAPI(belt)
            velocity = body.GetVelocityAttr().Get()
            colliders = [prim for prim in _owned_colliders(belt)
                         if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()]
            supports.extend(_spawn_plate(stage, root, index, belt, colliders, bbox, xforms, velocity, kinematic))
            for collider in colliders:
                UsdPhysics.CollisionAPI(collider).CreateCollisionEnabledAttr(False)
            body.CreateVelocityAttr((0, 0, 0))
            body.CreateKinematicEnabledAttr(False)
            belt.RemoveAPI(UsdPhysics.RigidBodyAPI)
        for index, support in enumerate(supports):
            bounds = bbox.ComputeWorldBound(support).ComputeAlignedRange()
            # Include nearby housings and rollers across the small per-step displacement.
            margin = Gf.Vec3d(0.1)
            area = Gf.Range3d(bounds.GetMin() - margin, bounds.GetMax() + margin)
            excluded = [p for p, rng in static if not Gf.Range3d.GetIntersection(area, rng).IsEmpty()]
            excluded.extend(other.GetPath() for other in supports[index + 1:])
            UsdPhysics.FilteredPairsAPI.Apply(support).CreateFilteredPairsRel().SetTargets(excluded)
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
            rollers = plate.GetRelationship("simrl:rollerProxy").GetTargets()
            roller = stage.GetPrimAtPath(rollers[0]) if rollers else None
            surfaces.append(ConveyorSurface(
                str(source), (low[0], low[1]), (high[0], high[1]), high[2],
                tuple(velocity), name, str(plate.GetPath()),
                str(roller.GetPath()) if roller else "",
                tuple(roller.GetCustomDataByKey("simrl:angularVelocityRad")) if roller else (0., 0., 0.),
            ))
    return surfaces


class ConveyorModel:
    """Prescribe a linear twist on belt plates and an angular twist on round rollers."""

    def __init__(self, surfaces):
        self.surfaces = surfaces
        self._drives = []
        self._physx_batch = None

    @property
    def enabled(self) -> bool:
        return bool(self.surfaces)

    def _target_velocities(self):
        velocities = {s.proxy_path: (*s.velocity, 0., 0., 0.) for s in self.surfaces}
        velocities.update({s.roller_path: (0., 0., 0., *s.roller_omega) for s in self.surfaces if s.roller_path})
        return velocities

    def bind(self, plates, *, physx_sim_view=None) -> None:
        plates.validate()
        velocities = self._target_velocities()
        if set(plates.paths) != set(velocities):
            raise ValueError("Registered conveyor rigid bodies do not match the cloned plates and rollers")
        self._drives.clear()
        self._physx_batch = None
        for i, asset in enumerate(plates.assets.values()):
            rows = slice(i * plates.num_envs, (i + 1) * plates.num_envs)
            poses = plates.initial_poses[rows]
            speeds = poses.new_tensor([velocities[p] for p in plates.paths[rows]])
            self._drives.append((asset, poses, speeds))

        if physx_sim_view is not None and plates.paths:
            self.bind_physx(physx_sim_view, plates=plates)

    def bind_physx(self, sim_view, *, plates=None) -> None:
        """Bind the supports after PhysX setup, using the installed poses for timeline playback."""
        import torch
        import warp as wp

        velocities = self._target_velocities()
        requested = plates.paths if plates is not None else list(velocities)
        view = sim_view.create_rigid_body_view(requested)
        paths = view.prim_paths
        if len(paths) != len(velocities) or set(paths) != set(velocities):
            raise RuntimeError("PhysX did not bind exactly the configured conveyor supports")
        if plates is None:
            poses = wp.to_torch(view.get_transforms()).clone()
        else:
            path_rows = {path: row for row, path in enumerate(plates.paths)}
            poses = plates.initial_poses[[path_rows[path] for path in paths]]
        speeds = poses.new_tensor([velocities[path] for path in paths])
        ids = torch.arange(len(paths), device=poses.device, dtype=torch.int32)
        self._physx_batch = view, wp.from_torch(poses), wp.from_torch(speeds), wp.from_torch(ids)

    def drive_step(self) -> None:
        """Write all plates just before integration; scene.update(dt) refreshes asset state afterward."""
        if self._physx_batch is None:
            self.drive()
            return
        view, poses, speeds, ids = self._physx_batch
        view.set_transforms(poses, ids)
        view.set_velocities(speeds, ids)

    def drive(self, env_ids=None) -> None:
        """Write only conveyor state, before integration or during a selective reset."""
        if env_ids is not None and len(env_ids) == 0:
            return
        rows = slice(None) if env_ids is None else env_ids
        for asset, poses, speeds in self._drives:
            asset.write_root_link_pose_to_sim_index(root_pose=poses[rows], env_ids=env_ids)
            asset.write_root_com_velocity_to_sim_index(root_velocity=speeds[rows], env_ids=env_ids)

    def status(self):
        return [{"path": s.proxy_path, "surface_name": s.name, "velocity": s.velocity,
                 **({"roller_path": s.roller_path, "roller_angular_velocity_rad_s": s.roller_omega}
                    if s.roller_path else {})} for s in self.surfaces]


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
