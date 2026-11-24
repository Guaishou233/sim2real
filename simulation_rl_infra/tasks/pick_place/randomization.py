"""Build a per-episode USD before PhysX parses the collision shapes.

The sugar box's local axes are (height, length, width). The yaw is an
additional world-Z rotation of its authored upright orientation. Positions
and orientations in the replay metadata are in the scene's world frame.
"""
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def _sample(rng, config, key):
    limits = np.asarray(config[key], dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1]:
        raise ValueError(f"Expected an ordered finite interval for {key}")
    return float(rng.uniform(*limits))


def _set_world_position(prim, position):
    xform = UsdGeom.XformCache()
    parent = xform.GetLocalToWorldTransform(prim.GetParent())
    local = parent.GetInverse().Transform(Gf.Vec3d(*position))
    prim.GetAttribute("xformOp:translate").Set(local)


def _check_room(center, half_size, support, colliders, box_path):
    bottom, top = center - half_size, center + half_size
    lo, hi = colliders[support]
    if np.any(bottom[:2] < lo[:2]) or np.any(top[:2] > hi[:2]) or bottom[2] < hi[2] - 1.e-6:
        raise ValueError(f"Box extends beyond or intersects its support {support}")
    for path, (other_lo, other_hi) in colliders.items():
        if path not in (box_path, support) and np.all(np.minimum(top, other_hi) - np.maximum(bottom, other_lo) > 1.e-6):
            raise ValueError(f"Box intersects scene collider {path}")



def _uniform_inertia(size, mass):
    return mass / 12 * (size @ size - size ** 2)


def _geometry_record(local_size, pos, quat, yaw, mass, goal):
    # The box is upright at rest; Isaac / replay quaternions are in xyzw order.
    height, length, width = local_size
    return {
        "dimensions_wlh_m": [float(width), float(length), float(height)],
        "size_local_xyz_m": local_size.tolist(),
        "position_w_m": list(pos),
        "orientation_xyzw": [*quat.GetImaginary(), quat.GetReal()],
        "yaw_deg": float(yaw),
        "mass_kg": float(mass),
        "inertia_local_kg_m2": _uniform_inertia(local_size, mass).tolist(),
        "goal_position_w_m": list(goal),
    }


def read_nominal_geometry(source_path, settings):
    """Describe the unchanged canonical USD's upright box and target for fixed-size runs."""
    stage = Usd.Stage.Open(str(Path(source_path).resolve(strict=True)))
    box = stage.GetPrimAtPath(settings["object_path"])
    xforms = UsdGeom.XformCache()
    source_xform = xforms.GetLocalToWorldTransform(box)
    goal_xform = xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(settings["goal_path"]))
    size = np.array(box.GetAttribute("xformOp:scale").Get()) * UsdGeom.Cube(box).GetSizeAttr().Get()
    mass = UsdPhysics.MassAPI(box).GetMassAttr().Get()
    return _geometry_record(size, source_xform.ExtractTranslation(), source_xform.RemoveScaleShear().ExtractRotationQuat(),
                            0.0, mass, goal_xform.ExtractTranslation())


def write_episode_scene(source_path, output_path, settings, *, seed, recorded=None):
    """Write a portable recording's geometry into a temporary local USD overlay.

    In replay mode the recorded dimensions, center and yaw replace sampling.
    All dependent physical properties are re-derived and checked. Callers
    keep the layer alive until their SceneRuntime has closed.
    """
    source_path = Path(source_path).resolve(strict=True)
    output_path = Path(output_path).resolve()
    if output_path == source_path:
        raise ValueError("The episode USD needs its own path")
    source = Usd.Stage.Open(str(source_path))
    layer = Sdf.Layer.CreateAnonymous("pick-place-episode.usda")
    layer.subLayerPaths = [str(source_path)]
    layer.defaultPrim = source.GetDefaultPrim().GetName()
    layer.customLayerData = source.GetRootLayer().customLayerData
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    box = stage.GetPrimAtPath(settings["object_path"])
    goal = stage.GetPrimAtPath(settings["goal_path"])
    marker = stage.GetPrimAtPath(settings["goal_marker_path"])
    if not box or not box.IsA(UsdGeom.Cube) or not box.HasAPI(UsdPhysics.RigidBodyAPI) or not goal or not marker:
        raise ValueError("Pick-place randomization requires the authored dynamic box, goal and floor marker")

    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    colliders = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            bound = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
            colliders[str(prim.GetPath())] = np.array([bound.GetMin(), bound.GetMax()])
    start_support, = settings["pick_support_paths"]
    end_support, = settings["support_paths"]
    xforms = UsdGeom.XformCache()
    source_xform = xforms.GetLocalToWorldTransform(box)
    initial = np.asarray(source_xform.ExtractTranslation())
    original_quat = source_xform.RemoveScaleShear().ExtractRotationQuat()
    box_path = settings["object_path"]
    start_z = colliders[start_support][1, 2]
    goal_z = colliders[end_support][1, 2]
    spawn_gap = max(0., colliders[box_path][0, 2] - start_z)
    if recorded is None:
        # Independent stream: changing the alignment sampling never changes this object.
        rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(1,)))
        config = settings["object_randomization"]
        width, length, height = (_sample(rng, config, key) for key in ("width_m", "length_m", "height_m"))
        xy = initial[:2] + [_sample(rng, config, "offset_x_m"), _sample(rng, config, "offset_y_m")]
        yaw = _sample(rng, config, "yaw_deg")
    else:
        width, length, height = recorded["dimensions_wlh_m"]
        xy = np.asarray(recorded["position_w_m"], dtype=float)[:2]
        yaw = float(recorded["yaw_deg"])
    local_size = np.asarray([height, length, width], dtype=float)
    if not np.isfinite([*local_size, *xy, yaw]).all() or min(local_size) <= 0:
        raise ValueError("Expected positive box dimensions and finite pose")
    # Retain the source sugar box's density; use a uniform cuboid about its center.
    nominal_size = np.array(box.GetAttribute("xformOp:scale").Get()) * UsdGeom.Cube(box).GetSizeAttr().Get()
    mass_api = UsdPhysics.MassAPI(box)
    nominal_mass = mass_api.GetMassAttr().Get()
    mass = float(nominal_mass * local_size.prod() / nominal_size.prod())
    quat = Gf.Rotation(Gf.Vec3d.ZAxis(), yaw).GetQuat() * original_quat
    world_rotation = np.array(Gf.Matrix3d(quat)).T
    half_size = np.abs(world_rotation) @ local_size / 2
    pos = np.array([*xy, start_z + half_size[2] + spawn_gap])
    goal_pos = np.array(xforms.GetLocalToWorldTransform(goal).ExtractTranslation())
    goal_pos[2] = goal_z + half_size[2]
    _check_room(pos, half_size, start_support, colliders, box_path)
    _check_room(goal_pos, half_size, end_support, colliders, box_path)
    marker_pos = xforms.GetLocalToWorldTransform(marker).ExtractTranslation()

    _set_world_position(box, pos)
    parent_quat = xforms.GetLocalToWorldTransform(box.GetParent()).RemoveScaleShear().ExtractRotationQuat()
    box.GetAttribute("xformOp:orient").Set(parent_quat.GetInverse() * quat)
    box.GetAttribute("xformOp:scale").Set(Gf.Vec3d(*(local_size / UsdGeom.Cube(box).GetSizeAttr().Get())))
    mass_api.CreateMassAttr(mass)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*_uniform_inertia(local_size, mass)))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf.GetIdentity())
    _set_world_position(goal, goal_pos)
    _set_world_position(marker, marker_pos)
    result = _geometry_record(local_size, pos, quat, yaw, mass, goal_pos)
    if recorded is not None:
        for key, value in result.items():
            if np.shape(recorded[key]) != np.shape(value) or not np.allclose(recorded[key], value, atol=1e-8, rtol=1e-6):
                raise ValueError(f"Recorded object {key} disagrees with the source USD")
    layer.Export(str(output_path))
    return result
