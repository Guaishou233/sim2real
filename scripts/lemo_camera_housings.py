"""Author the wrist camera hardware on the same LEMO rigid links as its optics."""

from pxr import Gf, Sdf, UsdGeom, UsdPhysics

from simulation_rl_infra.robots import get_robot_asset


def _cube(stage, path, center, rotation, dimensions):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    box.AddTranslateOp().Set(center)
    box.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    box.AddScaleOp().Set(dimensions)
    box.CreateDisplayColorAttr([(0.045, 0.048, 0.052)])
    return box


def _enable_collision(shape):
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.002)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)


def add_wrist_camera_housings(stage):
    """Use ROS optical +Z forwards. Dimensions are estimated, in metres."""
    asset = get_robot_asset("lemo_bi")
    for side in ("left", "right"):
        wrist = stage.GetDefaultPrim().GetPath().AppendPath(asset.ee_prim_path(side))
        if not stage.GetPrimAtPath(wrist).HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Expected a rigid wrist at {wrist}")
        camera = asset.camera_calibrations[f"{side}_wrist"]
        origin = Gf.Vec3d(*camera["position"])
        x, y, z, w = camera["rotation_xyzw"]
        rotation = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)).GetNormalized())
        forward = rotation.TransformDir(Gf.Vec3d(0, 0, 1))

        # Keep opaque surfaces behind the entrance pupil of the 180 degree lens.
        housing = _cube(stage, wrist.AppendChild("CameraHousing"), origin - 0.020 * forward,
                        rotation, Gf.Vec3f(0.038, 0.028, 0.024))
        _enable_collision(housing)
        barrel = UsdGeom.Cylinder.Define(stage, wrist.AppendChild("CameraLensBarrel"))
        barrel.CreateRadiusAttr(0.012)
        barrel.CreateHeightAttr(0.008)
        barrel.AddTranslateOp().Set(origin - 0.005 * forward)
        barrel.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
        barrel.CreateDisplayColorAttr([(0.012, 0.016, 0.022)])

        # The transparent dome protects the optical centre even in grazing contact.
        # Its optical effect is already represented by the sensor's fisheye projection.
        dome = UsdGeom.Sphere.Define(stage, wrist.AppendChild("CameraLensGuard"))
        dome.CreateRadiusAttr(0.014)
        dome.AddTranslateOp().Set(origin)
        dome.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        _enable_collision(dome)

        # Anchor the bracket into the top of the G1Z shell (local Z about 32 mm).
        foot = Gf.Vec3d(origin[0] - 0.045, origin[1], 0.030)
        back = origin - 0.028 * forward
        bracket = _cube(stage, wrist.AppendChild("CameraBracket"), (foot + back) / 2,
                        Gf.Rotation(Gf.Vec3d(0, 0, 1), back - foot),
                        Gf.Vec3f(0.012, 0.018, (back - foot).GetLength()))
        _enable_collision(bracket)
