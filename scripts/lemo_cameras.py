"""Attach the calibrated USD cameras to the LEMO URDF import."""

import numpy as np
import yaml
from pxr import Gf, Sdf, UsdGeom, UsdPhysics


def _camera(stage, path, calibration, near):
    if calibration["distortion_model"] != "equidistant":
        raise ValueError(f"Unsupported LEMO camera calibration: {calibration['distortion_model']}")
    width, height = calibration["image_width"], calibration["image_height"]
    k = np.array(calibration["camera_matrix"]["data"]).reshape(3, 3)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    camera = UsdGeom.Camera.Define(stage, path)
    # USD looks along -Z with +Y up. ROS looks along +Z with +Y down.
    camera.AddRotateXOp().Set(180)
    camera.CreateClippingRangeAttr(Gf.Vec2f(near, 1000.0))
    # Match first-order magnification in generic viewers. RTX uses the pixel calibration below.
    focal_length = 1.0
    camera.CreateFocalLengthAttr(focal_length)
    camera.CreateHorizontalApertureAttr(focal_length * width / fx)
    camera.CreateVerticalApertureAttr(focal_length * height / fy)
    camera.CreateHorizontalApertureOffsetAttr(focal_length * (width / 2 - cx) / fx)
    camera.CreateVerticalApertureOffsetAttr(focal_length * (cy - height / 2) / fy)
    prim = camera.GetPrim()
    prim.AddAppliedSchema("OmniLensDistortionOpenCvFisheyeAPI")
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token, custom=False).Set("opencvFisheye")
    prefix = "omni:lensdistortion:opencvFisheye:"
    prim.CreateAttribute(prefix + "imageSize", Sdf.ValueTypeNames.Int2, custom=False).Set(Gf.Vec2i(width, height))
    parameters = dict(fx=fx, fy=fy, cx=cx, cy=cy)
    parameters.update(zip(("k1", "k2", "k3", "k4"), calibration["distortion_coefficients"]["data"], strict=True))
    for key, value in parameters.items():
        prim.CreateAttribute(prefix + key, Sdf.ValueTypeNames.Float, custom=False).Set(float(value))
    return str(camera.GetPath())


def add_lemo_cameras(stage, robot, package):
    """Keep the fixed ROS camera frames and let each housing collide as part of its wrist."""
    config = package / "config"
    metadata = yaml.safe_load((config / "camera_metadata.yaml").read_text())
    geometry = stage.GetDefaultPrim().GetPath().AppendChild("Geometry")
    frames = {
        prim.GetName(): prim for prim in stage.Traverse()
        if prim.IsA(UsdGeom.Xform) and prim.GetPath().HasPrefix(geometry)
    }
    paths = {}
    for source in metadata["cameras"].values():
        role = source["role"]
        optical = frames[source["optical_frame_id"]]
        housing = optical.GetParent()
        for frame in (optical, housing):
            link = robot.find(f"link[@name='{frame.GetName()}']")
            joint = robot.find(f"joint/child[@link='{frame.GetName()}']/..")
            if (
                link is None or link.find("inertial") is not None
                or joint is None or joint.get("type") != "fixed"
                or joint.find("parent").get("link") != frame.GetParent().GetName()
            ):
                raise ValueError(f"Expected a massless fixed URDF frame at {frame.GetPath()}")
            # With fixed-joint merging disabled, the importer makes the two STL housings
            # solver bodies. Fold those collisions onto the wrists without inventing inertia.
            if frame.HasAPI(UsdPhysics.RigidBodyAPI):
                imported_joint = stage.GetDefaultPrim().GetPath().AppendPath(f"Physics/{joint.get('name')}")
                fixed = UsdPhysics.FixedJoint.Get(stage, imported_joint)
                if not fixed or fixed.GetBody1Rel().GetTargets() != [frame.GetPath()]:
                    raise ValueError(f"Missing imported fixed joint for {frame.GetPath()}")
                stage.RemovePrim(imported_joint)
                frame.RemoveAPI(UsdPhysics.RigidBodyAPI)
                frame.RemoveAppliedSchema("IsaacLinkAPI")
        calibration = yaml.safe_load((config / source["calibration_file"]).read_text())
        # The base CAD embeds an opaque lens surface at the head optical centre.
        near = 0.03 if role == "head" else 0.01
        path = optical.GetPath().AppendChild(f"{role}_camera")
        paths[role] = _camera(stage, path, calibration, near)
    return paths
