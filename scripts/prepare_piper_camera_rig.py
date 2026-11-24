#!/usr/bin/env python3
"""Build the single Piper RGB-D optics and optional physical mounts, in meters.

Camera dimensions, masses and extrinsics model a compact RGB-D module in this
workcell. They are simulation assumptions, rather than hardware calibration.
Each mounting part is rigidly attached to its existing robot link.
"""
import argparse
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


ASSET_DIR = Path(__file__).resolve().parents[1] / "assets/robots/piper"
SILVER = (0.48, 0.53, 0.57)
GRAPHITE = (0.045, 0.054, 0.067)
GLASS = (0.026, 0.095, 0.14)
# Camera transforms in the corresponding link frame. USD looks along -Z with +Y up.
CAMERAS = {
    "base_link": ("OverviewCamera", (0.37, -0.276, 0.487), (0.26, 0., 0.105), (0, 0, 1), 14.),
    "link6": ("WristCamera", (0., -0.073, 0.069), (0., 0., 0.145), (0, -1, 0), 10.5),
}


def camera_rotation(eye, target, up):
    forward = np.subtract(target, eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((right, np.cross(right, forward), -forward)))


def quat(rotation, precision=Gf.Quatd):
    x, y, z, w = rotation.as_quat()
    return precision(w, x, y, z)


def overlay(asset_dir, name, underlying, comment):
    stage = Usd.Stage.CreateNew(str(asset_dir / name))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/piper").GetPrim()
    stage.SetDefaultPrim(root)
    stage.GetRootLayer().documentation = comment
    root.GetReferences().AddReference(underlying)
    return stage


def part(stage, path, center, dimensions, mass, color, *, rotation=None, cylinder=False):
    """Author one visible analytic collider and return its local mass properties."""
    size = np.array(dimensions)
    if cylinder:
        model = UsdGeom.Cylinder.Define(stage, path)
        r, h = size[0] / 2, size[2]
        model.CreateRadiusAttr(r)
        model.CreateHeightAttr(h)
        transverse = mass * (3 * r**2 + h**2) / 12
        moments = [transverse, transverse, mass * r**2 / 2]
    else:
        model = UsdGeom.Cube.Define(stage, path)
        model.CreateSizeAttr(1.)
        moments = mass / 12 * (size @ size - size**2)
    model.AddTranslateOp().Set(Gf.Vec3d(*center))
    rotation = Rotation.identity() if rotation is None else rotation
    if rotation.magnitude() > 0:
        model.AddOrientOp().Set(quat(rotation, Gf.Quatf))
    if not cylinder:
        model.AddScaleOp().Set(Gf.Vec3f(*size))
    model.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(model.GetPrim())
    r = rotation.as_matrix()
    return mass, np.array(center), r @ np.diag(moments) @ r.T


def update_link_inertia(link, components):
    """Combine source-link and mount inertias in the link frame, about the new COM."""
    api = UsdPhysics.MassAPI(link)
    axes = api.GetPrincipalAxesAttr().Get()
    original_rotation = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()]).as_matrix()
    original_inertia = original_rotation @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ original_rotation.T
    components = [(api.GetMassAttr().Get(), np.array(api.GetCenterOfMassAttr().Get()), original_inertia), *components]
    mass = sum(m for m, _, _ in components)
    center = sum(m * c for m, c, _ in components) / mass
    inertia = np.zeros((3, 3))
    for m, c, tensor in components:
        d = c - center
        inertia += tensor + m * (np.eye(3) * (d @ d) - np.outer(d, d))
    moments, principal_axes = np.linalg.eigh(inertia)
    principal_axes[:, 0] *= np.linalg.det(principal_axes)
    api.GetMassAttr().Set(float(mass))
    api.GetCenterOfMassAttr().Set(Gf.Vec3f(*center))
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*moments))
    api.GetPrincipalAxesAttr().Set(quat(Rotation.from_matrix(principal_axes), Gf.Quatf))


def build(asset_dir):
    optics = overlay(asset_dir, "piper_camera_optics.usda", "piper.usd",
                     "Piper pick/place optical frames in the original unmodified articulation physics.")
    for body, (name, eye, target, up, focal_length) in CAMERAS.items():
        frame = UsdGeom.Xform.Define(optics, f"/piper/{body}/{name}")
        frame.AddTranslateOp().Set(Gf.Vec3d(*eye))
        frame.AddOrientOp().Set(quat(camera_rotation(eye, target, up), Gf.Quatf))
        camera = UsdGeom.Camera.Define(optics, frame.GetPath().AppendChild("Sensor"))
        camera.CreateFocalLengthAttr(focal_length)
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateVerticalApertureAttr(15.71625)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.008, 5.))
    optics.GetRootLayer().Save()

    rig = overlay(asset_dir, "piper_camera_rig.usda", "piper_camera_optics.usda",
                  "Simulated fixed base mast and wrist RGB-D assembly with analytic colliders and combined link inertia.")
    for body, (name, eye, target, up, _) in CAMERAS.items():
        link_path = f"/piper/{body}"
        camera_path = f"{link_path}/{name}"
        support_path = f"{link_path}/{name}Stand"
        UsdGeom.Xform.Define(rig, support_path)
        body_rotation = camera_rotation(eye, target, up)
        wrist = body == "link6"
        # In the optical frame every housing surface lies behind the pinhole.
        housing = (0.055, 0.022, 0.018) if wrist else (0.075, 0.027, 0.025)
        components = []
        for piece in [
            part(rig, camera_path + "/Housing", (0, 0, 0.004 + housing[2]/2), housing,
                 0.044 if wrist else 0.070, GRAPHITE),
            part(rig, camera_path + "/Lens", (0, 0, 0.0025), (0.015, 0.015, 0.003),
                 0.004, GLASS, cylinder=True),
        ]:
            mass, c, inertia = piece
            r = body_rotation.as_matrix()
            components.append((mass, eye + r @ c, r @ inertia @ r.T))
        if wrist:
            # Two rigid bracket pieces join the side of link6 to the back of the module.
            components.append(part(rig, support_path + "/Foot", (0, -0.046, 0.031),
                                   (0.028, 0.038, 0.009), 0.006, SILVER))
            start = np.array([0, -0.062, 0.031])
            end = np.array(eye) + body_rotation.apply([0., 0., 0.020])
            direction = end - start
            tilt = Rotation.from_rotvec([np.arctan2(-direction[1], direction[2]), 0., 0.])
            components.append(part(rig, support_path + "/Bracket", (start + end) / 2,
                                   (0.024, 0.008, np.linalg.norm(direction)), 0.008, SILVER, rotation=tilt))
        else:
            for label, center, size, mass in [
                ("Foot", (-0.025, -0.145, 0.014), (0.045, 0.31, 0.028), 0.16),
                ("Post", (-0.025, -0.29, 0.26), (0.028, 0.028, 0.50), 0.27),
                ("Boom", (0.172, -0.29, 0.505), (0.418, 0.022, 0.022), 0.185),
            ]:
                components.append(part(rig, support_path + "/" + label, center, size, mass, SILVER))
        update_link_inertia(rig.GetPrimAtPath(link_path), components)
    rig.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    build(parser.parse_args().asset_dir.resolve())
