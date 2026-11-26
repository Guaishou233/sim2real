#!/usr/bin/env python3
"""Convert the local LEMO and both A1Z descriptions to standalone Isaac Sim USDs.

Run with the repository's Isaac Lab 3 environment:
    source scripts/env_paths.sh
    "$SIMRL_PYTHON" scripts/convert_galaxea_usd.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/robots/galaxea"
MODELS = {
    "LEMO": ASSETS / "lemo_description",
    "A1Z_G1Z": ASSETS / "a1z_description/a1z_g1z_description",
    "A1Z_Flange": ASSETS / "a1z_description/a1z_flange_description",
}
COLLISION_APPROXIMATION = "convexDecomposition"
LEMO_RIGHT_GRIPPER = "R_gripper_finger_left_joint"
# Effective simulation drive fitted to measured openings in the AZ1 package replay.
LEMO_RIGHT_GRIPPER_STIFFNESS = 6000.0  # N/m
LEMO_RIGHT_GRIPPER_DAMPING = 28.0  # N s/m
LEMO_RIGHT_GRIPPER_MAX_FORCE = 30.0  # N

sys.path.insert(0, str(ROOT))
lab_source = Path(os.environ.get("ISAACLAB_PATH", ROOT / "third_party/IsaacLab")) / "source/isaaclab"
if lab_source.is_dir():
    sys.path.insert(0, str(lab_source))
from isaaclab.app import launch_simulation
from simulation_rl_infra import parse_launcher_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))


def source_info(name: str) -> tuple[Path, ET.Element, list[dict[str, str]]]:
    """Resolve every mesh before starting the importer; leave the source URDF intact."""
    package = MODELS[name]
    urdf = package / "urdf" / f"{name}.urdf"
    robot = ET.parse(urdf).getroot()
    mappings = [{"name": package.name, "path": str(package)}]
    for mesh in robot.findall(".//mesh"):
        prefix = f"package://{package.name}/"
        filename = mesh.attrib["filename"]
        if not filename.startswith(prefix):
            raise ValueError(f"Unexpected mesh URI in {urdf}: {filename}")
        path = package / filename.removeprefix(prefix)
        if not path.is_file():
            raise FileNotFoundError(path)
    return urdf, robot, mappings


def configure_lemo_right_gripper_drive(stage) -> None:
    """Set the active finger's effective drive on the standalone simulation asset."""
    from pxr import UsdPhysics

    path = stage.GetDefaultPrim().GetPath().AppendPath(f"Physics/{LEMO_RIGHT_GRIPPER}")
    drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(path), "linear")
    if not drive:
        raise RuntimeError(f"Missing active LEMO right finger drive: {path}")
    drive.GetStiffnessAttr().Set(LEMO_RIGHT_GRIPPER_STIFFNESS)
    drive.GetDampingAttr().Set(LEMO_RIGHT_GRIPPER_DAMPING)
    drive.GetMaxForceAttr().Set(LEMO_RIGHT_GRIPPER_MAX_FORCE)


def validate_usd(path: Path, robot: ET.Element) -> dict:
    """Check geometry, physics, names, limits, masses and asset dependencies."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

    stage = Usd.Stage.Open(str(path))
    if not stage or not stage.GetDefaultPrim():
        raise RuntimeError(f"USD has no default prim: {path}")
    prims = list(stage.Traverse())
    bodies = {p.GetName(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    frames = {p.GetName(): p for p in prims if p.IsA(UsdGeom.Xform)}
    joints = {p.GetName(): p for p in prims if p.IsA(UsdPhysics.Joint)}
    meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]
    colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    roots = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not roots or not meshes:
        raise RuntimeError("Missing articulation or mesh geometry")
    if robot.get("name") == "LEMO":
        root_joint = joints["root_joint"]
        if not root_joint.IsA(UsdPhysics.FixedJoint) or roots != [str(root_joint.GetPath())]:
            raise RuntimeError("LEMO must have a single articulation rooted at its fixed base joint")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or not math.isclose(
        UsdGeom.GetStageMetersPerUnit(stage), 1.0
    ):
        raise RuntimeError("Expected a Z-up stage in metres")
    for mesh in meshes:
        points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
        if not points or any(not math.isfinite(v) for point in points for v in point):
            raise RuntimeError(f"Empty or nonfinite mesh: {mesh.GetPath()}")
    lemo = robot.get("name") == "LEMO"
    mesh_approximation = "sdf" if lemo else COLLISION_APPROXIMATION
    analytic_colliders = Counter()
    sdf_settings = set()
    if lemo:
        expected = Counter(link.get("name") for link in robot.findall("link") for _ in link.findall("collision"))
        if Counter(prim.GetParent().GetName() for prim in colliders) != expected:
            raise RuntimeError("LEMO collision meshes do not cover the URDF collision geometry")
    for collider in colliders:
        if not collider.IsA(UsdGeom.Mesh):
            if lemo or not (collider.IsA(UsdGeom.Cube) or collider.IsA(UsdGeom.Sphere)):
                raise RuntimeError(f"Unsupported collision primitive: {collider.GetPath()}")
            analytic_colliders[collider.GetTypeName()] += 1
            continue
        approximation = UsdPhysics.MeshCollisionAPI(collider).GetApproximationAttr().Get()
        if approximation != mesh_approximation:
            raise RuntimeError(f"Collision approximation mismatch: {collider.GetPath()}: {approximation}")
        if lemo:
            schemas = collider.GetMetadata("apiSchemas").GetAppliedItems()
            if not {"PhysxSDFMeshCollisionAPI", "NewtonSDFCollisionAPI"}.issubset(schemas):
                raise RuntimeError(f"Missing SDF cooking API: {collider.GetPath()}")
            settings = tuple(collider.GetAttribute(attr).Get() for attr in (
                "physxSDFMeshCollision:sdfResolution", "physxSDFMeshCollision:sdfSubgridResolution",
                "newton:sdfMaxResolution",
            ))
            if not all(value and value > 0 for value in settings) or "NewtonMeshCollisionAPI" in schemas:
                raise RuntimeError(f"Invalid SDF configuration: {collider.GetPath()}")
            sdf_settings.add(settings)
    for link in robot.findall("link"):
        name = link.attrib["name"]
        if link.find("inertial") is None:
            if name not in frames or name in bodies:
                raise RuntimeError(f"Expected an attached frame without independent mass: {name}")
            continue
        body = bodies[name]
        expected_mass = float(link.find("inertial/mass").attrib["value"])
        mass_api = UsdPhysics.MassAPI(body)
        mass = mass_api.GetMassAttr().Get()
        if not math.isclose(mass, expected_mass, rel_tol=1e-5):
            raise RuntimeError(f"Mass mismatch for {body.GetPath()}: {mass} != {expected_mass}")
        origin = link.find("inertial/origin")
        com = np.fromstring(origin.attrib["xyz"], sep=" ")
        if not np.allclose(mass_api.GetCenterOfMassAttr().Get(), com, atol=1e-6):
            raise RuntimeError(f"Centre of mass mismatch: {body.GetPath()}")
        if not np.allclose(np.fromstring(origin.attrib["rpy"], sep=" "), 0):
            raise ValueError("This validator expects unrotated source inertial frames")
        inertia = {k: float(v) for k, v in link.find("inertial/inertia").attrib.items()}
        expected_inertia = np.array([
            [inertia["ixx"], inertia["ixy"], inertia["ixz"]],
            [inertia["ixy"], inertia["iyy"], inertia["iyz"]],
            [inertia["ixz"], inertia["iyz"], inertia["izz"]],
        ])
        rotation = np.array(Gf.Matrix3d(mass_api.GetPrincipalAxesAttr().Get())).T
        actual_inertia = rotation @ np.diag(mass_api.GetDiagonalInertiaAttr().Get()) @ rotation.T
        if not np.allclose(actual_inertia, expected_inertia, rtol=2e-5, atol=1e-8):
            raise RuntimeError(f"Inertia mismatch: {body.GetPath()}")
    mimic_count = 0
    attachment_frames = []
    for joint in robot.findall("joint"):
        kind = joint.attrib["type"]
        child = joint.find("child").attrib["link"]
        if child not in bodies:
            frame = frames[child]
            parent = frames[joint.find("parent").attrib["link"]]
            if kind != "fixed" or frame.GetParent() != parent or joint.attrib["name"] in joints:
                raise RuntimeError(f"Expected a fixed frame on {parent.GetPath()}: {frame.GetPath()}")
            origin = joint.find("origin")
            xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
            rpy = np.degrees(np.fromstring(origin.attrib["rpy"], sep=" "))
            rotation = (Gf.Rotation(Gf.Vec3d.XAxis(), rpy[0]) * Gf.Rotation(Gf.Vec3d.YAxis(), rpy[1])
                        * Gf.Rotation(Gf.Vec3d.ZAxis(), rpy[2]))
            expected = Gf.Matrix4d(1).SetRotate(rotation).SetTranslateOnly(Gf.Vec3d(*xyz))
            xform = UsdGeom.Xformable(frame)
            if xform.GetResetXformStack() or not Gf.IsClose(xform.GetLocalTransformation(), expected, 1e-6):
                raise RuntimeError(f"Fixed frame transform differs from URDF: {frame.GetPath()}")
            attachment_frames.append(child)
            continue
        prim = joints[joint.attrib["name"]]
        if kind == "fixed":
            if not prim.IsA(UsdPhysics.FixedJoint):
                raise RuntimeError(f"Expected fixed joint: {prim.GetPath()}")
            continue
        cls = UsdPhysics.RevoluteJoint if kind == "revolute" else UsdPhysics.PrismaticJoint
        if not prim.IsA(cls):
            raise RuntimeError(f"Joint type mismatch: {prim.GetPath()}")
        limit = joint.find("limit")
        factor = 180.0 / math.pi if kind == "revolute" else 1.0
        for bound in ("lower", "upper"):
            value = prim.GetAttribute(f"physics:{bound}Limit").Get()
            expected = float(limit.attrib[bound]) * factor
            if not math.isclose(value, expected, rel_tol=1e-5, abs_tol=1e-6):
                raise RuntimeError(f"Joint limit mismatch: {prim.GetPath()}, {bound}")
        mimic = joint.find("mimic")
        axis = "angular" if kind == "revolute" else "linear"
        expected_velocity = float(limit.attrib["velocity"]) * factor
        if not math.isclose(prim.GetAttribute("newton:velocityLimit").Get(), expected_velocity, rel_tol=1e-5):
            raise RuntimeError(f"Velocity limit mismatch: {prim.GetPath()}")
        if mimic is not None:
            # Isaac Sim 6.2 consumes NewtonMimicAPI directly for PhysX as well.
            if not prim.HasAPI("NewtonMimicAPI"):
                raise RuntimeError(f"Mimic constraint missing: {prim.GetPath()}")
            targets = prim.GetRelationship("newton:mimicJoint").GetTargets()
            if targets != [joints[mimic.attrib["joint"]].GetPath()]:
                raise RuntimeError(f"Mimic reference mismatch: {prim.GetPath()}")
            for attribute, expected in (
                ("newton:mimicCoef0", float(mimic.get("offset", "0")) * factor),
                ("newton:mimicCoef1", float(mimic.get("multiplier", "1"))),
            ):
                if not math.isclose(prim.GetAttribute(attribute).Get(), expected, abs_tol=1e-6):
                    raise RuntimeError(f"Mimic coefficient mismatch: {prim.GetPath()}")
            if prim.HasAPI(UsdPhysics.DriveAPI, axis):
                raise RuntimeError(f"Mimic follower must be passive: {prim.GetPath()}")
            mimic_count += 1
        else:
            drive = UsdPhysics.DriveAPI(prim, axis)
            effort = float(limit.attrib["effort"])
            if robot.get("name") == "LEMO" and joint.get("name") == LEMO_RIGHT_GRIPPER:
                effort = LEMO_RIGHT_GRIPPER_MAX_FORCE
                gains = (drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get())
                if gains != (LEMO_RIGHT_GRIPPER_STIFFNESS, LEMO_RIGHT_GRIPPER_DAMPING):
                    raise RuntimeError(f"Calibrated drive gains mismatch: {prim.GetPath()}")
            if not math.isclose(drive.GetMaxForceAttr().Get(), effort, rel_tol=1e-5):
                raise RuntimeError(f"Drive effort limit mismatch: {prim.GetPath()}")
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    if len(layers) != 1 or unresolved or assets:
        raise RuntimeError(f"Standalone USD has external layers or assets: {layers}, {assets}, {unresolved}")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
        stage.GetDefaultPrim()
    ).ComputeAlignedRange()
    report = {
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "rigid_bodies": len(bodies),
        "source_joints": len(robot.findall("joint")),
        "fixed_attachment_frames": attachment_frames,
        "revolute_joints": sum(p.IsA(UsdPhysics.RevoluteJoint) for p in prims),
        "prismatic_joints": sum(p.IsA(UsdPhysics.PrismaticJoint) for p in prims),
        "mimic_joints": mimic_count,
        "articulation_roots": roots,
        "meshes": len(meshes),
        "collision_prims": len(colliders),
        "analytic_colliders": dict(sorted(analytic_colliders.items())),
        "collision_approximation": mesh_approximation,
        "bounds_min_m": list(bounds.GetMin()),
        "bounds_max_m": list(bounds.GetMax()),
        "external_assets": [],
        "checks": ["meshes", "collision_approximation", "masses", "centres_of_mass", "inertias", "joint_types",
                   "joint_limits", "velocity_limits", "drive_effort_limits", "mimic_constraints",
                   "passive_mimic_followers", "standalone_dependencies"],
    }
    if lemo:
        report["sdf_settings"] = [
            {"physx_resolution": r, "physx_subgrid_resolution": s, "newton_max_resolution": n}
            for r, s, n in sorted(sdf_settings)
        ]
        report["checks"].extend(["urdf_collision_coverage", "physx_and_newton_sdf_schemas"])
    return report


def make_mimic_followers_passive(stage, robot: ET.Element) -> None:
    """Avoid two position drives fighting over one mechanically coupled gripper."""
    from pxr import UsdPhysics

    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    for joint in robot.findall("joint"):
        if joint.find("mimic") is None:
            continue
        prim = joints[joint.attrib["name"]]
        axis = "angular" if joint.attrib["type"] == "revolute" else "linear"
        prim.RemoveAPI(UsdPhysics.DriveAPI, axis)
        for prop in list(prim.GetProperties()):
            if prop.GetName().startswith(f"drive:{axis}:"):
                prim.RemoveProperty(prop.GetName())


def main(args: argparse.Namespace) -> int:
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from pxr import Usd, UsdPhysics
    from lemo_appearance import add_lemo_appearance
    from lemo_cameras import add_lemo_cameras
    from simulation_rl_infra.envs.scene.robot_mounts import move_articulation_root

    for name in args.models:
        urdf, robot, mappings = source_info(name)
        destination = MODELS[name] / "usd" / f"{name}.usd"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"galaxea_{name}_") as scratch:
            cfg = UrdfConverterCfg(
                asset_path=str(urdf),
                usd_dir=scratch,
                force_usd_conversion=True,
                make_instanceable=False,
                fix_base=True,
                merge_fixed_joints=False,
                collision_type="Convex Decomposition",
                self_collision=False,
                ros_package_paths=mappings,
                run_asset_transformer=False,
                run_multi_physics_conversion=True,
                joint_drive=UrdfConverterCfg.JointDriveCfg(
                    drive_type="force",
                    target_type="position",
                    gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=1.0),
                ),
            )
            converted = UrdfConverter(cfg)
            stage = Usd.Stage.Open(converted.usd_path)
            make_mimic_followers_passive(stage, robot)
            # Embed meshes and all composed layers so each delivered USD can be moved alone.
            pending = destination.with_suffix(".pending.usd")
            try:
                stage.Flatten(addSourceFileComment=False).Export(str(pending))
                flat = Usd.Stage.Open(str(pending))
                flat.GetRootLayer().documentation = f"{name} robot from {urdf.name}."
                if name == "LEMO":
                    from prepare_lemo_collision_usd import configure_lemo_sdf

                    # PhysX recognizes a fixed-base articulation when the root API is on
                    # its mounting joint. Keep body0 so scene clones can place the anchor.
                    joint_path = flat.GetDefaultPrim().GetPath().AppendPath("Physics/root_joint")
                    root_joint = UsdPhysics.FixedJoint.Get(flat, joint_path)
                    base_path, = root_joint.GetBody1Rel().GetTargets()
                    move_articulation_root(flat.GetPrimAtPath(base_path), root_joint.GetPrim())
                    add_lemo_appearance(flat)
                    cameras = add_lemo_cameras(flat, robot, MODELS[name])
                    configure_lemo_right_gripper_drive(flat)
                    configure_lemo_sdf(flat)
                else:
                    # Multi-physics conversion can emit convexHull on individual meshes.
                    for prim in flat.Traverse():
                        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                            UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set(COLLISION_APPROXIMATION)
                flat.GetRootLayer().Save()
                report = validate_usd(pending, robot)
                os.replace(pending, destination)
            finally:
                pending.unlink(missing_ok=True)
        report.update({
            "urdf": str(urdf.relative_to(ROOT)),
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "usd": str(destination.relative_to(ROOT)),
            "usd_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "fix_base": True,
            "self_collision": False,
            "drive_stiffness": 100.0,
            "drive_damping": 1.0,
            "mimic_follower_drives": False,
        })
        if name == "LEMO":
            report["cameras"] = cameras
            report["drive_overrides"] = {
                LEMO_RIGHT_GRIPPER: {
                    "stiffness_N_per_m": LEMO_RIGHT_GRIPPER_STIFFNESS,
                    "damping_N_s_per_m": LEMO_RIGHT_GRIPPER_DAMPING,
                    "max_force_N": LEMO_RIGHT_GRIPPER_MAX_FORCE,
                },
            }
        destination.with_suffix(".validation.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"[ok] {destination}: {report['rigid_bodies']} bodies, "
              f"{report['revolute_joints']} revolute + {report['prismatic_joints']} prismatic joints, "
              f"{report['mimic_joints']} mimic constraints", flush=True)
    return 0


if __name__ == "__main__":
    args = parse_launcher_args(parser)
    with launch_simulation(None, args):
        raise SystemExit(main(args))
