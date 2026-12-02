#!/usr/bin/env python3
"""Repair conveyor rigid-body ownership in the authored GUI task scene.

Rigid bodies belong on Part_* Xforms; their Collision children supply shapes,
and Visual children remain render-only. Configure the flow from the two
straight conveyors into the wide belt, through the transfer station and out
along the diagonal conveyors. This uses the existing, verified Isaac Sim
kinematic-velocity conveyor convention and changes only the scene override layer.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
SPEED = 0.15
DIAGONAL = SPEED / math.sqrt(2)
BELTS = {
    "WideConveyor/Belts/Part_281": (SPEED, 0.0, 0.0),
    "StraightConveyor_01/Belts/Part_195": (0.0, -SPEED, 0.0),
    "StraightConveyor_02/Belts/Part_120": (0.0, -SPEED, 0.0),
    "SplitBeltConveyor/Belts/Part_045": (DIAGONAL, DIAGONAL, 0.0),
    "SplitBeltConveyor/Belts/Part_171": (DIAGONAL, DIAGONAL, 0.0),
    "EndConveyor/Belts/Part_155": (DIAGONAL, DIAGONAL, 0.0),
}


def remove_visual_physics(prim):
    # String schema operations also preserve correctness outside Kit, where
    # PhysxSchema may not be registered in the Python USD plugin registry.
    for schema in (
        "PhysicsRigidBodyAPI", "PhysxRigidBodyAPI", "PhysicsMassAPI",
        "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI",
        "PhysxTriangleMeshCollisionAPI", "PhysxConvexHullCollisionAPI",
        "PhysxSurfaceVelocityAPI",
    ):
        prim.RemoveAppliedSchema(schema)
    for attr in list(prim.GetAttributes()):
        if attr.GetName().startswith(("physics:", "physx")):
            prim.RemoveProperty(attr.GetName())


def configure(scene: Path, pipeline_root: str):
    stage = Usd.Stage.Open(str(scene))
    stage.SetEditTarget(stage.GetRootLayer())
    paths = [f"{pipeline_root}/{relative}" for relative in BELTS]
    for path in paths:
        for suffix in ("", "/Visual", "/Collision"):
            if not stage.GetPrimAtPath(path + suffix):
                raise ValueError(f"Missing conveyor prim: {path + suffix}")
    source_hash = hashlib.sha256(scene.read_bytes()).hexdigest()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_dir = ROOT / "outputs/asset_validation/conveyor_gui" / f"writeback_{stamp}"
    backup_dir.mkdir(parents=True)
    backup = backup_dir / "ConveyorBelt.before.usd"
    shutil.copy2(scene, backup)
    root_before = stage.GetRootLayer().ExportToString()
    transforms_before = {
        str(p.GetPath()): UsdGeom.Xformable(p).GetLocalTransformation()
        for p in stage.Traverse() if p.IsA(UsdGeom.Xform) or p.IsA(UsdGeom.Mesh)
    }
    records = []
    line_pose = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(pipeline_root))
    line_rotation = line_pose.RemoveScaleShear().ExtractRotation()
    for relative, local_velocity in BELTS.items():
        # PhysicsRigidBodyAPI and the task's plate driver consume world-space velocities.
        velocity = line_rotation.TransformDir(Gf.Vec3d(*local_velocity))
        path = f"{pipeline_root}/{relative}"
        part = stage.GetPrimAtPath(path)
        if relative == "WideConveyor/Belts/Part_281":
            roller = stage.GetPrimAtPath(f"{pipeline_root}/WideConveyor/Rollers/Part_233/Collision")
            if not roller or not roller.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"Missing discharge roller collider for {path}")
            part.CreateRelationship("simrl:dischargeRoller").SetTargets([roller.GetPath()])
        visual = stage.GetPrimAtPath(path + "/Visual")
        collision = stage.GetPrimAtPath(path + "/Collision")
        remove_visual_physics(visual)
        # Prevent an accidental nested rigid body on the collision mesh.
        collision.RemoveAppliedSchema("PhysicsRigidBodyAPI")
        collision.RemoveAppliedSchema("PhysxRigidBodyAPI")
        rb = UsdPhysics.RigidBodyAPI.Apply(part)
        part.AddAppliedSchema("PhysxRigidBodyAPI")
        rb.CreateRigidBodyEnabledAttr(True)
        rb.CreateKinematicEnabledAttr(True)
        rb.CreateVelocityAttr(Gf.Vec3f(*velocity))
        rb.CreateAngularVelocityAttr(Gf.Vec3f(0))
        UsdPhysics.CollisionAPI.Apply(collision).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(collision).CreateApproximationAttr("convexHull")
        collision.AddAppliedSchema("PhysxConvexHullCollisionAPI")
        records.append({"body": path, "collision": str(collision.GetPath()),
                        "velocity_world_mps": list(velocity), "speed_mps": SPEED})

    pending = scene.with_suffix(".conveyor_fix.pending.usd")
    try:
        stage.GetRootLayer().Export(str(pending))
        loaded = Usd.Stage.Open(str(pending))
        for record in records:
            parent = loaded.GetPrimAtPath(record["body"])
            visual = loaded.GetPrimAtPath(record["body"] + "/Visual")
            collision = loaded.GetPrimAtPath(record["collision"])
            assert parent.HasAPI(UsdPhysics.RigidBodyAPI)
            assert UsdPhysics.RigidBodyAPI(parent).GetKinematicEnabledAttr().Get()
            assert not visual.HasAPI(UsdPhysics.RigidBodyAPI)
            assert not visual.HasAPI(UsdPhysics.CollisionAPI)
            assert not collision.HasAPI(UsdPhysics.RigidBodyAPI)
            assert collision.GetParent() == parent
            assert UsdPhysics.CollisionAPI(collision).GetCollisionEnabledAttr().Get()
            assert UsdPhysics.MeshCollisionAPI(collision).GetApproximationAttr().Get() == "convexHull"
            assert Gf.IsClose(UsdPhysics.RigidBodyAPI(parent).GetVelocityAttr().Get(),
                              Gf.Vec3f(*record["velocity_world_mps"]), 1e-7)
        for path, expected in transforms_before.items():
            assert UsdGeom.Xformable(loaded.GetPrimAtPath(path)).GetLocalTransformation() == expected, path
        # Do not overwrite another editor's save that arrived during this repair.
        if hashlib.sha256(scene.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError("Scene changed on disk during repair; current user save was preserved")
        os.replace(pending, scene)
    finally:
        pending.unlink(missing_ok=True)
    (backup_dir / "before.usda").write_text(root_before)
    (backup_dir / "after.usda").write_text(stage.GetRootLayer().ExportToString())
    report = {"scene": str(scene), "backup": str(backup), "before_sha256": source_hash,
              "after_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(), "belts": records,
              "checks": ["rigid_body_owns_child_collision", "no_visual_collision_or_rigid_body",
                         "no_nested_collision_rigid_body", "world_transforms_preserved", "configured_belt_velocities"]}
    (backup_dir / "repair.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=ROOT / "assets/Sences/ConveyorBelt.usd")
    parser.add_argument("--pipeline-root", default="/World/pipline/AssemblyLine")
    args = parser.parse_args()
    configure(args.scene.resolve(strict=True), args.pipeline_root.rstrip("/"))
