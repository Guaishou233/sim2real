#!/usr/bin/env python3
"""Normalize the conveyor CAD to Z-up with its root at the bounding-box centre.

The correction is authored on both meshes, beneath the editable root Xforms.
Source mesh coordinates/topology and the photo material profile remain valid.
Rerunning this operation replaces the correction instead of accumulating it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdUtils

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = "/World/AssemblyLine/base_link"
CORRECTION_OP = "xformOp:transform:sourceToAsset"


def bounds(stage):
    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
        stage.GetDefaultPrim()).ComputeAlignedRange()


def normalize_asset_frame(stage):
    if stage.GetDefaultPrim().GetPath().pathString != "/World":
        raise ValueError("Expected the conveyor's /World default prim")
    # Asset placement belongs to the parent when referencing the delivered USD.
    for path in ("/World", "/World/AssemblyLine", SOURCE_ROOT):
        prim = stage.GetPrimAtPath(path)
        if not prim or not Gf.IsClose(UsdGeom.Xformable(prim).GetLocalTransformation(), Gf.Matrix4d(1), 1e-10):
            raise ValueError(f"Expected an identity asset-root transform: {path}")
    meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath(SOURCE_ROOT)) if p.IsA(UsdGeom.Mesh)]
    if len(meshes) != 2:
        raise ValueError("Expected the paired visual and collision meshes")
    source_ops = {}
    for prim in meshes:
        xf = UsdGeom.Xformable(prim)
        ops = [op for op in xf.GetOrderedXformOps() if op.GetOpName() != CORRECTION_OP]
        source_ops[str(prim.GetPath())] = ops
        xf.SetXformOpOrder(ops)
    source_bounds = bounds(stage)
    centre = source_bounds.GetMidpoint()
    # USD matrices act on row vectors: p_asset = (p_source - centre) * Rx(180).
    # Exact sign flips avoid numerical noise from sin(pi).
    correction = Gf.Matrix4d(
        1, 0, 0, 0,
        0, -1, 0, 0,
        0, 0, -1, 0,
        -centre[0], centre[1], centre[2], 1,
    )
    for prim in meshes:
        xf = UsdGeom.Xformable(prim)
        attr = prim.GetAttribute(CORRECTION_OP)
        op = UsdGeom.XformOp(attr) if attr else xf.AddTransformOp(
            UsdGeom.XformOp.PrecisionDouble, "sourceToAsset")
        op.Set(correction)
        # First in xformOpOrder is the outer transform, after the URDF pose.
        xf.SetXformOpOrder([op, *source_ops[str(prim.GetPath())]])
    normalized = bounds(stage)
    if not np.allclose(normalized.GetMidpoint(), 0, atol=1e-9):
        raise ValueError("Asset bounds are not centred on the root")
    if not np.allclose(normalized.GetSize(), source_bounds.GetSize(), atol=1e-9):
        raise ValueError("Coordinate correction changed the assembly dimensions")
    stage.GetDefaultPrim().SetCustomDataByKey("assemblyLineFrame", {
        "convention": "Z_up_bbox_center",
        "sourceCenter": Gf.Vec3d(centre),
        "rotateXDegrees": 180.0,
        "floorPlacementZ": float(-normalized.GetMin()[2]),
    })
    return {
        "convention": "Z_up_bbox_center", "source_center_m": list(centre),
        "source_rotation_x_degrees": 180.0,
        "root_pivot_m": [0.0, 0.0, 0.0],
        "bounds_min_m": list(normalized.GetMin()), "bounds_max_m": list(normalized.GetMax()),
        "size_m": list(normalized.GetSize()), "floor_placement_z_m": float(-normalized.GetMin()[2]),
        "correction_op": CORRECTION_OP,
    }


def validate_asset_frame(stage):
    actual = bounds(stage)
    if not np.allclose(actual.GetMidpoint(), 0, atol=1e-9):
        raise ValueError("Root origin does not coincide with the assembly centre")
    visual = UsdGeom.Mesh(stage.GetPrimAtPath(SOURCE_ROOT + "/visual_0"))
    collider = UsdGeom.Mesh(stage.GetPrimAtPath(SOURCE_ROOT + "/collision_0"))
    cache = UsdGeom.XformCache()
    visual_transform = cache.GetLocalToWorldTransform(visual.GetPrim())
    if not Gf.IsClose(visual_transform, cache.GetLocalToWorldTransform(collider.GetPrim()), 1e-10):
        raise ValueError("Visual and collision transforms differ")
    for mesh in (visual, collider):
        ops = UsdGeom.Xformable(mesh).GetOrderedXformOps()
        if [op.GetOpName() for op in ops].count(CORRECTION_OP) != 1:
            raise ValueError("Expected exactly one source-to-asset correction")
    # In this CAD, the conveyor working surfaces face source -Z.
    if visual_transform.TransformDir(Gf.Vec3d(0, 0, -1))[2] < .999:
        raise ValueError("Conveyor working surfaces must face world +Z")
    return actual


def main(destination):
    stage = Usd.Stage.Open(str(destination))
    report = normalize_asset_frame(stage)
    pending = destination.with_suffix(".frame.pending.usd")
    try:
        stage.GetRootLayer().Export(str(pending))
        loaded = Usd.Stage.Open(str(pending))
        validate_asset_frame(loaded)
        _, _, unresolved = UsdUtils.ComputeAllDependencies(str(pending))
        if unresolved:
            raise ValueError(f"Unresolved assets after frame correction: {unresolved}")
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    validation = destination.with_suffix(".validation.json")
    data = json.loads(validation.read_text()) if validation.exists() else {}
    data["asset_frame"] = report
    for key in ("bounds_min_m", "bounds_max_m", "size_m"):
        data[key] = report[key]
    data["usd_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    # Previous renders used a camera that compensated for the old CAD frame.
    data.get("appearance", {}).pop("render_validation", None)
    for check in ("upright_z_up", "centred_root_pivot", "visual_collision_frame_alignment"):
        if check not in data.setdefault("checks", []):
            data["checks"].append(check)
    validation.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, default=ROOT / "assets/Sences/流水线.usd")
    main(parser.parse_args().usd.resolve())
