#!/usr/bin/env python3
"""Rebuild the single Piper J8 convex collider from the two finger parts in J8.dae."""

from __future__ import annotations

import argparse
from pathlib import Path

import collada
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Vt


ASSET_DIR = Path(__file__).resolve().parents[1] / "assets/robots/piper"
FINGER_PARTS = {"Material-塑胶_047-material", "Material-塑胶_048-material"}


def finger_surface(dae):
    """Read the DAE scene's bound triangles, including each geometry's node transform."""
    doc = collada.Collada(str(dae))
    if doc.assetInfo.upaxis != "Z_UP" or doc.assetInfo.unitmeter != 1.0:
        raise ValueError(f"Expected Piper's meter-scale Z-up DAE: {dae}")
    points, faces, selected = [], [], set()
    offset = 0
    for geometry in doc.scene.objects("geometry"):
        for part in geometry.primitives():
            if part.material.id in FINGER_PARTS:
                vertices = np.asarray(part.vertex, dtype=np.float32)
                faces.append(np.asarray(part.vertex_index, dtype=np.int32) + offset)
                points.append(vertices)
                selected.add(part.material.id)
                offset += len(vertices)
    if selected != FINGER_PARTS:
        raise ValueError(f"Missing J8 finger geometry in {dae}: {FINGER_PARTS - selected}")
    return np.concatenate(points), np.concatenate(faces)


def prepare(asset_dir):
    points, faces = finger_surface(asset_dir / "meshes/dae/J8.dae")
    stage = Usd.Stage.Open(str(asset_dir / "configuration/piper_physics.usd"))
    # Clearing the reference here affects only the guide-purpose collision branch.
    # /visuals/link8 continues to reference the complete, material-bound CAD mesh.
    branch = stage.GetPrimAtPath("/colliders/link8/J8")
    if not branch:
        raise ValueError("Expected the single Piper imported collision branch /colliders/link8/J8")
    branch.GetReferences().SetReferences([])
    group = UsdGeom.Xform.Define(stage, "/colliders/link8/J8/Scene").GetPrim()
    group.RemoveAPI(UsdPhysics.CollisionAPI)
    group.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    group.RemoveProperty("physics:approximation")
    mesh = UsdGeom.Mesh.Define(stage, group.GetPath().AppendChild("mesh"))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([points.min(axis=0), points.max(axis=0)])))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    stage.GetRootLayer().Save()
    return mesh.GetPath()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    print(prepare(parser.parse_args().asset_dir))
