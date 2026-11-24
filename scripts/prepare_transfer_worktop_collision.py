#!/usr/bin/env python3
"""Build the transfer table's static collider from the top of its folded sheet-metal CAD."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, Vt


SCENE = Path(__file__).resolve().parents[1] / "assets/Sences/ConveyorBelt.usd"
WORKTOP = "/World/pipline/AssemblyLine/TransferTable/Worktop/Part_250"


def prepare(scene: Path) -> None:
    stage = Usd.Stage.Open(str(scene))
    visual = UsdGeom.Mesh.Get(stage, WORKTOP + "/Visual")
    collider = UsdGeom.Mesh.Get(stage, WORKTOP + "/Collision")
    if not visual or not collider or visual.GetLocalTransformation() != collider.GetLocalTransformation():
        raise ValueError(f"Expected aligned Visual and Collision meshes at {WORKTOP}")
    if not np.all(np.asarray(visual.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Expected a triangulated worktop CAD mesh")

    points = np.asarray(visual.GetPointsAttr().Get())
    faces = np.asarray(visual.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    triangles = points[faces]
    bottom_z, top_z = points[:, 2].min(), points[:, 2].max()
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    on_top = np.all(triangles[:, :, 2] >= top_z - 1.e-6, axis=1)
    top = faces[on_top & (normals[:, 2] > 0)]
    if not len(top):
        raise ValueError("Worktop CAD has no horizontal upper face")

    indices, remapped = np.unique(top, return_inverse=True)
    top = remapped.reshape(-1, 3)
    upper = points[indices].copy()
    upper[:, 2] = top_z
    lower = upper.copy()
    lower[:, 2] = bottom_z
    n = len(upper)
    # Preserve the concave outline. Only exposed edges connect to the lower face.
    edges = Counter((a, b) for face in top for a, b in zip(face, np.roll(face, -1)))
    if any(count != 1 for count in edges.values()):
        raise ValueError("Worktop top faces have overlapping or inconsistently wound edges")
    sides = []
    for a, b in edges:
        if (b, a) not in edges:
            sides.extend(((a, b + n, b), (a, a + n, b + n)))
    solid_faces = np.vstack([top, top[:, ::-1] + n, sides]).astype(np.int32)
    solid_points = Vt.Vec3fArray.FromNumpy(np.vstack([upper, lower]))
    collider.CreatePointsAttr(solid_points)
    collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(solid_faces), 3, dtype=np.int32)))
    collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(solid_faces.ravel()))
    collider.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(solid_points))
    collider.GetNormalsAttr().Block()
    collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SCENE)
    prepare(parser.parse_args().scene)
