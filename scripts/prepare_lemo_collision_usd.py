"""Generate the optional LEMO PhysX GPU collision asset from the standard USD.

Rebuilding requires the lab3 interpreter with trimesh, scipy, vtk, open3d
and pymeshfix 0.18.1. Isaac Sim can load the finished USD directly.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import open3d as o3d
import pymeshfix
import trimesh
import vtk
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.ndimage import binary_fill_holes, gaussian_filter
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets/robots/galaxea/lemo_description/usd"


def voxelize_solid(part, origin, dims, pitch):
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(part.vertices), deep=True))
    faces = vtk.vtkCellArray()
    offsets = np.arange(0, part.faces.size + 1, 3, dtype=np.int64)
    faces.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(part.faces.ravel()), deep=True))
    surface = vtk.vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(faces)

    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(surface)
    stencil.SetOutputOrigin(origin)
    stencil.SetOutputSpacing(pitch, pitch, pitch)
    stencil.SetOutputWholeExtent(0, int(dims[0] - 1), 0, int(dims[1] - 1), 0, int(dims[2] - 1))
    mask = vtk.vtkImageStencilToImage()
    mask.SetInputConnection(stencil.GetOutputPort())
    mask.SetInsideValue(1)
    mask.SetOutsideValue(0)
    mask.SetOutputScalarTypeToUnsignedChar()
    mask.Update()
    return vtk_to_numpy(mask.GetOutput().GetPointData().GetScalars()).reshape(tuple(dims[::-1])).copy()


def outer_surface(source, pitch=0.0005):
    # CAD exports include thin internal void shells. The collision surface describes
    # the union of the positive-volume solids, including the wrist's compound parts.
    parts = [part for part in source.split(only_watertight=False) if part.is_volume]
    if not parts:
        raise ValueError("No closed solid component found")
    origin = np.floor(source.bounds[0] / pitch) * pitch - 4.5 * pitch
    dims = np.ceil((source.bounds[1] - origin) / pitch).astype(int) + 6
    mask = np.zeros(tuple(dims[::-1]), dtype=np.uint8)
    for part in parts:
        mask |= voxelize_solid(part, origin, dims, pitch)
    # A half-millimetre lattice and a small smoothing radius suppress isolated
    # slivers. Sealed cavities are inaccessible to another robot link.
    labels = binary_fill_holes(gaussian_filter(mask.astype(np.float32), sigma=1.0) > 0.5)
    grid = vtk.vtkImageData()
    grid.SetDimensions(*dims)
    grid.SetOrigin(*origin)
    grid.SetSpacing(pitch, pitch, pitch)
    grid.GetPointData().SetScalars(numpy_to_vtk(labels.ravel().astype(np.uint8), deep=True))
    contour = vtk.vtkSurfaceNets3D()
    contour.SetInputData(grid)
    contour.SetValue(0, 1)
    contour.SetOutputMeshTypeToTriangles()
    contour.SetNumberOfIterations(12)
    contour.SetConstraintScale(1.0)
    contour.Update()
    surface = contour.GetOutput()
    decimate = vtk.vtkDecimatePro()
    decimate.SetInputData(surface)
    decimate.SetTargetReduction(max(0.0, 1.0 - 20000 / surface.GetNumberOfPolys()))
    decimate.PreserveTopologyOn()
    decimate.SplittingOff()
    decimate.BoundaryVertexDeletionOff()
    decimate.Update()
    simplified = decimate.GetOutput()
    vertices = vtk_to_numpy(simplified.GetPoints().GetData())
    faces = vtk_to_numpy(simplified.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    vertices, faces = pymeshfix.clean_from_arrays(
        np.ascontiguousarray(vertices, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32),
        remove_smallest_components=False)
    model = trimesh.Trimesh(vertices=vertices, faces=faces)
    if model.is_watertight and model.volume < 0:
        model.invert()
    if not model.is_volume:
        raise ValueError("The reconstructed exterior is open or inconsistently oriented")
    exterior = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(model.vertices),
        o3d.utility.Vector3iVector(model.faces),
    )
    if exterior.is_self_intersecting():
        raise ValueError("The reconstructed exterior contains intersecting triangles")
    return model


def build(source: Path, output: Path):
    original = Usd.Stage.Open(str(source.resolve()))
    if not original or not original.GetDefaultPrim():
        raise ValueError(f"Could not open a LEMO robot at {source}")
    names = {f"{side}_arm_link{i}" for side in ("L", "R") for i in (2, 5, 6)}
    settings = []
    for prim in original.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        body = prim.GetParent()
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if body and body.GetName() in names:
            settings.append((body.GetName(), prim.GetPath()))
    if len(settings) != len(names) or {name for name, path in settings} != names:
        raise ValueError("Expected one collision mesh on each of the six LEMO links")
    out = Sdf.Layer.CreateNew(str(output.resolve()))
    out.TransferContent(original.GetRootLayer())
    stage = Usd.Stage.Open(out)
    cache = {}
    for _, path in settings:
        prim = stage.GetPrimAtPath(path)
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if not np.all(counts == 3) or mesh.GetOrientationAttr().Get() != "rightHanded":
            raise ValueError(f"Expected a right-handed triangle mesh on {path}")
        triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        key = (points.tobytes(), triangles.tobytes())
        if key not in cache:
            cache[key] = outer_surface(trimesh.Trimesh(vertices=points, faces=triangles))
        shell = cache[key]
        vertices = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(shell.vertices, dtype=np.float32))
        mesh.GetPointsAttr().Set(vertices)
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(shell.faces), 3, np.int32)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(shell.faces.ravel(), np.int32)))
        mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(vertices))
        prim.RemoveProperty("primvars:normals")
        prim.RemoveProperty("primvars:normals:indices")
        if not UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("sdf"):
            raise RuntimeError(f"Could not set SDF approximation on {path}")
        # Applied schema identifiers work in both Kit and standalone OpenUSD.
        prim.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
        prim.CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int, custom=False,
                             variability=Sdf.VariabilityUniform).Set(256)
        prim.CreateAttribute("physxSDFMeshCollision:sdfSubgridResolution", Sdf.ValueTypeNames.Int, custom=False,
                             variability=Sdf.VariabilityUniform).Set(6)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        # Local offsets calibrated with the right link2/link6 contact under load.
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float,
                             custom=False).Set(0.00225)
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float,
                             custom=False).Set(0.0035)
    out.Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ASSET_DIR / "LEMO.usd")
    parser.add_argument("--output", type=Path, default=ASSET_DIR / "LEMO_precise_physx.usd")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == args.source.resolve():
        parser.error("Choose an output path distinct from the original robot USD")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        generated = Path(tmp) / output.name
        build(args.source, generated)
        generated.replace(output)


if __name__ == "__main__":
    main()
