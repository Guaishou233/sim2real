"""Build SDF collision meshes for every collider in a flattened LEMO robot USD.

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


def _closed_positive_parts(source):
    parts = []
    skipped_area = 0.0
    for part in source.split(only_watertight=False):
        if not part.is_watertight:
            # The base CAD has a hairline slit. Cap a small single boundary loop
            # in place, preserving the entire motor housing attached to the stand.
            boundary = part.edges[np.bincount(part.edges_unique_inverse)[part.edges_unique_inverse] == 1]
            ends = np.unique(boundary)
            if len(ends) >= 3 and np.linalg.norm(np.ptp(part.vertices[ends], axis=0)) <= 0.001:
                centre = part.vertices[ends].mean(axis=0)
                caps = np.column_stack((boundary[:, 1], boundary[:, 0], np.full(len(boundary), len(part.vertices))))
                candidate = trimesh.Trimesh(vertices=np.vstack((part.vertices, centre)),
                                            faces=np.vstack((part.faces, caps)), process=False)
                if candidate.is_volume:
                    part = candidate
        if part.is_volume:
            parts.append(part)
        elif not part.is_watertight or not part.is_winding_consistent:
            # The camera STL also has zero-area fragments at repeated CAD seams.
            skipped_area += part.area
    if not parts or skipped_area > source.area * 1.0e-3:
        raise ValueError(f"Substantial unclosed CAD surface ({skipped_area:.8f} m² of {source.area:.6f} m²)")
    return parts


def _self_intersects(model):
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(model.vertices), o3d.utility.Vector3iVector(model.faces),
    ).is_self_intersecting()


def _repair_mesh(vertices, faces):
    vertices, faces = pymeshfix.clean_from_arrays(
        np.ascontiguousarray(vertices, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32),
        remove_smallest_components=False)
    model = trimesh.Trimesh(vertices=vertices, faces=faces)
    if model.is_watertight and model.volume < 0:
        model.invert()
    return model


def outer_surface(source, pitch):
    # Keep valid single-piece source CAD exact. Other links contain intersecting
    # assembly solids or negative-volume cavity shells inside the exterior.
    if source.is_volume and source.body_count == 1 and not _self_intersects(source):
        return source
    parts = _closed_positive_parts(source)
    origin = np.floor(source.bounds[0] / pitch) * pitch - 4.5 * pitch
    dims = np.ceil((source.bounds[1] - origin) / pitch).astype(int) + 6
    mask = np.zeros(tuple(dims[::-1]), dtype=np.uint8)
    for part in parts:
        mask |= voxelize_solid(part, origin, dims, pitch)
    # A small smoothing radius suppresses isolated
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
    model = _repair_mesh(vertices, faces)
    if not model.is_volume or np.max(np.abs(source.bounds - model.bounds)) > 3 * pitch:
        # On the long stand, repairing disconnected SurfaceNets fragments together
        # can cut off a section of the rail. Separate real surfaces from loose
        # triangles before patching each component independently.
        contour_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        repaired = []
        for part in contour_mesh.split(only_watertight=False):
            if len(part.faces) < 4 or (part.is_volume and part.volume < pitch**3 and max(part.extents) < 3 * pitch):
                continue
            if part.is_volume and not _self_intersects(part):
                repaired.append(part)
            else:
                repaired.append(_repair_mesh(part.vertices, part.faces))
        model = trimesh.util.concatenate(repaired)
    if not model.is_volume:
        raise ValueError("The reconstructed exterior is open or inconsistently oriented")
    if _self_intersects(model):
        raise ValueError("The reconstructed exterior contains intersecting triangles")
    if np.max(np.abs(source.bounds - model.bounds)) > 3 * pitch:
        raise ValueError(f"Surface reconstruction lost an extremity: {source.bounds} vs {model.bounds}")
    return model


def _write_shell(mesh, cache):
    if mesh.GetOrientationAttr().Get() != "rightHanded" or not np.all(
        np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3
    ):
        raise ValueError(f"Expected a right-handed triangle mesh at {mesh.GetPath()}")
    # Only the base is authored in mm. Its local scale converts the geometry
    # to m. Bake it on the collider so both SDF cookers see the physical sizes.
    scale_ops = [op for op in mesh.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale]
    if len(scale_ops) != 1:
        raise ValueError(f"Expected an importer scale op at {mesh.GetPath()}")
    scale = np.asarray(scale_ops[0].Get(), dtype=np.float64)
    if np.any(scale <= 0) or not np.allclose(scale, scale[0]):
        raise ValueError(f"Unexpected LEMO mesh scale at {mesh.GetPath()}: {scale}")
    points = np.asarray(mesh.GetPointsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    key = (scale.tobytes(), points.tobytes(), indices.tobytes())
    if key not in cache:
        model = trimesh.Trimesh(points * scale, indices.reshape(-1, 3))
        # Sub-millimetre sampling on hands and arms. Bound the grid for the
        # metre-long stand while retaining several samples through its plate.
        pitch = max(0.00035, np.max(model.extents) / 900)
        # A finer stencil creates slivers inside these joint housings; after
        # mesh repair the 0.5 mm grid fits their original CAD more closely.
        if mesh.GetPrim().GetParent().GetName().endswith(("_arm_link2", "_arm_link5")):
            pitch = 0.0005
        print(f"[SDF] Building {mesh.GetPath().name} at {pitch * 1000:.3f} mm", flush=True)
        cache[key] = outer_surface(model, pitch)
    shell = cache[key]
    if np.any(scale != 1.0):
        scale_ops[0].Set(type(scale_ops[0].Get())(1.0))
    vertices = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(shell.vertices, dtype=np.float32))
    mesh.GetPointsAttr().Set(vertices)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(shell.faces), 3, np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(shell.faces.ravel(), np.int32)))
    mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(vertices))
    for prop in ("primvars:normals", "primvars:normals:indices", "normals"):
        mesh.GetPrim().RemoveProperty(prop)


def configure_lemo_sdf(stage):
    """Author the 21 physical CAD shells and their SDF cooking settings in place."""
    paths = []
    cache = {}
    for prim in stage.Traverse():
        if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        mesh = UsdGeom.Mesh(prim)
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr()
        # The SDF token can also be set on unrepaired CAD meshes. Reuse only
        # geometry authored by this reconstruction, including on consecutive runs.
        if prim.GetCustomDataByKey("lemo:sdfShellVersion") != 1:
            _write_shell(mesh, cache)
            prim.SetCustomDataByKey("lemo:sdfShellVersion", 1)
        approximation.Set("sdf")
        prim.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
        prim.RemoveAppliedSchema("NewtonMeshCollisionAPI")
        prim.AddAppliedSchema("NewtonSDFCollisionAPI")
        for name, value in (
            ("physxSDFMeshCollision:sdfResolution", 256),
            ("physxSDFMeshCollision:sdfSubgridResolution", 6),
            ("newton:sdfMaxResolution", 256),
        ):
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Int, custom=False,
                                 variability=Sdf.VariabilityUniform).Set(value)
        paths.append(prim.GetPath())
    if len(paths) != 21:
        raise ValueError(f"Expected 21 LEMO collision meshes, found {len(paths)}")
    return paths


def build(source: Path, output: Path):
    original = Usd.Stage.Open(str(source.resolve()))
    if not original or not original.GetDefaultPrim():
        raise ValueError(f"Could not open a LEMO robot at {source}")
    out = Sdf.Layer.CreateNew(str(output.resolve()))
    out.TransferContent(original.GetRootLayer())
    stage = Usd.Stage.Open(out)
    configure_lemo_sdf(stage)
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
