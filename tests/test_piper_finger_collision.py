"""Only the two substantive CAD parts contribute to the right finger's convex hull."""

import collada
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.paths import piper_asset_dir
from simulation_rl_infra.robots import get_robot_asset


def test_single_piper_finger_collision_matches_cad_finger_and_pad():
    dae = collada.Collada(str(piper_asset_dir() / 'meshes/dae/J8.dae'))
    parts = [part for geometry in dae.scene.objects('geometry') for part in geometry.primitives()]
    # The source also contains two isolated, single-triangle metal decoration meshes.
    solids = [part.vertex[part.vertex_index] for part in parts if len(part.vertex_index) > 1]
    assert sorted(len(part) for part in solids) == [400, 1436]
    expected = np.concatenate(solids)
    root = Usd.Stage.Open(get_robot_asset('piper_uni').urdf_or_usd_path)
    finger = root.GetPrimAtPath('/piper/link8')
    meshes = [UsdGeom.Mesh(p) for p in Usd.PrimRange(finger, Usd.TraverseInstanceProxies())
              if p.IsA(UsdGeom.Mesh)]
    visual, = [m for m in meshes if '/visuals/' in str(m.GetPath())]
    assert len(visual.GetFaceVertexCountsAttr().Get()) == sum(len(p.vertex_index) for p in parts)
    collision, = [m for m in meshes if m.GetPrim().HasAPI(UsdPhysics.CollisionAPI)]
    assert UsdPhysics.MeshCollisionAPI(collision).GetApproximationAttr().Get() == 'convexHull'
    points = np.asarray(collision.GetPointsAttr().Get())
    triangles = points[np.asarray(collision.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    np.testing.assert_allclose(triangles, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose([points.min(0), points.max(0)], [expected.min((0, 1)), expected.max((0, 1))])
