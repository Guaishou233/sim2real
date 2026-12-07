"""Draw live PhysX deformable collision surfaces in the operator's Kit viewport."""
from __future__ import annotations

import numpy as np


class _CollisionSurfaces:
    """One PhysX view may contain several instances, each with its own world positions."""

    def __init__(self, asset, stage, polygon_mesh):
        from pxr import UsdGeom

        view = asset.root_view
        paths = view.collision_mesh_prim_paths
        volume = stage.GetPrimAtPath(paths[0]).IsA(UsdGeom.TetMesh)
        self.read_nodes = view.get_collision_nodal_positions if volume else view.get_simulation_nodal_positions
        surface_elements = None if volume else view.get_simulation_element_indices().numpy()
        nodes = self.read_nodes().numpy()
        self.meshes = []
        for index, path in enumerate(paths):
            if volume:
                mesh = UsdGeom.TetMesh.Get(stage, path)
                faces = np.asarray(mesh.GetSurfaceFaceVertexIndicesAttr().Get() or
                                   UsdGeom.TetMesh.ComputeSurfaceFaces(mesh, 0))
            else:
                faces = surface_elements[index]
            self.meshes.append(polygon_mesh(
                nodes[index].tolist(), [[0.05, 0.95, 1.0, 0.85]] * faces.size, [3] * len(faces),
                faces.reshape(-1).tolist(), wireframe=True, thicknesses=[1.0] * faces.size,
            ))

    def update(self):
        # The tensor API already returns world coordinates, including each clone's transform.
        for mesh, positions in zip(self.meshes, self.read_nodes().numpy(), strict=True):
            mesh.positions = positions.tolist()


class DeformableCollisionView:
    def __init__(self, runtime):
        from omni.kit.viewport.utility import get_active_viewport_window
        from omni.ui import scene as sc

        self.window = get_active_viewport_window()
        if self.window is None:
            raise RuntimeError("软体碰撞网格需要 Kit 主视口，请使用 --viz kit")
        assets = runtime.scene.deformable_objects
        if not assets:
            raise ValueError("当前 USD 场景没有软体，请用 --scene_usd 选择袋子场景")
        self.frame = self.window.get_frame("simrl.teleop.deformable_collision")
        with self.frame:
            self.scene_view = sc.SceneView()
        with self.scene_view.scene:
            self.surfaces = [_CollisionSurfaces(asset, runtime.sim.stage, sc.PolygonMesh)
                             for asset in assets.values()]
        self.window.viewport_api.add_scene_view(self.scene_view)

    def update(self):
        for surface in self.surfaces:
            surface.update()

    def close(self):
        self.window.viewport_api.remove_scene_view(self.scene_view)
        self.scene_view.scene.clear()
        self.frame.clear()
        self.surfaces.clear()
