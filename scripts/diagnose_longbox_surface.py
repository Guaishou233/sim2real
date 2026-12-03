#!/usr/bin/env python3
"""Press and release one free carton on a fixed table in a standalone PhysX GPU stage."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ROOT / "assets" / "Sences" / "ConveyorBeltSurface.usda"
DEFAULT_ASSET = ROOT / "assets" / "objects" / "longbox" / "longbox_a10_surface.usd"


def relative_deflection(reference, current):
    """Nodal displacement in the least-squares material frame; remove translation and rotation."""
    a, b = reference.mean(0), current.mean(0)
    u, _, vt = np.linalg.svd((reference - a).T @ (current - b))
    sign = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    return (current - b) @ (u @ sign @ vt).T + a - reference


def lid_height_at(roof, point_xy):
    """Intersect a vertical line with all roof triangles and select the highest hit."""
    xy = roof[:, :, :2]
    mat = np.stack((xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]), axis=-1)
    valid = np.abs(np.linalg.det(mat)) > 1e-14
    uv = np.linalg.solve(mat[valid], (point_xy - xy[valid, 0])[:, :, None])[:, :, 0]
    weights = np.column_stack((1 - uv.sum(1), uv))
    inside = weights.min(1) >= -1e-8
    heights = (weights[inside] * roof[valid][inside, :, 2]).sum(1)
    return float(heights.max()) if heights.size else None


def lid_clearance(roof, center, radius):
    """Signed tool-to-mid-surface distance for a sphere or axis-aligned guided pad."""
    height = lid_height_at(roof, center[:2])
    if radius is None:
        low, high = center[:2] - 0.016, center[:2] + 0.016
        # A clipped triangle is linear. Its extreme Z is at a triangle corner,
        # pad corner, or edge crossing inside the projected rectangular footprint.
        xy = roof[:, :, :2]
        inside = ((xy >= low) & (xy <= high)).all(2)
        heights = list(roof[:, :, 2][inside])
        for x in (low[0], high[0]):
            for y in (low[1], high[1]):
                hit = lid_height_at(roof, np.array([x, y]))
                if hit is not None:
                    heights.append(hit)
        vectors = np.roll(roof, -1, axis=1) - roof
        for axis in (0, 1):
            for boundary in (low[axis], high[axis]):
                crosses = np.abs(vectors[:, :, axis]) > 1e-12
                fraction = np.divide(boundary - roof[:, :, axis], vectors[:, :, axis],
                                     out=np.zeros_like(roof[:, :, axis]), where=crosses)
                other = 1 - axis
                lateral = roof[:, :, other] + fraction * vectors[:, :, other]
                valid = crosses & (fraction >= 0) & (fraction <= 1) & (lateral >= low[other]) & (lateral <= high[other])
                heights.extend((roof[:, :, 2] + fraction * vectors[:, :, 2])[valid])
        return height, (float(center[2] - 0.0375 - max(heights)) if heights else None)
    # Closest point is either an orthogonal projection inside a triangle or on an edge.
    edge = np.roll(roof, -1, axis=1) - roof
    along = np.einsum("ijk,ijk->ij", center - roof, edge) / np.maximum((edge**2).sum(2), 1e-20)
    closest = roof + edge * np.clip(along, 0, 1)[:, :, None]
    distance = np.linalg.norm(closest - center, axis=2).min()
    normal = np.cross(edge[:, 0], edge[:, 1])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    plane_distance = np.einsum("ij,ij->i", center - roof[:, 0], normal)
    projected = center - plane_distance[:, None] * normal
    half_spaces = np.einsum("ijk,ik->ij", np.cross(edge, projected[:, None] - roof), normal)
    on_face = half_spaces.min(1) >= -1e-12
    if on_face.any():
        distance = min(distance, np.abs(plane_distance[on_face]).min())
    if height is not None and center[2] < height:
        distance = -distance
    return height, float(distance - radius)


def experiment(asset, force_n, tool_shape, physics_hz=None, radius_m=0.015, scene_path=None):
    import carb
    import omni.physics.tensors as tensors
    import torch
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

    carb.settings.get_settings().set_bool("/physics/suppressReadback", True)
    # A completely fresh stage per force level also recreates the dynamic backing
    # and its edge attachments; no shell velocities or backing pose carry over.
    source_path = (scene_path or asset).resolve()
    if scene_path:
        # The conveyor task places the parcel and the physics scene at these USD paths.
        # Load only their dependency graphs, including the physical backing and attachments.
        mask = Usd.StagePopulationMask([Sdf.Path("/World/Object_point/longbox_a10"), Sdf.Path("/PhysicsScene")])
        source = Usd.Stage.OpenMasked(str(source_path), mask)
    else:
        source = Usd.Stage.Open(str(source_path))
    source_prim = source.GetDefaultPrim()
    scene_prim = None
    if scene_path:
        boxes = [p for p in source_prim.GetChildren() if p.GetName().startswith("longbox")]
        scenes = [p for p in source.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(boxes) != 1 or len(scenes) != 1:
            raise ValueError("Expected one parcel and one PhysicsScene in the selected task USD")
        source_prim, scene_prim = boxes[0], scenes[0]
    scene_hz = scene_prim.GetAttribute("physxScene:timeStepsPerSecond").Get() if scene_prim else None
    physics_hz = (scene_hz or 60) if physics_hz is None else physics_hz
    if physics_hz <= 0:
        raise ValueError("Physics frequency must be positive")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    if scene_prim:
        scene.GetPrim().GetReferences().AddReference(str(source_path), scene_prim.GetPath())
    else:
        scene.CreateGravityMagnitudeAttr(9.81)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    settings = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    settings.CreateEnableGPUDynamicsAttr(True)
    settings.CreateBroadphaseTypeAttr("GPU")
    settings.CreateTimeStepsPerSecondAttr(physics_hz)

    table = UsdGeom.Cube.Define(stage, "/World/Table")
    table.CreateSizeAttr(1)
    table.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.025))
    table.AddScaleOp().Set(Gf.Vec3f(1, 1, 0.05))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(table.GetPrim()).CreateContactOffsetAttr(0.002)

    parcel = UsdGeom.Xform.Define(stage, "/World/Box")
    parcel.GetPrim().GetReferences().AddReference(str(source_path), source_prim.GetPath())
    translation = parcel.AddTranslateOp(opSuffix="fixture")
    translation.Set(Gf.Vec3d(0, 0, 0.003))
    parcel.SetXformOpOrder([translation])
    parts = list(Usd.PrimRange(parcel.GetPrim()))
    shells = [p for p in parts if p.HasAPI("OmniPhysicsDeformableBodyAPI")]
    meshes = [p for p in parts if p.HasAPI("OmniPhysicsSurfaceDeformableSimAPI")]
    supports = [p for p in parts if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(shells) != 1 or len(meshes) != 1:
        raise ValueError("Expected one deformable parcel with one native surface mesh")

    rest_mesh = UsdGeom.Mesh(meshes[0])
    mesh_to_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(meshes[0]))
    local = np.asarray(rest_mesh.GetPointsAttr().Get()).astype(np.float64)
    rest = local @ mesh_to_world[:3, :3] + mesh_to_world[3, :3]
    low, high = rest.min(0), rest.max(0)
    # Place the head one quarter of each side in from the positive corner.
    # The same material patch is then exercised when the carton size changes.
    tool_xy = high[:2] - 0.25 * (high - low)[:2]
    tool_half_height = radius_m if tool_shape == "sphere" else 0.0375
    start_height = high[2] + tool_half_height + 0.004

    # The guide takes lateral reactions only. The pressure load is an external
    # vertical force on a freely moving tool, with gravity disabled for that tool.
    if tool_shape == "sphere":
        tool = UsdGeom.Sphere.Define(stage, "/World/Probe")
        tool.CreateRadiusAttr(radius_m)
    else:
        tool = UsdGeom.Cube.Define(stage, "/World/Probe")
        tool.CreateSizeAttr(1)
    position = (*tool_xy, start_height)
    tool.AddTranslateOp().Set(Gf.Vec3d(*position))
    if tool_shape == "pad":
        tool.AddScaleOp().Set(Gf.Vec3f(0.032, 0.032, 0.075))
    UsdPhysics.CollisionAPI.Apply(tool.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(tool.GetPrim())
    UsdPhysics.MassAPI.Apply(tool.GetPrim()).CreateMassAttr(0.2)
    PhysxSchema.PhysxRigidBodyAPI.Apply(tool.GetPrim()).CreateDisableGravityAttr(True)
    PhysxSchema.PhysxCollisionAPI.Apply(tool.GetPrim()).CreateContactOffsetAttr(0.002)
    guide = UsdPhysics.PrismaticJoint.Define(stage, "/World/Guide")
    guide.CreateAxisAttr("Z")
    guide.CreateBody1Rel().SetTargets([tool.GetPath()])
    guide.CreateLocalPos0Attr(Gf.Vec3f(*position))
    iface = get_physx_simulation_interface()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage).ToLongInt()
    iface.attach_stage(stage_id)
    try:
        sim = tensors.create_simulation_view("torch", stage_id=stage_id)
        sim.set_subspace_roots("/")
        surface = sim.create_surface_deformable_body_view(str(shells[0].GetPath()))
        support_views = [(str(p.GetPath()), sim.create_rigid_body_view(str(p.GetPath()))) for p in supports]
        presser = sim.create_rigid_body_view(str(tool.GetPath()))
        if surface.count != 1 or presser.count != 1:
            raise RuntimeError("PhysX did not register the surface parcel and its pressure tool")
        if surface.max_simulation_nodes_per_body != len(rest):
            raise RuntimeError("PhysX surface node count differs from authored mesh")
        top = np.isclose(rest[:, 2], high[2], atol=1e-6, rtol=0)
        # Select an equally sized group of roof vertices nearest each probe axis.
        top_ids = np.flatnonzero(top)
        count = min(9, len(top_ids))

        def patch(xy):
            distances = np.linalg.norm(rest[top_ids, :2] - xy, axis=1)
            return top_ids[np.argsort(distances)[:count]]

        near = patch(tool_xy)
        far = patch(low[:2] + high[:2] - tool_xy)
        triangles = np.asarray(rest_mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        roof_triangles = triangles[top[triangles].all(1)]
        dt = 1 / physics_hz
        duration_steps = round(4.5 * physics_hz)
        min_gap = float("inf")
        worst_dent = 0.0
        breached = False
        iface.simulate(dt, 0)
        iface.fetch_results()
        device = presser.get_transforms().device
        actor = torch.tensor([0], dtype=torch.int32, device=device)
        load = torch.zeros((1, 3), dtype=torch.float32, device=device)
        initial_support_state = {
            name: {"pose_m_xyzw": view.get_transforms()[0].tolist(), "velocity_m_s_rad_s": view.get_velocities()[0].tolist()}
            for name, view in support_views
        }
        floor_reference = None
        support_reference = None
        settled_shape = None
        readings = []
        for step in range(1, duration_steps + 1):
            elapsed = step / physics_hz
            if elapsed <= 1.0:
                force_z = 0
            elif elapsed <= 2.5:
                force_z = -force_n * min(1.0, elapsed - 1.0)
            elif elapsed <= 3.0 and presser.get_transforms()[0, 2].item() < start_height + 0.04:
                force_z = 2.0
            else:
                force_z = 0
            load[0, 2] = force_z
            presser.apply_forces_and_torques_at_position(load, None, None, actor, is_global=True)
            iface.simulate(dt, step * dt)
            iface.fetch_results()
            checkpoint = (12 * step // physics_hz) != (12 * (step - 1) // physics_hz)
            loading = 1.0 < elapsed <= 2.5
            if not checkpoint and not loading:
                continue
            nodes = surface.get_simulation_nodal_positions()[0].cpu().numpy().astype(np.float64)
            if not np.isfinite(nodes).all():
                raise RuntimeError(f"Nonfinite PhysX node at step {step}")
            support_poses = {name: view.get_transforms()[0].tolist() for name, view in support_views}
            internal_nodes = None
            if len(support_poses) == 1:
                pose = next(iter(support_poses.values()))
                # USD matrices transform row vectors; invert the live backing rotation.
                matrix = np.asarray(Gf.Matrix3d(Gf.Quatd(pose[6], Gf.Vec3d(*pose[3:6]))))
                internal_nodes = (nodes - pose[:3]) @ matrix.T
            if step == physics_hz:
                floor_reference = nodes.copy()
                support_reference = internal_nodes
                free_delta = relative_deflection(rest, nodes) * 1000
                free_lengths = np.linalg.norm(free_delta, axis=1)
                settled_shape = dict(
                    authored_height_mm=float(np.ptp(rest[:, 2]) * 1000),
                    measured_height_mm=float(np.ptp(nodes[:, 2]) * 1000),
                    max_nodal_rest_shape_difference_mm=float(free_lengths.max()),
                    rms_nodal_rest_shape_difference_mm=float(np.sqrt(np.mean(free_lengths**2))),
                )
            delta = relative_deflection(rest if floor_reference is None else floor_reference, nodes) * 1000
            tool_xyz = presser.get_transforms()[0, :3].cpu().numpy().astype(np.float64)
            height, gap = lid_clearance(nodes[roof_triangles], tool_xyz, radius_m if tool_shape == "sphere" else None)
            if loading:
                breached |= height is not None and tool_xyz[2] < height
                worst_dent = max(worst_dent, float(-delta[near, 2].min()))
                if gap is not None:
                    min_gap = min(min_gap, gap)
            if not checkpoint:
                continue
            support_down = None if support_reference is None else float(-1000 * (internal_nodes - support_reference)[near, 2].min())
            readings.append(dict(
                tick=round(60 * elapsed), physics_step=step, time_s=elapsed, applied_vertical_force_n=force_z,
                tool_center_z_m=float(tool_xyz[2]), top_below_tool_xy_m=height,
                tool_to_lid_midsurface_gap_mm=None if gap is None else 1000 * gap,
                near_max_down_in_support_frame_mm=support_down,
                height_mm=float(np.ptp(nodes[:, 2]) * 1000),
                near_max_down_mm=float(-delta[near, 2].min()), near_mean_down_mm=float(-delta[near, 2].mean()),
                far_mean_down_mm=float(-delta[far, 2].mean()),
                all_nodes_max_residual_mm=float(np.linalg.norm(delta, axis=1).max()),
                support_poses_m_xyzw=support_poses,
            ))
        return dict(
            tool_center_crossed_lid_during_load=bool(breached), peak_near_dent_during_load_mm=worst_dent,
            min_tool_to_lid_midsurface_gap_during_load_mm=(min_gap * 1000 if np.isfinite(min_gap) else None),
            source=str(source_path), source_prim=str(source_prim.GetPath()), physics_hz=physics_hz,
            source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
            source_layers_sha256={str(layer.realPath): hashlib.sha256(Path(layer.realPath).read_bytes()).hexdigest()
                                  for layer in source.GetUsedLayers() if layer.realPath
                                  and "longbox" in str(layer.realPath)},
            initial_dynamic_supports=initial_support_state, unloaded_settled_shape=settled_shape,
            gpu_backend="PhysX", dt_s=dt, node_count=len(rest), elapsed_steps=duration_steps, warmup_steps=1,
            sphere_radius_m=radius_m if tool_shape == "sphere" else None,
            pad_dimensions_m=[0.032, 0.032, 0.075] if tool_shape == "pad" else None,
            tool_xy_m=tool_xy.tolist(), tool_mass_kg=0.2, prescribed_downward_load_n=force_n,
            near_node_count=len(near), far_node_count=len(far),
            note="Ticks after 60 use the settled nodal shape as their reference. "
                 "A tool center below the roof indicates breakthrough and invalidates a supported-load measurement.",
            readings=readings)
    finally:
        iface.detach_stage()
        cache.Erase(stage)


def physics_app():
    """Start the Kit PhysX tensor extensions without loading the viewport or camera renderer."""
    from isaacsim import AppFramework

    kit = Path(os.environ["CARB_APP_PATH"])
    return AppFramework("carton-pressure", [
        str(kit / "apps" / "omni.app.empty.kit"), "--no-window",
        "--ext-folder", str(kit.parent / "extscache"), "--ext-folder", str(kit.parent / "exts"),
        "--enable", "omni.physx", "--enable", "omni.physx.tensors", "--enable", "omni.physics.tensors",
        "--/physics/cudaDevice=0", "--/omni/kit/plugin/syncUsdLoads=true",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--asset", type=Path, help="Standalone native or backed carton")
    inputs.add_argument("--scene", type=Path, help="Use the task parcel and PhysicsScene from this USD")
    parser.add_argument("--force-n", type=float, default=2.0)
    parser.add_argument("--tool", choices=("sphere", "pad"), default="sphere")
    parser.add_argument("--physics-hz", type=int, help="Override the authored or default PhysX frequency in Hz")
    parser.add_argument("--sphere-radius-mm", type=float, default=15.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.force_n) or args.force_n <= 0:
        parser.error("--force-n must be finite and positive")
    if args.physics_hz is not None and args.physics_hz <= 0:
        parser.error("--physics-hz must be positive")
    if not np.isfinite(args.sphere_radius_mm) or args.sphere_radius_mm <= 0:
        parser.error("--sphere-radius-mm must be finite and positive")
    app = physics_app()
    scene_path = args.scene or (None if args.asset else DEFAULT_SCENE)
    try:
        report = experiment(args.asset, args.force_n, args.tool, args.physics_hz, args.sphere_radius_mm / 1000, scene_path)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for reading in report["readings"]:
            if reading["tick"] in (60, 150, 270):
                print(json.dumps(reading), flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
