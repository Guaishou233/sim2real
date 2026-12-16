"""Synchronized ATOM table and calibrated head and wrist cameras for medicine demonstrations."""

import json

import numpy as np

from simulation_rl_infra.paths import assets_dir

from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.sim_tensors import as_torch

VIEWS = ("top", "head", "left_wrist", "right_wrist")
INSTANCE_IDS = "instance_id_segmentation_fast"


def install_atom_cameras(runtime):
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from pxr import Usd, UsdGeom

    asset = get_robot_asset(runtime.robot_spawn.asset_id)
    stage = Usd.Stage.Open(asset.urdf_or_usd_path)
    root = stage.GetDefaultPrim().GetPath()
    cameras = {p.GetName(): p.GetPath().MakeRelativePath(root)
               for p in stage.Traverse() if p.IsA(UsdGeom.Camera)}
    renderer = IsaacRtxRendererCfg(colorize_instance_id_segmentation=False)
    options = dict(width=640, height=480, update_latest_camera_pose=True, renderer_cfg=renderer)
    runtime.scene_cfg.top = CameraCfg(
        prim_path="{ENV_REGEX_NS}/MedicineTop", data_types=["rgb", INSTANCE_IDS],
        spawn=PinholeCameraCfg(focal_length=16., horizontal_aperture=24., vertical_aperture=18.,
                               clipping_range=(.02, 20.)),
        offset=CameraCfg.OffsetCfg(pos=(0., .55, 1.4), rot=(0., 0., 1., 0.), convention="opengl"),
        **options,
    )
    for view in VIEWS[1:]:
        path = cameras[view + "_camera"]
        setattr(runtime.scene_cfg, view, CameraCfg(
            prim_path=f"{runtime.robot_spawn.prim_path}/{path}",
            spawn=None, data_types=["rgb", INSTANCE_IDS], **options,
        ))


def apply_reference_optics(prim, params):
    """Keep the calibrated optical frame on its moving link. Match SDG ReviewCamera."""
    from pxr import Gf, UsdGeom

    extrinsic = params["optical_extrinsic"]
    expected = np.asarray(extrinsic["T_parent_cv"]) @ np.diag([1., -1., -1., 1.])
    actual = np.array(UsdGeom.Xformable(prim).GetLocalTransformation()).T
    if (prim.GetParent().GetName() != extrinsic["parent_link"]
            or not np.allclose(actual, expected, atol=1.e-7, rtol=0.)):
        raise ValueError(f"Camera mount disagrees with ATOM calibration at {prim.GetPath()}")
    width, height = params["intrinsics_resolution"]
    lens = params["lens_distortion"]
    if (width, height) != (640, 480) or lens["model"] != "plumb_bob":
        raise ValueError(f"Unsupported ATOM optics at {prim.GetPath()}")
    camera = UsdGeom.Camera(prim)
    k = params["intrinsics"]
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.05, 100.))
    camera.CreateFocalLengthAttr().Set(20.)
    camera.CreateHorizontalApertureAttr().Set(width * 20. / k["fx"])
    camera.CreateVerticalApertureAttr().Set(height * 20. / k["fy"])
    # The OpenCV model already accounts for the principal point.
    camera.CreateHorizontalApertureOffsetAttr().Set(0.)
    camera.CreateVerticalApertureOffsetAttr().Set(0.)
    prim.GetAttribute("omni:lensdistortion:model").Set("opencvPinhole")
    prefix = "omni:lensdistortion:opencvPinhole:"
    prim.GetAttribute(prefix + "imageSize").Set(Gf.Vec2i(width, height))
    for name in ("fx", "fy", "cx", "cy"):
        prim.GetAttribute(prefix + name).Set(k[name])
    for key, value in zip(("k1", "k2", "p1", "p2", "k3"), lens["coefficients"], strict=True):
        prim.GetAttribute(prefix + key).Set(value)


def frame_workspace(env):
    """Fit the fixed overhead view to the union of both arm workspaces."""
    from isaaclab.sim import find_matching_prims
    from pxr import UsdGeom

    rt = env.runtime
    source = assets_dir() / "robots/atom/effective_cameras.json"
    calibration = json.loads(source.read_text(encoding="utf-8"))["cameras"]
    for view in VIEWS[1:]:
        prim, = find_matching_prims(rt.scene[view].cfg.prim_path, rt.sim.stage)
        apply_reference_optics(prim, calibration[view])
    rt.atom_calibration = calibration
    xy = env.projection[0][..., :2].reshape(-1, 2)
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    span = np.ptp(xy, axis=0) + .22  # include carton edges beyond the extreme sampled centers
    height = max(span[0] * 16 / 24, span[1] * 16 / 18) + .16
    rt.scene["top"].set_world_poses(positions=[[*center, env.tabletop.height + height]])
    if env.view is not None:
        # These GUI-only workspace markers are geometry and would otherwise appear in the dataset.
        UsdGeom.Imageable(rt.sim.stage.GetPrimAtPath(env.overlay_root)).MakeInvisible()


def visible_mask(instance_ids, labels, target):
    """Match the target prim and its printable surfaces in the current render product."""
    ids = [int(key) for key, path in labels.items() if path == target or str(path).startswith(target + "/")]
    return np.isin(instance_ids, ids) if ids else np.zeros(instance_ids.shape, dtype=bool)


def complete_mask(visible, projected):
    """Retain RTX's verified edge samples only adjacent to the isolated mesh silhouette."""
    from scipy.ndimage import binary_dilation

    edge_samples = visible & ~projected
    if not edge_samples.any():
        return projected
    border = binary_dilation(projected, structure=np.ones((3, 3), dtype=bool))
    unexplained = np.count_nonzero(edge_samples & ~border)
    if unexplained:
        raise ValueError(f"{unexplained} visible target pixels outside the projected one-pixel boundary")
    return projected | edge_samples


def _target_renderer(env, target, width, height):
    from isaaclab.sim import find_matching_prims

    from .atom_masks import CartonSilhouettes

    renderer = getattr(env, "_carton_silhouettes", None)
    if renderer is None or renderer.target_path != target:
        rt = env.runtime
        cameras = {view: find_matching_prims(rt.scene[view].cfg.prim_path, rt.sim.stage)[0] for view in VIEWS}
        renderer = CartonSilhouettes(rt.sim.stage.GetPrimAtPath(target), cameras, width, height, rt.device)
        env._carton_silhouettes = renderer
    return renderer


def capture_views(env, *, first_frame=False):
    """Return synchronized RGB and per-camera visible/amodal boolean masks, including empty views."""
    rt = env.runtime
    suffix = env.object_paths[env.target]
    target = rt.scene_root + suffix
    with rt.camera_capture():
        # Only render here. Physics stays at the step whose target and optics poses are sampled.
        for _ in range(8 if first_frame else 1):
            rt.sim.render()
            images, masks = {}, {}
            for view in VIEWS:
                camera = rt.scene[view]
                camera.update(0., force_recompute=True)
                data = camera.data
                images[view] = as_torch(data.output["rgb"])[0, ..., :3].cpu().numpy().copy()
                labels = (data.info.get(INSTANCE_IDS) or {}).get("idToLabels")
                if labels is not None:
                    ids = as_torch(data.output[INSTANCE_IDS])[0].cpu().numpy().reshape(images[view].shape[:2])
                    masks[view] = {"visible": visible_mask(ids, labels, target)}
            if len(masks) == len(VIEWS) and (not first_frame or np.ptp(images["top"]) > 0):
                break
        else:
            raise RuntimeError(f"目标 {target} 的同步相机或实例标注未就绪")
        height, width = images["top"].shape[:2]
        renderer = _target_renderer(env, target, width, height)
        target_pose = rt.bodies.pose(suffix)[0].cpu().numpy()
        for view in VIEWS:
            data = rt.scene[view].data
            projected = renderer.mask(view, target_pose, as_torch(data.pos_w)[0].cpu().numpy(),
                                      as_torch(data.quat_w_ros)[0].cpu().numpy())
            masks[view]["amodal"] = complete_mask(masks[view]["visible"], projected)
    return images, masks
