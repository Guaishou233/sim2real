"""Synchronized images and timestamped video from the two Piper optical prims."""
from __future__ import annotations

import json
from io import BytesIO
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np

CAMERAS = ("overview_rgb", "wrist_rgb")
INSTANCE = "instance_id_segmentation_fast"


def install_pick_place_camera(runtime):
    """Bind existing USD cameras before InteractiveScene opens the stage."""
    from isaaclab.sensors import CameraCfg
    from simulation_rl_infra.robots import get_robot_asset

    spawn = runtime.robot_spawn
    profiles = get_robot_asset(spawn.asset_id).camera_calibrations
    for name in CAMERAS:
        rel = profiles[name]["camera_prim_path"]
        cfg = CameraCfg(prim_path=f"{spawn.prim_path}/{rel}", spawn=None, width=480, height=360,
                        update_period=0., update_latest_camera_pose=True,
                        data_types=["rgb", "distance_to_image_plane", INSTANCE])
        cfg.renderer_cfg.colorize_instance_id_segmentation = False
        setattr(runtime.scene_cfg, name, cfg)


def _encode_image(image_format, pixels, **options):
    from PIL import Image

    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format=image_format, **options)
        return buffer.getvalue()


def _write_mp4(path, jpegs, ticks, dt, stride):
    import av
    from PIL import Image

    # The last partial sampling interval has its original duration, including for interrupted episodes.
    # Assign one physics tick of display time to the final measured frame.
    clock = Fraction(float(dt)).limit_denominator(1_000_000)
    durations = dict(zip(ticks, [b - a for a, b in zip(ticks, ticks[1:])] + [1]))
    with av.open(str(path), mode="w", format="mp4", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=1 / (clock * stride))
        stream.time_base = stream.codec_context.time_base = clock
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "18", "bf": "0", "tune": "zerolatency"}
        def mux(packets):
            for packet in packets:
                packet.duration = durations[packet.pts]
                out.mux(packet)
        for i, (jpeg, tick) in enumerate(zip(jpegs, ticks, strict=True)):
            with Image.open(BytesIO(jpeg)) as image:
                if i == 0:
                    stream.width, stream.height = image.size
                frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = tick, clock
            mux(stream.encode(frame))
        mux(stream.encode())


def _mount(stage, path):
    from pxr import UsdGeom, UsdPhysics

    prim = stage.GetPrimAtPath(path)
    body = prim.GetParent()
    while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
        body = body.GetParent()
    if not body:
        raise ValueError(f"Camera is not attached to a rigid robot link: {path}")
    # USD camera axes are +X right, +Y up, -Z forward. Convert to ROS optical axes.
    cache = UsdGeom.XformCache()
    transform, _ = cache.ComputeRelativeTransform(prim, body)
    matrix = np.asarray(transform).T @ np.diag([1., -1., -1., 1.])
    sensor = UsdGeom.Camera(prim)
    return {"camera_prim": path, "parent_body": str(body.GetPath()), "T_body_from_optical": matrix.tolist(),
            "clipping_range_m": list(sensor.GetClippingRangeAttr().Get())}


class PickPlaceVision:
    """One episode. Encoded frames stay bounded by the episode length and are published with its label."""

    def __init__(self, runtime, stride=3, object_path='/World/Object'):
        from simulation_rl_infra.robots import get_robot_asset

        if not isinstance(stride, int) or stride < 1:
            raise ValueError("Vision stride must be a positive number of physics ticks")
        self.runtime = runtime
        self.object_path = runtime.remap(object_path)
        self.stride = stride
        self.ticks = []
        self.frames = {name: [] for name in CAMERAS}
        self.calibration = {}
        asset = get_robot_asset(runtime.robot_spawn.asset_id)
        for name in CAMERAS:
            rel = asset.camera_calibrations[name]["camera_prim_path"]
            path = f"{runtime.robot_roots[0]}/{rel}"
            self.calibration[name] = _mount(runtime.sim.stage, path)
        # Refresh render products after reset without stepping the physics.
        for _ in range(3):
            runtime.sim.render()

    def capture(self, tick):
        from simulation_rl_infra.sim_tensors import as_torch

        if self.ticks and self.ticks[-1] == tick:
            return
        if self.ticks and tick < self.ticks[-1]:
            raise ValueError("Vision ticks must increase")
        samples = {}
        with self.runtime.camera_capture():
            self.runtime.sim.render()
            for name in CAMERAS:
                camera = self.runtime.scene[name]
                camera.update(0., force_recompute=True)
                data = camera.data
                output = data.output
                rgb = as_torch(output["rgb"])[0, ..., :3].cpu().numpy()
                depth = as_torch(output["distance_to_image_plane"])[0, ..., 0].cpu().numpy()
                raw_ids = as_torch(output[INSTANCE])[0, ..., 0].cpu().numpy()
                valid = np.isfinite(depth) & (depth > 0.) & (depth <= 65.535)
                mm = np.zeros(depth.shape, dtype=np.uint16)
                mm[valid] = np.maximum(1, np.rint(depth[valid] * 1000.)).astype(np.uint16)
                # Pack arbitrary renderer IDs into PNG indices; preserve their raw IDs and names.
                ids, inverse = np.unique(raw_ids, return_inverse=True)
                if len(ids) > 65536:
                    raise ValueError("Instance count exceeds uint16 image capacity")
                seg = inverse.reshape(raw_ids.shape).astype(np.uint16)
                labels = data.info[INSTANCE].get("idToLabels", {})
                paths = [labels.get(str(int(i)), labels.get(int(i))) for i in ids]
                belongs_to_object = np.asarray([isinstance(p, str) and
                    (p == self.object_path or p.startswith(self.object_path + "/")) for p in paths])
                object_mask = belongs_to_object[seg]
                ys, xs = np.nonzero(object_mask)
                bbox = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)] if xs.size else None
                rgb_jpg = _encode_image("JPEG", rgb, quality=92)
                frame = {
                    "rgb": rgb_jpg, "depth": _encode_image("PNG", mm, compress_level=3), "instances": _encode_image("PNG", seg, compress_level=3),
                    "camera_pose_xyzw": as_torch(data.pos_w)[0].tolist() + as_torch(data.quat_w_ros)[0].tolist(),
                    "instance_ids": [int(i) for i in ids],
                    "instance_paths": paths,
                    "object_mask": _encode_image("PNG", object_mask, compress_level=3),
                    "object_pixels": int(xs.size), "object_bbox_xyxy": bbox,
                }
                samples[name] = frame
                if not self.ticks:
                    self.calibration[name].update(K_px=as_torch(data.intrinsic_matrices)[0].tolist(),
                                                  width=rgb.shape[1], height=rgb.shape[0])
        for name, frame in samples.items():
            self.frames[name].append(frame)
        self.ticks.append(tick)

    @staticmethod
    def media_paths(archive):
        archive = Path(archive)
        stem = archive.name.removesuffix(".rgbd.zip")
        return {n: archive.parent / f"{stem}.{n}.mp4" for n in CAMERAS}

    def write(self, archive, dt):
        archive = Path(archive)
        videos = self.media_paths(archive)
        paths = [archive, *videos.values()]
        index = {
            "archive": archive.name, "videos": {k: p.name for k, p in videos.items()},
            "stride": self.stride, "ticks": self.ticks.copy(), "time_s": [tick * dt for tick in self.ticks],
            "calibration": self.calibration, "index": "index.json",
            "depth": "Optical-axis Z, uint16 PNG in mm; 0 = invalid",
            "instances": "PNG values index this frame's instance_ids and instance_paths arrays",
            "object_mask": "Binary PNG of visible target pixels; bbox XYXY uses exclusive right and bottom edges",
            "target_prim": self.object_path,
            "camera_frame": "ROS optical +X right, +Y down, +Z forward; world XYZ and XYZW quaternion",
            "final_video_frame_duration_s": dt,
        }
        try:
            with ZipFile(str(archive) + ".tmp", "w") as out:
                frames = {name: [] for name in CAMERAS}
                for name in CAMERAS:
                    for tick, frame in zip(self.ticks, self.frames[name], strict=True):
                        base = f"{name}/{tick:06d}"
                        for stream, ext in (("rgb", "jpg"), ("depth", "png"), ("instances", "png"), ("object_mask", "png")):
                            out.writestr(f"{base}.{stream}.{ext}", frame[stream])
                        frames[name].append({k: frame[k] for k in (
                            "camera_pose_xyzw", "instance_ids", "instance_paths", "object_pixels", "object_bbox_xyxy")})
                    _write_mp4(str(videos[name]) + ".tmp", [f["rgb"] for f in self.frames[name]], self.ticks, dt, self.stride)
                out.writestr("index.json", json.dumps({**index, "frames": frames}, ensure_ascii=False))
            for path in paths:
                Path(str(path) + ".tmp").replace(path)
        except BaseException:
            for path in paths:
                path.unlink(missing_ok=True)
            raise
        finally:
            for path in paths:
                Path(str(path) + ".tmp").unlink(missing_ok=True)
        return index

    def close(self):
        self.frames.clear()
        self.ticks.clear()
        self.runtime = None
