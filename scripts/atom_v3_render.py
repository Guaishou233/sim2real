"""Render three native ATOM cameras and frame_masks_v1 from measured USD timelines."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def render(app, episode, preview):
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from med_box_sdg.dataset.mask_archive import Writer
    from med_box_sdg.dataset.segmentation import target_ids
    from PIL import Image
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    from simulation_rl_infra.data.atom_cameras import complete_mask
    from simulation_rl_infra.data.atom_masks import CartonSilhouettes
    from simulation_rl_infra.data.atom_v3.replay import CAMERAS, TARGET

    start = time.monotonic()
    context = omni.usd.get_context()
    context.open_stage(str(episode / "recovery/replay_with_cameras.usda"))
    for _ in range(5):
        app.update()
    stage = context.get_stage()
    if stage.GetCompositionErrors():
        raise ValueError(stage.GetCompositionErrors())
    stage.SetEditTarget(stage.GetSessionLayer())
    cameras = {
        p.GetName().removesuffix("_camera"): p
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Camera) and p.GetName().removesuffix("_camera") in CAMERAS
    }
    target = stage.GetPrimAtPath(TARGET)
    renderer = CartonSilhouettes(target, cameras, 640, 480, "cuda:0")
    products, rgb, seg, encoders = {}, {}, {}, {}
    size = (640, 480)
    frames = int(stage.GetEndTimeCode())
    data = episode / "dataset"
    video = data / "videos"
    video.mkdir(exist_ok=True, parents=True)
    timeline = omni.timeline.get_timeline_interface()
    rep.orchestrator.set_capture_on_play(False)
    frame_ids = (
        range(frames)
        if not preview
        else sorted({0, 100, 145, 175, 202, frames // 2, frames - 65, frames - 1})
    )
    writer = None if preview else Writer(data / "frame_masks", frames)

    def step(n):
        rep.orchestrator.step(delta_time=0.0, rt_subframes=n, pause_timeline=True)

    try:
        for key in CAMERAS:
            product = rep.create.render_product(str(cameras[key].GetPath()), size, name="V3_" + key)
            products[key] = product
            rgb[key] = rep.annotators.get("rgb")
            seg[key] = rep.annotators.get("instance_id_segmentation_fast", init_params={"colorize": False})
            rgb[key].attach(product)
            seg[key].attach(product)
            if not preview:
                encoders[key] = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "640x480",
                        "-r",
                        "30",
                        "-i",
                        "-",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-crf",
                        "16",
                        "-threads",
                        "2",
                        "-preset",
                        "veryfast",
                        "-g",
                        "30",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(video / (key + ".mp4")),
                    ],
                    stdin=subprocess.PIPE,
                )
        timeline.pause()
        timeline.set_current_time(1 / 30)
        for _ in range(6):
            app.update()
        step(10)
        print("READY", episode, frames, round(time.monotonic() - start, 2), flush=True)
        recaptures = []
        for i in frame_ids:
            timeline.set_current_time((i + 1) / 30)
            cache = UsdGeom.XformCache(Usd.TimeCode(i + 1))

            def pose(prim, camera=False, cache=cache):
                t = np.asarray(cache.GetLocalToWorldTransform(prim)).T
                r = t[:3, :3] @ np.diag([1.0, -1.0, -1.0]) if camera else t[:3, :3]
                return np.r_[t[:3, 3], Rotation.from_matrix(r).as_quat()]

            box = pose(target)
            projected = {}
            for key in CAMERAS:
                cam = pose(cameras[key], True)
                projected[key] = renderer.mask(key, box, cam[:3], cam[3:])
            for attempt in range(3):
                step(3 if preview or attempt else 1)
                images, masks = {}, {}
                try:
                    for key in CAMERAS:
                        label = seg[key].get_data()
                        choices = target_ids(label["info"]["idToLabels"], TARGET)
                        ids = np.asarray(label["data"]).reshape(480, 640)
                        visible = np.zeros_like(ids, dtype=bool)
                        for code in choices:
                            visible |= ids == code
                        masks[key] = (visible, complete_mask(visible, projected[key]))
                        pixels = np.asarray(rgb[key].get_data())
                        if pixels.shape[:2] != (480, 640) or pixels.dtype != np.uint8:
                            raise ValueError(f"Invalid {key} RGB pixels {pixels.shape}")
                        images[key] = np.ascontiguousarray(pixels[:, :, :3])
                    break
                except (ValueError, KeyError) as e:
                    print("RECAPTURE", i, key, e, flush=True)
                    if attempt == 2:
                        raise
                    recaptures.append({"frame": i, "camera": key, "reason": str(e)})
            if (preview or i in (0, frames - 1)) and masks["head"][0].sum() == 0:
                print("Head occluded", i)
            if preview:
                print(i, [(k, int(m[0].sum()), int(m[1].sum())) for k, m in masks.items()], flush=True)
                Image.fromarray(np.concatenate(list(images.values()), axis=1)).save(
                    data / f"frame{i:04}.jpg", quality=95
                )
            else:
                for c, key in enumerate(CAMERAS):
                    encoders[key].stdin.write(images[key])
                    for j, m in enumerate(masks[key]):
                        writer.add(i, c, j, np.packbits(m).tobytes())
            if i % 100 == 0:
                print("FRAME", i, round(time.monotonic() - start, 2), flush=True)
        if not preview:
            for p in encoders.values():
                p.stdin.close()
                if p.wait() != 0:
                    raise RuntimeError("ffmpeg encoding failure")
            steps = np.arange(1, frames + 1) * 4
            writer.finish(
                steps / 120,
                steps,
                {
                    "target_prim": TARGET,
                    "fps": 30,
                    "physics_rerun": False,
                    # Amodal silhouettes use a direct geometric query. Only
                    # RTX colour and instance IDs ever need a render retry.
                    "amodal_rt_subframes": 0,
                    "amodal_fixed_time_recapture_count": 0,
                    "amodal_recapture_rt_subframes": 0,
                    "amodal_max_recaptures_per_camera_frame": 0,
                    "amodal_recapture_events": [],
                    "complete_mask_definition": "Calibrated ray intersections with the isolated target mesh, including adjacent RTX edge samples.",
                    "gpu_operations": ["Isaac Sim RTX RGB + instance IDs", "Warp camera-ray intersections"],
                },
            )
            (data / "render.json").write_text(
                json.dumps(
                    {
                        "seconds": time.monotonic() - start,
                        "frames": frames,
                        "rgb_instance_recapture_events": recaptures,
                    }
                )
            )
        print("RENDERED", episode, round(time.monotonic() - start, 2), flush=True)
    finally:
        for p in encoders.values():
            if p.poll() is None:
                p.stdin.close()
                p.wait()
        for key, product in products.items():
            rgb[key].detach(product)
            seg[key].detach(product)
            product.destroy()
        for _ in range(2):
            app.update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    from med_box_sdg.simulation.app import render_config

    app = SimulationApp(
        render_config(
            width=640,
            height=480,
            renderer="RaytracedLighting",
            anti_aliasing=1,
            hide_ui=True,
            disable_viewport_updates=True,
            extra_args=[
                "--/app/hydraEngine/waitIdle=true",
                "--/app/updateOrder/checkForHydraRenderComplete=1000",
            ],
        )
    )
    try:
        for e in args.episodes:
            if not (e / "dataset/render.json").exists():
                render(app, e.resolve(), args.preview)
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    finally:
        app.close()
