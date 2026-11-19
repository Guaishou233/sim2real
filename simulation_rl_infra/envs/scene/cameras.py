"""Task-configured RGB sensors. Imported before Kit; sensor imports stay lazy."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from simulation_rl_infra.sim_tensors import as_torch
import yaml


def load_robot_camera_profile(robot_spawns) -> dict:
    """为交互线路选用视觉 RL 配置里有资产标定的相机。"""
    from simulation_rl_infra.robots import get_robot_asset

    path = Path(__file__).resolve().parents[2] / "rlinf" / "configs" / "cameras" / "speed_three_rgb.yaml"
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    calibrations = {spawn.name: get_robot_asset(spawn.asset_id).camera_calibrations for spawn in robot_spawns}
    return {
        name: camera for name, camera in profile.items()
        if camera["asset_camera"] in calibrations.get(camera["robot"], {})
    }


def resolve_camera_config(runtime, camera: dict) -> dict:
    """将任务的相机语义引用解析成所选机器人资产的标定参数。"""
    resolved = dict(camera)
    calibration = resolved.pop("asset_camera", None)
    if calibration is None:
        return resolved
    if not resolved.get("robot"):
        raise ValueError(f"asset_camera={calibration} 必须指定 robot")
    from simulation_rl_infra.robots import get_robot_asset

    spawns = {s.name: s for s in runtime.robot_spawns}
    spawn = spawns[resolved["robot"]]
    asset = get_robot_asset(spawn.asset_id)
    try:
        preset = asset.camera_calibrations[str(calibration)]
    except KeyError as exc:
        raise ValueError(f"{spawn.asset_id} 没有相机标定 {calibration!r}") from exc
    return {**preset, **resolved}


def camera_parent_path(runtime, camera: dict) -> str:
    """按资产规格选择腕部连杆，避免任务配置绑定某个机型的连杆名。"""
    if not camera.get("robot"):
        return "{ENV_REGEX_NS}"
    from simulation_rl_infra.robots import get_robot_asset

    spawns = {s.name: s for s in runtime.robot_spawns}
    spawn = spawns[camera["robot"]]
    asset = get_robot_asset(spawn.asset_id)
    body = str(camera.get("body") or "ee")
    if body == "ee":
        side = str(camera.get("asset_side") or asset.active_side)
        body = asset.ee_prim_path(side)
        if not body:
            raise ValueError(f"{spawn.asset_id} 没有 {side} 末端，无法挂载腕相机")
    else:
        body = asset.body_prim_paths.get(body, body)
    return f"{spawn.prim_path}/{body}"


def install_cameras(runtime, config: dict) -> None:
    if not config:
        return
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    for name, camera in config.items():
        camera = resolve_camera_config(runtime, camera)
        parent = camera_parent_path(runtime, camera)
        projection = str(camera.get("projection", "pinhole"))
        render_height = int(camera.get("render_height", camera.get("height", 224)))
        render_width = int(camera.get("render_width", camera.get("width", 224)))
        if projection == "opencv_fisheye":
            native_width = float(camera.get("native_width", render_width))
            native_height = float(camera.get("native_height", render_height))
            sx, sy = render_width / native_width, render_height / native_height
            distortion = sim_utils.OpenCvFisheyeDistortionCfg(
                fx=float(camera["fx"]) * sx, fy=float(camera["fy"]) * sy,
                cx=float(camera["cx"]) * sx, cy=float(camera["cy"]) * sy,
                image_size=(render_width, render_height), apply_lens_distortion=True,
                k1=float(camera["distortion"][0]), k2=float(camera["distortion"][1]),
                k3=float(camera["distortion"][2]), k4=float(camera["distortion"][3]),
                max_fov=float(camera.get("max_fov_deg", 180.0)) * 3.141592653589793 / 180.0,
            )
            spawn = sim_utils.PinholeCameraCfg(
                distortion=distortion, clipping_range=tuple(camera.get("clipping_range", [0.01, 50.0])))
        elif projection == "fisheye_spherical":
            spawn = sim_utils.FisheyeCameraCfg(
                projection_type="fisheyeSpherical",
                fisheye_nominal_width=float(render_width), fisheye_nominal_height=float(render_height),
                fisheye_optical_centre_x=float(render_width) / 2.0,
                fisheye_optical_centre_y=float(render_height) / 2.0,
                fisheye_max_fov=float(camera.get("max_fov_deg", 180.0)),
                clipping_range=tuple(camera.get("clipping_range", [0.01, 50.0])))
        else:
            spawn = sim_utils.PinholeCameraCfg(
                focal_length=float(camera.get("focal_length", 18.0)),
                horizontal_aperture=float(camera.get("horizontal_aperture", 20.955)),
                clipping_range=tuple(camera.get("clipping_range", [0.01, 50.0])))
        cfg = CameraCfg(
            prim_path=parent + "/" + name,
            height=render_height, width=render_width,
            update_period=0.0, data_types=["rgb"],
            spawn=spawn,
            offset=CameraCfg.OffsetCfg(
                pos=tuple(camera.get("position", [0, 0, 0])),
                rot=tuple(camera.get("rotation_xyzw", [0, 0, 0, 1])),
                convention=camera.get("convention", "ros"),
            ),
        )
        setattr(runtime.scene_cfg, name, cfg)


def read_cameras(runtime, config: dict) -> dict[str, torch.Tensor]:
    if not config:
        return {}
    with runtime.camera_capture():
        return _capture_rgb(runtime, config)


def _capture_rgb(runtime, config) -> dict[str, torch.Tensor]:
    runtime.sim.render()
    result = {}
    for name in config:
        camera = runtime.scene[name]
        camera.update(0.0, force_recompute=True)
        rgb = as_torch(camera.data.output["rgb"])[..., :3]
        if rgb.ndim != 4 or rgb.shape[0] != runtime.num_envs:
            raise RuntimeError(f"camera {name} has invalid RGB batch {tuple(rgb.shape)}")
        output_height = int(config[name].get("height", rgb.shape[1]))
        output_width = int(config[name].get("width", rgb.shape[2]))
        if tuple(rgb.shape[1:3]) != (output_height, output_width):
            # 真机链路把 16:10 整图直接压到 224x224，不做裁剪。
            dtype = rgb.dtype
            rgb = F.interpolate(rgb.permute(0, 3, 1, 2).float(),
                                size=(output_height, output_width), mode="area")
            rgb = rgb.round().clamp_(0, 255).to(dtype).permute(0, 2, 3, 1)
        result[name] = rgb.clone()
    return result
