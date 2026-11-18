"""与脚本演示录制相同的前方相机。须在 Isaac 应用启动后导入。"""

from __future__ import annotations

import numpy as np
import torch

import isaaclab.sim as sim_utils
from simulation_rl_infra.sim_tensors import as_torch
from isaaclab.sensors import CameraCfg
from isaaclab.visualizers import VisualizerCfg

_CAMERA_VIEWS: dict[str, dict[str, tuple[float, float, float]]] = {
    "pick_place": {"eye": (0.95, -0.55, 1.25), "lookat": (0.28, 0.0, 0.22)},
    "bimanual_box": {"eye": (0.85, -0.75, 0.72), "lookat": (0.22, 0.0, 0.26)},
    "soft_lift": {"eye": (0.90, -0.65, 0.95), "lookat": (0.20, 0.0, 0.22)},
    "nut_thread": {"eye": (0.70, -0.48, 0.52), "lookat": (0.20, -0.04, 0.23)},
}

_CAMERA_VIEWS_PIPER: dict[str, dict[str, tuple[float, float, float]]] = {
    "pick_place": {"eye": (1.05, -0.55, 1.12), "lookat": (0.36, 0.06, 0.22)},
    "bimanual_box": {"eye": (1.25, -1.10, 1.00), "lookat": (0.58, 0.04, 0.38)},
    "soft_lift": {"eye": (1.00, -0.62, 0.95), "lookat": (0.34, 0.0, 0.22)},
    "nut_thread": {"eye": (0.78, -0.42, 0.62), "lookat": (0.28, 0.11, 0.30)},
}


def camera_view(task: str, robot: str) -> dict[str, tuple[float, float, float]]:
    if robot == "openarm" and task == "nut_thread":
        return {"eye": (0.92, -0.78, 0.72), "lookat": (0.32, -0.20, 0.27)}
    if robot == "openarm" and task == "bimanual_box":
        return {"eye": (1.15, -1.05, 1.05), "lookat": (0.42, 0.0, 0.45)}
    if robot == "piper" and task in _CAMERA_VIEWS_PIPER:
        return _CAMERA_VIEWS_PIPER[task]
    return _CAMERA_VIEWS.get(task, _CAMERA_VIEWS["pick_place"])


def attach_camera(
    cfg,
    task: str,
    enabled: bool,
    robot: str = "openarm",
    *,
    width: int = 1440,
    height: int = 840,
) -> None:
    if not enabled or not hasattr(cfg, "scene"):
        return
    view = camera_view(task, robot)
    eye, lookat = view["eye"], view["lookat"]
    if hasattr(cfg, "sim"):
        cfg.sim.default_visualizer_cfg = VisualizerCfg(eye=eye, lookat=lookat)
    cfg.scene.front_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/front_camera",
        update_period=0.0,
        height=int(height),
        width=int(width),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 12.0),
        ),
        offset=CameraCfg.OffsetCfg(pos=eye, rot=(0.5, -0.5, -0.5, 0.5), convention="ros"),
    )


def aim_camera(env, task: str, robot: str = "openarm") -> None:
    view = camera_view(task, robot)
    try:
        cam = env.scene["front_camera"]
    except Exception:
        return
    origin = as_torch(env.scene.env_origins)[0].detach()
    eyes = origin + torch.tensor(view["eye"], device=origin.device, dtype=origin.dtype)
    targets = origin + torch.tensor(view["lookat"], device=origin.device, dtype=origin.dtype)
    cam.set_world_poses_from_view(eyes.unsqueeze(0), targets.unsqueeze(0))
    for _ in range(3):
        env.sim.render()


def grab(env) -> np.ndarray | None:
    try:
        if "front_camera" in env.scene.sensors:
            rgb = as_torch(env.scene["front_camera"].data.output["rgb"])[0, ..., :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            return rgb
    except Exception:
        pass
    try:
        frame = env.render()
        if frame is None:
            return None
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()
        if frame.ndim == 4:
            frame = frame[0]
        if frame.dtype != np.uint8:
            if float(np.max(frame)) <= 1.0:
                frame = frame * 255.0
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame[..., :3]
    except Exception:
        return None
