"""juyue 风格位姿引导：物体 / 目标 / 末端 RGB 坐标轴。"""

from __future__ import annotations

from typing import Any

import torch

from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG

from simulation_rl_infra.sim_tensors import as_torch


class PoseGuide:
    """在录制画面中绘制物体位姿、目标位姿与双臂末端坐标系。"""

    def __init__(self, device: str | torch.device = "cuda:0", scale: float = 0.12) -> None:
        cfg = FRAME_MARKER_CFG.copy()
        cfg.prim_path = "/World/Visuals/SimRLPoseGuide"
        # 缩小轴标，贴近 juyue 演示密度
        if "frame" in cfg.markers:
            cfg.markers["frame"].scale = (scale, scale, scale)
        self._marker = VisualizationMarkers(cfg)
        self._device = device
        self._identity = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)

    def update(
        self,
        *,
        object_pos_w: torch.Tensor | None = None,
        object_quat_w: torch.Tensor | None = None,
        target_pos_w: torch.Tensor | None = None,
        left_ee_pos_w: torch.Tensor | None = None,
        left_ee_quat_w: torch.Tensor | None = None,
        right_ee_pos_w: torch.Tensor | None = None,
        right_ee_quat_w: torch.Tensor | None = None,
    ) -> None:
        translations: list[torch.Tensor] = []
        orientations: list[torch.Tensor] = []

        def _add(pos: torch.Tensor | None, quat: torch.Tensor | None) -> None:
            if pos is None:
                return
            p = pos.reshape(3).to(self._device)
            q = self._identity if quat is None else quat.reshape(4).to(self._device)
            translations.append(p)
            orientations.append(q)

        _add(object_pos_w, object_quat_w)
        _add(target_pos_w, None)
        _add(left_ee_pos_w, left_ee_quat_w)
        _add(right_ee_pos_w, right_ee_quat_w)

        if not translations:
            return
        t = torch.stack(translations, dim=0)
        o = torch.stack(orientations, dim=0)
        # prototype 0 = frame
        idx = torch.zeros(t.shape[0], dtype=torch.long, device=self._device)
        self._marker.visualize(translations=t, orientations=o, marker_indices=idx)


def collect_pose_guide_from_demo(env: Any, demo: Any) -> dict[str, torch.Tensor | None]:
    """从 env / demo 采集引导位姿。"""
    robot = env.scene["robot"]
    origin = env.scene.env_origins[0]
    out: dict[str, torch.Tensor | None] = {
        "object_pos_w": None,
        "object_quat_w": None,
        "target_pos_w": None,
        "left_ee_pos_w": None,
        "left_ee_quat_w": None,
        "right_ee_pos_w": None,
        "right_ee_quat_w": None,
    }
    try:
        obj = env.scene["object"]
        if hasattr(obj.data, "root_pos_w"):
            out["object_pos_w"] = as_torch(obj.data.root_pos_w)[0]
            out["object_quat_w"] = as_torch(obj.data.root_quat_w)[0]
        elif hasattr(obj.data, "nodal_pos_w"):
            out["object_pos_w"] = obj.data.nodal_pos_w[0].mean(dim=0)
    except Exception:
        pass

    if getattr(demo, "spec", None) is not None:
        place = torch.tensor(demo.spec.place_pos, device=origin.device, dtype=origin.dtype)
        out["target_pos_w"] = origin + place

    try:
        li = demo.left_ee
        ri = demo.right_ee
        from simulation_rl_infra.policy.scripted_demo import _body_index

        li_i = _body_index(robot, li)
        ri_i = _body_index(robot, ri)
        out["left_ee_pos_w"] = robot.data.body_pos_w[0, li_i]
        out["left_ee_quat_w"] = as_torch(robot.data.body_quat_w)[0, li_i]
        out["right_ee_pos_w"] = robot.data.body_pos_w[0, ri_i]
        out["right_ee_quat_w"] = as_torch(robot.data.body_quat_w)[0, ri_i]
    except Exception:
        pass
    return out
