"""可达工作空间：半透明盒 + 线框边 + 路点球（对齐 waypoints.workspace_bounds）。"""

from __future__ import annotations

from typing import Any

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg

from simulation_rl_infra.planning.waypoints import workspace_bounds

# 圆柱默认沿局部 Z；转到世界 X / Y
_QUAT_Z = (1.0, 0.0, 0.0, 0.0)
_QUAT_X = (0.70710678, 0.0, 0.70710678, 0.0)  # Z→+X（绕 Y +90°）
_QUAT_Y = (0.70710678, -0.70710678, 0.0, 0.0)  # Z→+Y（绕 X -90°）


class WorkspaceGuide:
    """在场景中绘制 `_WS_*` 半透明盒、线框与（可选）路点球。

    盒 / 边 / 球分三个 PointInstancer，避免混原型触发 Fabric 警告。
    """

    def __init__(
        self,
        device: str | torch.device = "cuda:0",
        *,
        robot: str = "openarm",
        box_opacity: float = 0.10,
        waypoint_radius: float = 0.028,
        show_fill: bool = True,
    ) -> None:
        self._device = device
        self._robot = robot
        self._ws = workspace_bounds(robot)
        self._show_fill = show_fill

        box_cfg = VisualizationMarkersCfg(
            prim_path="/World/Visuals/SimRLWorkspaceBox",
            markers={
                "box": sim_utils.CuboidCfg(
                    size=(1.0, 1.0, 1.0),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.15, 0.90, 1.0),
                        opacity=box_opacity,
                        roughness=0.9,
                    ),
                ),
            },
        )
        edge_cfg = VisualizationMarkersCfg(
            prim_path="/World/Visuals/SimRLWorkspaceEdges",
            markers={
                "edge": sim_utils.CylinderCfg(
                    radius=0.006,
                    height=1.0,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.0, 1.0, 1.0),
                        opacity=1.0,
                        roughness=0.35,
                    ),
                ),
            },
        )
        wp_cfg = VisualizationMarkersCfg(
            prim_path="/World/Visuals/SimRLWorkspaceWaypoints",
            markers={
                "wp": sim_utils.SphereCfg(
                    radius=waypoint_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.45, 0.05),
                        opacity=1.0,
                        roughness=0.3,
                    ),
                ),
            },
        )
        self._box = VisualizationMarkers(box_cfg)
        self._edges = VisualizationMarkers(edge_cfg)
        self._wps = VisualizationMarkers(wp_cfg)

    def update(
        self,
        origin_w: torch.Tensor,
        waypoint_positions: list[torch.Tensor] | None = None,
    ) -> None:
        """按 env origin 放置工作空间盒；可选叠放世界坐标路点。"""
        device = self._device
        origin = origin_w.reshape(3).to(device)
        ws = self._ws
        xmin, xmax = ws["x"]
        ymin, ymax = ws["y"]
        zmin, zmax = ws["z"]
        sx, sy, sz = xmax - xmin, ymax - ymin, zmax - zmin
        cx = float(origin[0] + 0.5 * (xmin + xmax))
        cy = float(origin[1] + 0.5 * (ymin + ymax))
        cz = float(origin[2] + 0.5 * (zmin + zmax))

        # 半透明填充（可关，只留线框）
        if self._show_fill:
            self._box.visualize(
                translations=torch.tensor([[cx, cy, cz]], device=device, dtype=torch.float32),
                orientations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32),
                scales=torch.tensor([[sx, sy, sz]], device=device, dtype=torch.float32),
                marker_indices=torch.zeros(1, device=device, dtype=torch.long),
            )
        else:
            self._box.visualize(
                translations=torch.tensor([[0.0, 0.0, -10.0]], device=device, dtype=torch.float32),
                orientations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32),
                scales=torch.zeros((1, 3), device=device, dtype=torch.float32),
                marker_indices=torch.zeros(1, device=device, dtype=torch.long),
            )

        # 12 条边
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        edges: list[tuple[tuple[float, float, float], tuple[float, float, float, float], float]] = [
            ((cx, cy - hy, cz - hz), _QUAT_X, sx),
            ((cx, cy + hy, cz - hz), _QUAT_X, sx),
            ((cx, cy - hy, cz + hz), _QUAT_X, sx),
            ((cx, cy + hy, cz + hz), _QUAT_X, sx),
            ((cx - hx, cy, cz - hz), _QUAT_Y, sy),
            ((cx + hx, cy, cz - hz), _QUAT_Y, sy),
            ((cx - hx, cy, cz + hz), _QUAT_Y, sy),
            ((cx + hx, cy, cz + hz), _QUAT_Y, sy),
            ((cx - hx, cy - hy, cz), _QUAT_Z, sz),
            ((cx + hx, cy - hy, cz), _QUAT_Z, sz),
            ((cx - hx, cy + hy, cz), _QUAT_Z, sz),
            ((cx + hx, cy + hy, cz), _QUAT_Z, sz),
        ]
        et = torch.tensor([e[0] for e in edges], device=device, dtype=torch.float32)
        eo = torch.tensor([e[1] for e in edges], device=device, dtype=torch.float32)
        es = torch.tensor([[1.0, 1.0, e[2]] for e in edges], device=device, dtype=torch.float32)
        self._edges.visualize(
            translations=et,
            orientations=eo,
            scales=es,
            marker_indices=torch.zeros(len(edges), device=device, dtype=torch.long),
        )

        # 橙色路点球（去重）
        pts: list[list[float]] = []
        if waypoint_positions:
            seen: set[tuple[float, float, float]] = set()
            for p in waypoint_positions:
                if p is None:
                    continue
                pw = p.reshape(3).to(device)
                key = (round(float(pw[0]), 4), round(float(pw[1]), 4), round(float(pw[2]), 4))
                if key in seen:
                    continue
                seen.add(key)
                pts.append([key[0], key[1], key[2]])
        if pts:
            t = torch.tensor(pts, device=device, dtype=torch.float32)
            n = t.shape[0]
            self._wps.visualize(
                translations=t,
                orientations=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n, device=device, dtype=torch.float32),
                scales=torch.ones((n, 3), device=device, dtype=torch.float32),
                marker_indices=torch.zeros(n, device=device, dtype=torch.long),
            )
        else:
            # 无路点时隐藏到远处，避免残留上一帧
            self._wps.visualize(
                translations=torch.tensor([[0.0, 0.0, -10.0]], device=device, dtype=torch.float32),
                orientations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32),
                scales=torch.zeros((1, 3), device=device, dtype=torch.float32),
                marker_indices=torch.zeros(1, device=device, dtype=torch.long),
            )


def collect_workspace_waypoints_from_demo(demo: Any) -> list[torch.Tensor]:
    """从 scripted demo 的 TaskWaypoints 收集关键点（已 clamp 后的路点）。"""
    wp = getattr(demo, "_wp", None)
    if wp is None:
        return []
    names = (
        "left_approach",
        "left_grasp",
        "left_hover",
        "left_lift",
        "left_place",
        "left_place_high",
        "right_approach",
        "right_grasp",
        "right_hover",
        "right_lift",
        "right_place",
        "right_place_high",
        "place_object",
    )
    out: list[torch.Tensor] = []
    for name in names:
        p = getattr(wp, name, None)
        if p is not None:
            out.append(p)
    return out
