"""遥操软体袋子闩锁。

合爪且指缝伸进袋内时，抓住附近的网格节点，这些点之后跟着这只手平移。
另一只手同样可以抓住另一片节点。两手拉开时，被夹住的点各自跟随，中间的网格留在原处由软体拉开。
夹爪打开后放开它抓住的节点。

OpenArm 两指连杆原点在指根，指腹沿手的局部 +Z 再往前 75 mm。
判定沿这段指缝取样，避免指根还在袋外时把已经夹住的软体漏掉。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simulation_rl_infra.planning.quat_order import xyzw_to_wxyz
from simulation_rl_infra.sim_tensors import as_torch

_FINGERS = {
    "openarm": {
        "left": ("openarm_left_left_finger", "openarm_left_right_finger", "openarm_left_hand"),
        "right": ("openarm_right_left_finger", "openarm_right_right_finger", "openarm_right_hand"),
    },
    "piper": {
        "left": ("left_link7", "left_link8", "left_link6"),
        "right": ("right_link7", "right_link8", "right_link6"),
    },
}
# 与 planning/openarm_nut_arm.TCP_FROM_JAW 一致：指根中点到指腹。
OPENARM_PAD_OFFSET = 0.075
_GAP_SAMPLES = (0.0, 0.25, 0.5, 0.75, 1.0)


def _inside(point: np.ndarray, low: np.ndarray, high: np.ndarray) -> bool:
    return bool(np.all(point >= low) and np.all(point <= high))


def _segment_reaches(start: np.ndarray, end: np.ndarray, low: np.ndarray, high: np.ndarray) -> bool:
    for t in _GAP_SAMPLES:
        point = start * (1.0 - t) + end * t
        if _inside(point, low, high):
            return True
    return False


def _vec(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _hand_forward(quat_wxyz: np.ndarray) -> np.ndarray:
    """手部四元数（wxyz）的局部 +Z，OpenArm 上指向指腹。"""
    w, x, y, z = (float(v) for v in quat_wxyz[:4])
    return np.array(
        [
            2.0 * w * y + 2.0 * x * z,
            -2.0 * w * x + 2.0 * y * z,
            1.0 - 2.0 * x * x - 2.0 * y * y,
        ],
        dtype=np.float64,
    )


class DeformableGraspLatch:
    def __init__(self, grip_radius: float = 0.03, min_nodes: int = 8) -> None:
        self.grip_radius = float(grip_radius)
        self.min_nodes = int(min_nodes)
        self._index: dict[str, np.ndarray] = {}
        self._offset: dict[str, np.ndarray] = {}

    @property
    def latched(self) -> bool:
        return bool(self._index)

    @property
    def sides(self) -> set[str]:
        return set(self._index)

    @property
    def gripped_indices(self) -> np.ndarray:
        if not self._index:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate([self._index[side] for side in sorted(self._index)])

    def update_nodes(
        self,
        nodes: np.ndarray,
        left_jaw: np.ndarray,
        right_jaw: np.ndarray,
        left_closed: bool,
        right_closed: bool,
        bag_min: np.ndarray,
        bag_max: np.ndarray,
        *,
        margin: float = 0.0,
        left_base: np.ndarray | None = None,
        right_base: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """返回更新后的节点坐标。没有手夹住时返回 None。

        ``left_jaw`` / ``right_jaw`` 是跟随点（指腹中心）。``*_base`` 是指根中点；
        给出后，指根到指腹的整段伸进袋子（含 ``margin``）即算夹住。
        """
        pts = np.asarray(nodes, dtype=np.float64).reshape(-1, 3)
        jaws = {
            "left": np.asarray(left_jaw, dtype=np.float64).reshape(3),
            "right": np.asarray(right_jaw, dtype=np.float64).reshape(3),
        }
        bases = {
            "left": None if left_base is None else np.asarray(left_base, dtype=np.float64).reshape(3),
            "right": None if right_base is None else np.asarray(right_base, dtype=np.float64).reshape(3),
        }
        closed = {"left": bool(left_closed), "right": bool(right_closed)}
        pad = float(margin)
        low = np.asarray(bag_min, dtype=np.float64).reshape(3) - pad
        high = np.asarray(bag_max, dtype=np.float64).reshape(3) + pad
        for side in list(self._index):
            if not closed[side]:
                del self._index[side]
                del self._offset[side]
        for side, jaw in jaws.items():
            start = jaw if bases[side] is None else bases[side]
            if closed[side] and side not in self._index and _segment_reaches(start, jaw, low, high):
                self._claim(pts, side, jaw)
        if not self._index:
            return None
        out = pts.copy()
        for side, index in self._index.items():
            out[index] = jaws[side] + self._offset[side]
        return out

    def _claim(self, nodes: np.ndarray, side: str, jaw: np.ndarray) -> None:
        owned = self.gripped_indices
        dist = np.linalg.norm(nodes - jaw.reshape(1, 3), axis=1)
        if owned.size:
            dist = dist.copy()
            dist[owned] = np.inf
        within = np.flatnonzero(dist <= self.grip_radius)
        if within.size >= self.min_nodes:
            choose = within
        else:
            order = np.argsort(dist)
            finite = order[np.isfinite(dist[order])]
            count = max(self.min_nodes, int(within.size))
            choose = finite[:count]
        if choose.size == 0:
            return
        self._index[side] = choose.astype(np.int64)
        self._offset[side] = nodes[choose] - jaw.reshape(1, 3)


def finger_gap(robot: Any, robot_name: str, side: str):
    """指缝两端：指根中点、指腹中点。Piper 两端重合。缺任一指则返回 None。"""
    names = list(robot.body_names)
    spec = _FINGERS[robot_name][side]
    pts = []
    for name in spec[:2]:
        if name not in names:
            return None
        pts.append(_vec(robot.data.body_pos_w[0, names.index(name)]))
    base = 0.5 * (pts[0] + pts[1])
    if robot_name != "openarm" or spec[2] not in names:
        return base, base.copy()
    quat = _vec(xyzw_to_wxyz(as_torch(robot.data.body_quat_w)[0, names.index(spec[2])]))
    pad = base + _hand_forward(quat) * OPENARM_PAD_OFFSET
    return base, pad


def jaw_position(robot: Any, robot_name: str, side: str):
    """合爪指腹中心。OpenArm 从两指连杆原点沿手的 +Z 前移到指腹。"""
    gap = finger_gap(robot, robot_name, side)
    if gap is None:
        return None
    return gap[1]
