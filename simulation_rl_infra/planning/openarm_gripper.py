"""OpenArm 夹爪正运动学（无 Isaac）。

手局部 +Z 指向指腹，局部 +Y 是开合方向。指缝原点是两指连杆原点的中点，
在手上 15 mm；指腹内侧面再沿 +Z 伸出 75 mm，与 ``TCP_FROM_JAW`` 一致。

螺母任务在仿真里量过：指关节 13 mm 时两指腹间距约 24 mm。
因此内侧面在关节坐标内侧 1 mm，间距 = 2 × (q − 1 mm)。q = 0 时两侧指腹交在中线上。
"""

from __future__ import annotations

# 指关节 0.013 m → 间距 2 × (0.013 − 0.001) = 0.024 m。
PAD_INSET = 0.001
PAD_FROM_JAW = 0.075
# 指腹只向张开方向的外侧加厚，内侧面位置由 PAD_INSET 决定。
FINGER_THICKNESS = 0.012
FINGER_WIDTH = 0.020
FINGER_JOINT_LIMIT = 0.044

# 竖放糖盒的世界短边，与 assets/objects.py 里 SUGAR_BOX_SPEC.size_xyz[0] 一致。
SUGAR_OPENING_WIDTH = 0.045


def pad_gap(q: float) -> float:
    """两指腹内侧面的间距。q 为单侧指关节（米）。"""
    return 2.0 * (q - PAD_INSET)


def sugar_finger_joint(opening_width: float = SUGAR_OPENING_WIDTH) -> float:
    """让指腹内侧面贴住 ``opening_width`` 的两侧。合到 0 会穿进物体。"""
    if opening_width <= 0.0:
        raise ValueError(f"opening width must be positive, got {opening_width}")
    q = 0.5 * opening_width + PAD_INSET
    if q > FINGER_JOINT_LIMIT + 1e-9:
        raise ValueError(
            f"opening {opening_width:.4f} m needs finger joint {q:.4f} m, past {FINGER_JOINT_LIMIT}"
        )
    return q


def finger_bounds_in_jaw(q: float) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    """每根指腹在指缝坐标系里的 AABB，(min, max)。

    原点在两指连杆中点。+Y 张开，+Z 指向指尖。厚度向外侧长。
    """
    half_w = 0.5 * FINGER_WIDTH
    inner = q - PAD_INSET
    left = (
        (-half_w, inner, 0.0),
        (half_w, inner + FINGER_THICKNESS, PAD_FROM_JAW),
    )
    right = (
        (-half_w, -(inner + FINGER_THICKNESS), 0.0),
        (half_w, -inner, PAD_FROM_JAW),
    )
    return left, right


def sugar_jaw_to_world(
    point: tuple[float, float, float],
    jaw: tuple[float, float, float],
) -> tuple[float, float, float]:
    """糖盒顶抓（yaw = π/2）：局部 +Y → 世界 +X，局部 +X → 世界 +Y，局部 +Z → 世界 −Z。"""
    return (jaw[0] + point[1], jaw[1] + point[0], jaw[2] - point[2])


def finger_aabbs_sugar(
    q: float,
    jaw: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    """顶抓姿态下两指腹的世界 AABB。"""
    out = []
    for lo, hi in finger_bounds_in_jaw(q):
        corners = (
            sugar_jaw_to_world(lo, jaw),
            sugar_jaw_to_world(hi, jaw),
            sugar_jaw_to_world((lo[0], lo[1], hi[2]), jaw),
            sugar_jaw_to_world((hi[0], hi[1], lo[2]), jaw),
        )
        mins = tuple(min(c[i] for c in corners) for i in range(3))
        maxs = tuple(max(c[i] for c in corners) for i in range(3))
        out.append((mins, maxs))
    return tuple(out)


def overlap_depths(
    a: tuple[tuple[float, float, float], tuple[float, float, float]],
    b: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> tuple[float, float, float]:
    """两个 AABB 在三个轴上的重叠长度。分开时为负。"""
    return tuple(min(a[1][i], b[1][i]) - max(a[0][i], b[0][i]) for i in range(3))


def penetrates(
    a: tuple[tuple[float, float, float], tuple[float, float, float]],
    b: tuple[tuple[float, float, float], tuple[float, float, float]],
    *,
    tol: float = 1e-3,
) -> bool:
    """三轴重叠都超过 tol 才算穿进体积。贴在表面上的接触不算。"""
    return all(d > tol for d in overlap_depths(a, b))
