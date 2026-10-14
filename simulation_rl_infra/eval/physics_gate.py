"""物理几何门禁：接触前位移 / 未闩锁悬空 / 单帧跳变。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PhysicsThresholds:
    max_precontact_moves: int = 8
    max_airborne_frames: int = 0
    # 软体/接触瞬间可略大于刚体；>0.06 仍视为瞬移
    max_obj_step: float = 0.055


DEFAULT_THRESHOLDS = PhysicsThresholds()


def evaluate_physics(
    *,
    precontact_moves: int,
    airborne_frames: int,
    max_obj_step: float,
    thresholds: PhysicsThresholds = DEFAULT_THRESHOLDS,
) -> tuple[bool, list[str]]:
    """返回 (ok, reasons)。reasons 非空表示硬失败原因。"""
    reasons: list[str] = []
    if precontact_moves > thresholds.max_precontact_moves:
        reasons.append(
            f"precontact_moves={precontact_moves} > {thresholds.max_precontact_moves}"
        )
    if airborne_frames > thresholds.max_airborne_frames:
        reasons.append(
            f"airborne_frames={airborne_frames} > {thresholds.max_airborne_frames}"
        )
    if max_obj_step > thresholds.max_obj_step:
        reasons.append(f"max_obj_step={max_obj_step:.4f} > {thresholds.max_obj_step}")
    return (len(reasons) == 0), reasons


def assert_physics_ok(result: Any, *, hard_fail: bool = True) -> bool:
    """对 DemoResult（或兼容对象）做门禁；hard_fail 时抛 AssertionError。"""
    # 优先信任 DemoResult.physics_ok（任务可自定义步长阈值，如 nut_thread=0.07）
    flagged = getattr(result, "physics_ok", None)
    if flagged is not None:
        ok = bool(flagged)
        reasons = [] if ok else ["physics_ok=False"]
        if not ok:
            # 附带默认阈值诊断信息，便于日志
            _, detail = evaluate_physics(
                precontact_moves=int(getattr(result, "precontact_moves", 0)),
                airborne_frames=int(getattr(result, "airborne_frames", 0)),
                max_obj_step=float(getattr(result, "max_obj_step", 0.0)),
            )
            reasons.extend(detail)
    else:
        ok, reasons = evaluate_physics(
            precontact_moves=int(getattr(result, "precontact_moves", 0)),
            airborne_frames=int(getattr(result, "airborne_frames", 0)),
            max_obj_step=float(getattr(result, "max_obj_step", 0.0)),
        )
    if not ok and hard_fail:
        raise AssertionError("physics gate failed: " + "; ".join(reasons))
    return ok
