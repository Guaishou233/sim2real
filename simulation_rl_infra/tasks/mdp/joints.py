"""关节名匹配（无 Isaac 依赖，供观测和奖励共用）。"""

from __future__ import annotations

import re


def match_joint_ids(joint_names: list[str], patterns: list[str]) -> list[int]:
    """按正则全匹配关节名，保持 `joint_names` 里的顺序。"""
    ids: list[int] = []
    for index, name in enumerate(joint_names):
        for pattern in patterns:
            if re.fullmatch(pattern, name):
                ids.append(index)
                break
    if not ids:
        raise ValueError(f"No joints matched {patterns} in {joint_names}")
    return ids
