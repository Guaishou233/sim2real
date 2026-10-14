"""仓库根与本地资产路径解析（独立检出 / 嵌套 IsaacLab 均可）。"""

from __future__ import annotations

import os
from pathlib import Path

# simulation_rl_infra/simulation_rl_infra/paths.py → 仓库根
_REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    env = os.environ.get("SIMRL_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return _REPO_ROOT


def assets_dir() -> Path:
    return repo_root() / "assets"


def piper_asset_dir() -> Path:
    return assets_dir() / "robots" / "piper"


def juyue_reference_dir() -> Path:
    return assets_dir() / "reference" / "juyue"


def demo_videos_dir() -> Path:
    return assets_dir() / "demos" / "videos"


def isaaclab_path() -> Path | None:
    env = os.environ.get("ISAACLAB_PATH")
    if env:
        return Path(env).expanduser().resolve()
    parent = repo_root().parent
    if (parent / "isaaclab.sh").is_file():
        return parent
    return None
