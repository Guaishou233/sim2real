#!/usr/bin/env python3
"""用 Isaac Sim / Lab 3 从双臂 URDF 和 DAE 网格生成 Piper 分层 USD。

用法：
  ~/.venvs/lab3/bin/python scripts/convert_piper_usd.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import launch_simulation
from simulation_rl_infra import parse_launcher_args

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/robots/piper/piper_dual.urdf"
USD_DIR = ROOT / "assets/robots/piper"


def main(usd_dir: Path) -> int:
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    if not URDF.is_file():
        print(f"[err] missing {URDF}; run prepare_piper_dual_urdf.py first")
        return 1
    cfg = UrdfConverterCfg(
        asset_path=str(URDF),
        usd_dir=str(usd_dir.resolve()),
        force_usd_conversion=True,
        fix_base=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=1.0),
        ),
        collision_type="Convex Hull",
        self_collision=False,
        merge_fixed_joints=False,
    )
    conv = UrdfConverter(cfg)
    print(f"[ok] wrote {conv.usd_path}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-convert Piper dual URDF → USD")
    parser.add_argument("--usd-dir", type=Path, default=USD_DIR, help="Directory for generated USD layers")
    args = parse_launcher_args(parser)
    with launch_simulation(None, args):
        raise SystemExit(main(args.usd_dir))
