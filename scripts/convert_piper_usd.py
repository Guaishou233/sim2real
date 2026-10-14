#!/usr/bin/env python3
"""按 config.yaml 重导 Piper dual USD（instanceable + convex_hull）。需 Isaac Sim。

用法：
  ./isaaclab.sh -p simulation_rl_infra/scripts/convert_piper_usd.py --headless
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Re-convert Piper dual URDF → USD")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/robots/piper/piper_dual.urdf"
USD_DIR = ROOT / "assets/robots/piper"


def main() -> int:
    if not URDF.is_file():
        print(f"[err] missing {URDF}; run prepare_piper_dual_urdf.py first")
        return 1
    cfg = UrdfConverterCfg(
        asset_path=str(URDF),
        usd_dir=str(USD_DIR),
        usd_file_name="piper_dual.usd",
        force_usd_conversion=True,
        make_instanceable=True,
        fix_base=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=1.0),
        ),
        collider_type="convex_hull",
        self_collision=False,
        merge_fixed_joints=False,
    )
    conv = UrdfConverter(cfg)
    print(f"[ok] wrote {conv.usd_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
