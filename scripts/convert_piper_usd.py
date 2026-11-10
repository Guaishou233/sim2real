#!/usr/bin/env python3
"""按 config.yaml 重导 Piper dual USD。需 Isaac Sim / Lab 3。

用法：
  ~/.venvs/lab3/bin/python scripts/convert_piper_usd.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_rl_infra.lab3 import install_lab3_cli

install_lab3_cli()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Re-convert Piper dual URDF → USD")
add_launcher_args(parser)
args = parser.parse_args()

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
    with launch_simulation(None, args):
        raise SystemExit(main())
