"""Run ATOM physics for one table, retaining complete successful trials."""

import argparse
from pathlib import Path

from simulation_rl_infra import parse_launcher_args

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cpu-physics", action="store_true")
    parser.add_argument("--groups", type=int, nargs="+")
    args = parse_launcher_args(parser)
    from isaaclab.app import launch_simulation

    with launch_simulation(None, args):
        from simulation_rl_infra.data.atom_v3.collect import run

        run(args.work.resolve(), args.groups, args.cpu_physics)
