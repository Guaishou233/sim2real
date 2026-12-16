"""Generate or validate one ATOM table with eight five-episode families."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from simulation_rl_infra.data.atom_v3.export import (
    export_batch,
    finalize_media,
    load,
    reference_contract,
)
from simulation_rl_infra.data.atom_v3.layout import configuration, dump, physics_scene
from simulation_rl_infra.data.atom_v3.replay import build_batch
from simulation_rl_infra.data.atom_v3.validate import check_edits, validate_batch

SCRIPTS = Path(__file__).resolve().parent


def selected_layouts(root):
    index = load(root / "index.json")
    groups = []
    for group in range(1, index["subsets"] + 1):
        samples = []
        for v in range(5):
            c = load(root / "T01" / f"S{group:02}" / f"R{v:02}" / "recovery/input_config.json")
            samples.append({"seed": c["seed"], "layout": c["sampled_layout"]})
        check_edits([s["layout"] for s in samples])
        groups.append({"episodes": samples, "appearance_seed": c["batch_config"]["appearance_seed"]})
    return {
        "seed": c["batch_config"]["seed"],
        "v3_index_sha256": c["source_v3_index_sha256"],
        "center_xy_m": index["center_xy_m"],
        "groups": groups,
    }


def prepare(args, work):
    recipe = load(args.layouts) if args.layouts else None
    seed = recipe["seed"] if recipe else args.seed
    cfg = configuration(args.v3, seed, 8)
    if recipe:
        if recipe["v3_index_sha256"] != cfg["v3_index_sha256"]:
            raise ValueError("Recipe refers to another V3 catalogue")
        cfg["table_center_xy_m"] = recipe["center_xy_m"]
        for group, fixed in zip(cfg["groups"], recipe["groups"], strict=True):
            rows = [r["layout"] for r in fixed["episodes"]]
            check_edits(rows)
            group.update(
                fixed,
                ids=[rows[0]["ids"][0], rows[3]["ids"][0], *rows[0]["ids"][1:]],
                background=rows[0]["poses"][1:],
                yaw=rows[0]["poses"][0][2],
            )
    work.mkdir(parents=True, exist_ok=True)
    config = work / "config.json"
    if config.exists():
        if load(config) != json.loads(json.dumps(cfg, default=lambda a: a.tolist())):
            raise ValueError("Different configuration. Select a new output directory.")
    else:
        if (args.output / "ATOM_V3").exists():
            raise ValueError(
                "Dataset exists without its work directory. Use --validate-only or a new output."
            )
        dump(config, cfg)
    if not (work / "physics.usda").exists():
        physics_scene(work / "physics.usda", cfg)


def run(args, root, work):
    reference_contract(args.reference)
    if not (args.robot_dir / "robot.urdf").is_file():
        raise FileNotFoundError(args.robot_dir / "robot.urdf")
    prepare(args, work)
    if not (root / "index.json").exists():
        subprocess.run(
            [
                sys.executable,
                SCRIPTS / "atom_v3_collect.py",
                "--viz",
                "none",
                "--work",
                work,
                "--cpu-physics",
            ],
            check=True,
        )
        build_batch(work, root / "T01", args.v3)
        export_batch(work, root, args.reference, args.robot_dir)
    for group in sorted((root / "T01").glob("S??")):
        pending = []
        for dest in sorted(group.glob("R??")):
            if not (dest / "dataset/render.json").exists():
                partial = dest / "dataset/frame_masks/masks.zip.part"
                if partial.exists():
                    partial.rename(work / f"{group.name}_{dest.name}_{time.time_ns()}.zip.part")
                pending.append(dest)
        if pending:
            subprocess.run([sys.executable, SCRIPTS / "atom_v3_render.py", *pending], check=True)
        for dest in sorted(group.glob("R??")):
            finalize_media(dest)
    dump(root / "layouts.json", selected_layouts(root))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="Parent of cpu/ and ATOM_V3/")
    p.add_argument("--reference", type=Path, default=Path.home() / "Downloads/P03_R04")
    p.add_argument("--v3", type=Path, default=SCRIPTS.parents[1] / "V3")
    p.add_argument("--robot-dir", type=Path, default=SCRIPTS.parents[1] / "atom_assets/robot")
    p.add_argument(
        "--sdg-root",
        type=Path,
        required=True,
        help="med_box_pick_place_sdg checkout containing src/med_box_sdg/",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, default=20261216)
    mode.add_argument(
        "--layouts", type=Path, help="Use a previous layouts.json and require fresh successful PhysX rollouts"
    )
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    args.output = args.output.resolve()
    sdg = args.sdg_root.resolve() / "src"
    if not (sdg / "med_box_sdg").is_dir():
        p.error("Missing src/med_box_sdg under --sdg-root")
    sys.path.insert(0, str(sdg))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(sdg), str(SCRIPTS.parent), os.environ.get("PYTHONPATH", "")]
    )
    root = args.output / "ATOM_V3"
    if not args.validate_only:
        run(args, root, args.output / "cpu")
    if load(root / "layouts.json") != selected_layouts(root):
        raise ValueError("layouts.json differs from the recorded layouts")
    validate_batch(root, args.reference)
    if not args.validate_only:
        from simulation_rl_infra.data.atom_v3.viewer import write_viewer

        write_viewer(root)
    print("Verified", root)


if __name__ == "__main__":
    main()
