"""Bake the SDG V1 robot's visual bindings into a portable ATOM USD sublayer."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pxr import Usd, UsdGeom


ASSET_DIR = Path(__file__).resolve().parents[1] / "assets/robots/atom"


def partitions(report):
    fields = ("link", "base", "accent", "total_faces", "accent_faces")
    return Counter(tuple(row[k] for k in fields) for row in report["visuals"])


def build(source, urdf, report):
    # Only the build step uses the reference project's appearance authoring code.
    sys.path.insert(0, str(source / "src"))
    from med_box_sdg.scene import robot_appearance

    robot_appearance.ROOT = source / "local_preview"
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/ATOM").GetPrim()
    robot = ASSET_DIR / "atom_robot.usd"
    root.GetReferences().AddReference(str(robot))
    if stage.GetCompositionErrors():
        raise RuntimeError(stage.GetCompositionErrors())

    # The source reference stays in the anonymous root layer. Export only new opinions.
    layer = stage.GetSessionLayer()
    stage.SetEditTarget(layer)
    data = robot_appearance.apply(stage, urdf, root="/ATOM")
    if report:
        expected = json.loads(report.read_text(encoding="utf-8"))
        if data["palette_sha256"] != expected["palette_sha256"] or partitions(data) != partitions(expected):
            raise ValueError("ATOM palette or per-link face partitions differ from the SDG reference")
    visuals = data["visuals"]
    if not visuals or not data["physics_and_geometry_unchanged"]:
        raise ValueError("No visual bindings or changed physical attributes")
    layer.customLayerData = {
        "source": "med_box_sdg/scene/robot_appearance.py",
        "profile": data["version"],
        "palette_sha256": data["palette_sha256"],
        "robot_sha256": sha256(robot.read_bytes()).hexdigest(),
        "urdf_sha256": sha256(urdf.read_bytes()).hexdigest(),
        "visual_meshes": len(visuals),
        "accent_faces": sum(r["accent_faces"] for r in visuals),
    }
    output = ASSET_DIR / "atom_appearance.usdc"
    with TemporaryDirectory(dir=ASSET_DIR) as temp:
        path = Path(temp) / output.name
        if not layer.Export(str(path)):
            raise RuntimeError(f"Could not export {path}")
        path.replace(output)
    print(output, layer.customLayerData)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to med_box_pick_place_sdg")
    parser.add_argument("--urdf", type=Path, help="Default: local_preview/prepared/exact.urdf")
    parser.add_argument("--report", type=Path, help="Check against a reference robot_appearance_report.json")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    build(source, args.urdf or source / "local_preview/prepared/exact.urdf", args.report)
