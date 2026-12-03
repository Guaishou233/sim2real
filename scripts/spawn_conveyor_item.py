#!/usr/bin/env python3
"""Compose a single fixed or randomly selected parcel at the warehouse's USD marker."""
import argparse
import os
from pathlib import Path
import random

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

SCENE = Path(__file__).resolve().parents[1] / "assets/Sences/ConveyorBeltParcels.usda"
MARKER = "/World/Object_point"


def spawn_item(output: Path, *, item="random", seed=None, scene=SCENE, random_pose=False):
    source = Usd.Stage.Open(str(scene))
    marker = source.GetPrimAtPath(MARKER)
    if not marker or not marker.IsA(UsdGeom.Xform):
        raise ValueError(f"Missing Xform {MARKER} in {scene}")
    parcel = marker.GetChild("Parcel")
    variants = parcel.GetVariantSet("item").GetVariantNames() if parcel else []
    if not variants:
        raise ValueError(f"{scene} has no parcel variants at {MARKER}")
    rng = random.Random(seed)
    if item == "random":
        item = rng.choice(sorted(variants))
    if item not in variants:
        raise ValueError(f"Unknown item {item!r}. Choose from {', '.join(variants)}")
    # Compose trial opinions in the session layer so the warehouse and parcel assets stay reusable.
    source.SetEditTarget(source.GetSessionLayer())
    parcel.GetVariantSet("item").SetVariantSelection(item)
    if random_pose:
        # Rotate around the parcel origin. Mailers retain their authored flat orientation
        # and can start on either broad face. Cartons can rest on any of their six faces.
        faces = [(0, 0), (180, 0)]
        if parcel.HasAPI(UsdPhysics.RigidBodyAPI):
            faces.extend([(90, 0), (-90, 0), (0, 90), (0, -90)])
        roll, pitch = rng.choice(faces)
        xform = UsdGeom.Xformable(marker)
        shift = xform.GetTranslateOp("trial") or xform.AddTranslateOp(opSuffix="trial")
        angles = xform.GetRotateXYZOp("trial") or xform.AddRotateXYZOp(opSuffix="trial")
        shift.Set((rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.0))
        angles.Set((roll, pitch, rng.uniform(-180, 180)))
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(source.GetSessionLayer())
    layer.defaultPrim = source.GetDefaultPrim().GetName()
    layer.pseudoRoot.SetInfo("metersPerUnit", UsdGeom.GetStageMetersPerUnit(source))
    layer.pseudoRoot.SetInfo("upAxis", UsdGeom.GetStageUpAxis(source))
    layer.timeCodesPerSecond = source.GetTimeCodesPerSecond()
    layer.subLayerPaths = [os.path.relpath(scene, output.parent)]
    with output.open("x", encoding="utf-8") as file:
        file.write(layer.ExportToString())
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New USD ASCII scene (.usda)")
    parser.add_argument("--item", default="random", help="USD item variant or random (default)")
    parser.add_argument("--seed", type=int, help="Reproduce the item and pose draw")
    parser.add_argument("--random-pose", action="store_true", help="Sample a lateral offset, starting face and yaw")
    parser.add_argument("--scene", type=Path, default=SCENE, help="Parcel scene or an evaluation layer that includes it")
    args = parser.parse_args()
    if args.out.suffix != ".usda":
        parser.error("--out requires a .usda filename")
    selected = spawn_item(args.out.resolve(), item=args.item, seed=args.seed, scene=args.scene.resolve(),
                          random_pose=args.random_pose)
    print(f"{selected} at {MARKER} -> {args.out}")
