"""Build a sampled ATOM USD and controlled medicine arrangements from the V3 catalogue."""

import hashlib
import json
from pathlib import Path

import numpy as np

from simulation_rl_infra.paths import assets_dir
from simulation_rl_infra.tasks.atom_medicines import medicine_catalog

CHANGES = (
    "mother",
    "pick_position",
    "place_position",
    "different_medicine_and_pick",
    "different_bin_and_place",
)
BIN_SIZES = {"WhiteBin": (0.24, 0.24), "BlueBin": (0.258, 0.246)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n",
        encoding="utf-8",
    )


def catalogue(v3):
    source = json.loads((v3 / "index.json").read_text())
    primary = {t["id"]: t for t in json.loads((v3 / "primary.json").read_text())["textures"]}
    if len(primary) != source["count"] or primary.keys() != source["models"].keys():
        raise ValueError("V3 index and primary list disagree")
    templates = medicine_catalog()
    result = {}
    for key, row in source["models"].items():
        front = row["faces"]["front"]
        if (
            front["sha256"] != primary[key]["texture_sha256"]
            or front["path"] != primary[key]["texture"]
            or not key.isidentifier()
        ):
            raise ValueError(f"Invalid V3 model {key}")
        for face in row["faces"].values():
            if digest(v3 / face["path"]) != face["sha256"]:
                raise ValueError(f"Invalid V3 texture {key} {face['path']}")
        w, h = front["size"]
        # V3 publishes pixel dimensions only. Prefer exact Chinese-name matches.
        model = min(
            templates,
            key=lambda t: (t.name != row["name_zh"], abs(t.size_m[0] / t.size_m[1] - max(w / h, h / w))),
        )
        result[key] = {
            "model_id": key,
            "name_zh": row["name_zh"],
            "size_m": model.size_m,
            "dimension_template": model.product_id,
            "matched_name": model.name == row["name_zh"],
            "faces": {k: {a: f[a] for a in ("path", "sha256", "size")} for k, f in row["faces"].items()},
        }
    return result


def configuration(v3, seed, count):
    models = catalogue(v3)
    rng = np.random.default_rng(seed)
    center = rng.uniform([-0.115, 0.478], [-0.035, 0.509])
    targets = [
        k
        for k, m in models.items()
        if 0.048 < m["size_m"][1] < 0.074 and 0.035 <= m["size_m"][2] <= 0.055 and m["size_m"][0] > 0.086
    ]
    if len(targets) < 2 or len(models) < 4:
        raise ValueError("Too few suitable V3 medicines")
    rng.shuffle(targets)
    rest = list(set(models) - set(targets[: 2 * count]))
    rest.sort()
    rng.shuffle(rest)
    groups = []
    for i in range(count):
        a, b = targets[2 * i % len(targets)], targets[(2 * i + 1) % len(targets)]
        pool = [k for k in rest + sorted(models) if k not in (a, b)]
        distractors = list(dict.fromkeys(pool))
        ids = [a, b] + [distractors[(2 * i + j) % len(distractors)] for j in (0, 1)]
        clearance = sum(np.linalg.norm(models[k]["size_m"][:2]) for k in ids[2:]) / 2 + 0.018
        for _ in range(500):
            bg = [
                rng.uniform([-0.54, 0.42, -np.pi], [-0.425, 0.565, np.pi]),
                rng.uniform([-0.305, 0.43, -np.pi], [-0.24, 0.585, np.pi]),
            ]
            if np.linalg.norm(bg[0][:2] - bg[1][:2]) > clearance:
                break
        else:
            raise ValueError("Cannot separate the two distractors")
        groups.append(
            {
                "group": i + 1,
                "ids": ids,
                "background": bg,
                "yaw": rng.uniform(-0.62, 0.62),
                "appearance_seed": int(rng.integers(2**31)),
            }
        )
    return {
        "seed": seed,
        "table_center_xy_m": center,
        "groups": groups,
        "models": models,
        "v3_index_sha256": digest(v3 / "index.json"),
    }


def propose(group, variant, rng, mother=None, siblings=()):
    """One source of truth for every allowed edit to the mother layout."""
    import copy

    if "route" in group:
        return transfer_proposal(group, variant, rng, mother, siblings)
    if variant == 0:
        pick = rng.uniform([-0.087, 0.438], [0.061, 0.595])
        dest = rng.uniform([0.205, 0.436], [0.338, 0.548])
        return {
            "ids": [group["ids"][i] for i in (0, 2, 3)],
            "poses": [[*pick, group["yaw"]], *group["background"]],
            "bin": "WhiteBin",
            "bin_xy": dest,
        }
    row = copy.deepcopy(mother)
    if variant in (1, 3):
        if variant == 3:
            row["ids"][0] = group["ids"][1]
        for _ in range(500):
            pick = rng.uniform([-0.119, 0.398], [0.126, 0.614])
            if (
                all(np.linalg.norm(pick - np.asarray(s["poses"][0][:2])) > 0.085 for s in (mother, *siblings))
                and mother["bin_xy"][0] - pick[0] > 0.208
            ):
                row["poses"][0][:2] = list(pick)
                return row
    else:
        if variant == 4:
            row["bin"] = "BlueBin"
        for _ in range(500):
            dest = (
                rng.uniform([0.135, 0.423], [0.382, 0.565])
                if variant == 2
                else rng.uniform([0.135, 0.416], [0.367, 0.55])
            )
            if (
                dest[0] <= 0.337
                and all(
                    np.linalg.norm(dest - np.asarray(s["bin_xy"])) > (0.066 if variant == 2 else 0.052)
                    for s in (mother, *siblings)
                )
                and dest[0] - mother["poses"][0][0] > (0.213 if variant == 2 else 0.222)
            ):
                row["bin_xy"] = dest
                return row
    raise ValueError("No separated candidate for this family")


def physics_scene(path, cfg):
    """Retain V1 table, robot mount, bin, carton contact and PhysicsScene from the task assets."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    scenes = assets_dir() / "Sences"
    base = Sdf.Layer.FindOrOpen(str(scenes / "AtomMedicineTable.usda"))
    stage = Usd.Stage.CreateNew(str(path))
    layer = stage.GetRootLayer()
    stage.SetDefaultPrim(stage.DefinePrim("/World", "Xform"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    origin = Sdf.Layer.FindOrOpen(str(scenes / "LemoReachTable.usda"))
    Sdf.CopySpec(origin, "/PhysicsScene", layer, "/PhysicsScene")
    for name in ("atompoint", "WhiteBin", "MedicineStorageShelf", "_RigidMedicine"):
        Sdf.CopySpec(base, "/World/" + name, layer, "/World/" + name)
    stage.RemovePrim("/World/_RigidMedicine/Source")
    # Sleeping CPU bodies stop reporting contact impulses even while supported.
    prototype = stage.GetPrimAtPath("/World/_RigidMedicine")
    prototype.AddAppliedSchema("PhysxRigidBodyAPI")
    prototype.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    contact = Sdf.Layer.FindOrOpen(str(assets_dir() / "objects/medicines/models/amoxicillin/model.usda"))
    Sdf.CopySpec(contact, "/World/Task/Looks/Contact_carton", layer, "/World/CartonContact")
    stage.GetPrimAtPath("/World/_RigidMedicine/Collider").GetRelationship(
        "material:binding:physics"
    ).SetTargets(["/World/CartonContact"])
    table = stage.DefinePrim("/World/TableV1", "Xform")
    table.GetReferences().AddReference(str(scenes / "TableV1.usd"))
    source = base.GetPrimAtPath("/World/TableV1")
    for attr in source.attributes.values():
        Sdf.CopySpec(base, attr.path, layer, attr.path)
    attr = table.GetAttribute("xformOp:translate:placement")
    attr.Set(Gf.Vec3d(*cfg["table_center_xy_m"], attr.Get()[2]))
    Sdf.CopySpec(base, "/World/WhiteBin", layer, "/World/BlueBin")
    blue = stage.GetPrimAtPath("/World/BlueBin")
    blue.GetAttribute("xformOp:translate").Set(Gf.Vec3d(7, 6, 0))
    x, y = BIN_SIZES["BlueBin"]
    for piece, dims, xy in (
        ("Floor/Base", (x, y), (0, 0)),
        ("Walls/East", (0.006, y), (x / 2 - 0.003, 0)),
        ("Walls/West", (0.006, y), (0.003 - x / 2, 0)),
        ("Walls/North", (x - 0.012, 0.006), (0, y / 2 - 0.003)),
        ("Walls/South", (x - 0.012, 0.006), (0, 0.003 - y / 2)),
    ):
        prim = blue.GetPrimAtPath(piece)
        for op, values in (("scale", dims), ("translate", xy)):
            attr = prim.GetAttribute("xformOp:" + op)
            attr.Set(Gf.Vec3d(*values, attr.Get()[2]))
        UsdGeom.Cube(prim).CreateDisplayColorAttr().Set([(0.055, 0.31, 0.65)])
    keys = sorted({k for group in cfg["groups"] for k in group["ids"]})
    stage.DefinePrim("/World/MedicinePool", "Scope")
    for i, key in enumerate(keys):
        size = cfg["models"][key]["size_m"]
        p = stage.DefinePrim("/World/MedicinePool/" + key, "Xform")
        p.GetInherits().AddInherit("/World/_RigidMedicine")
        p.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(
            Gf.Vec3d(9.16 + (i % 8) * 0.24, 5.7 + (i // 8) * 0.20, size[2] / 2)
        )
        p.GetPrimAtPath("Collider").CreateAttribute("xformOp:scale", Sdf.ValueTypeNames.Double3).Set(
            Gf.Vec3d(*size)
        )
    if len(keys) > 32:
        raise ValueError("Use at most 8 families per table for this shelf")
    layer.Save()


def transfer_configuration(v3, base):
    """Two opposite directions on the original table, with separate dynamic carton pools."""
    models = catalogue(v3)
    if digest(v3 / "index.json") != base["v3_index_sha256"]:
        raise ValueError("The V3 source index changed")
    groups = [
        {"group":9,"route":"handoff","placement_arm":"right","yaw":0.,
         "ids":["cn_478b05cfc4","dry_suspension_yellow","cn_a0e78b52ab","cn_e506e0a074"],
         "background":[[-.624,.365,.24],[.418,.362,-.36]],
         "pick":[.216,.5],"bin_xy":[-.38,.518]},
        {"group":10,"route":"stage","placement_arm":"left","yaw":np.pi-.5,
         "ids":["cn_565906","cn_198178","myrtol_capsules","cn_575184"],
         "background":[[-.565,.361,-.24],[.478,.375,.32]],
         "pick":[-.389,.554],"bin_xy":[.222,.519]},
    ]
    for g in groups:
        g["appearance_seed"]=int(np.random.default_rng(base["seed"]+g["group"]).integers(2**31))
    return {"seed":base["seed"],"table_center_xy_m":base["center_xy_m"], "groups":groups, "models":models,
            "v3_index_sha256":base["v3_index_sha256"]}


def transfer_proposal(group, variant, rng, mother, siblings):
    import copy
    left = group["placement_arm"]=="left"
    if variant==0:
        return {"ids":[group["ids"][i] for i in (0,2,3)],
                "poses":[[*group["pick"],group["yaw"]],*group["background"]],
                "bin":"WhiteBin","bin_xy":group["bin_xy"],"route":group["route"],
                "placement_arm":group["placement_arm"]}
    row=copy.deepcopy(mother)
    if variant==3:
        row["ids"][0]=group["ids"][1]
    if variant==4:
        row["bin"]="BlueBin"
    picks=variant in (1,3)
    if picks:
        bounds=([-.422,.423],[-.292,.59]) if left else ([.145,.418],[.278,.591])
    else:
        bounds=([.153,.427],[.293,.547]) if left else ([-.411,.426],[-.305,.547])
    for _ in range(300):
        point=rng.uniform(*bounds)
        previous=[s["poses"][0][:2] if picks else s["bin_xy"] for s in (mother,*siblings)]
        if all(np.linalg.norm(point-p)>.054 for p in previous):
            if picks:
                row["poses"][0][:2]=point
            else:
                row["bin_xy"]=point
            return row
    raise ValueError("Could not separate transfer layouts")
