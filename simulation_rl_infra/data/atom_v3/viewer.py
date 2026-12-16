"""Build an offline, relative-path video browser for the exported batch."""

import json
from pathlib import Path

from .export import load


def write_viewer(root):
    data = load(root / "index.json")
    for row in data["samples"]:
        rec = root / row["path"] / "recovery"
        cfg = load(rec / "input_config.json")
        row["phases"] = load(rec / "plan.json")["phase_start_step"]
        row["image"] = row["path"] + "/recovery/" + cfg["box"]["texture"]
        row["background"] = [
            [box["name_zh"], *pose, *box["size_m"][:2]]
            for box, pose in zip(cfg["other_boxes"], cfg["sampled_layout"]["poses"][1:], strict=True)
        ]
        row["size"] = cfg["box"]["size_m"]
        row["bin_size"] = cfg["bin"]["outer_xy_m"]
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (root / "index.html").write_text(template.replace("/*BATCH*/", text), encoding="utf8")
