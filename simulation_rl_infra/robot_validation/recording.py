"""Import measured AZ1/LEMO LeRobot records by channel name and episode."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .session import DEFAULT, JOINTS, OPENINGS, SIDES, write_csv


def import_recording(root, episode, duration, out):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("读取 Parquet 需要在 lab3 环境安装 pyarrow（见 README）") from exc

    root = Path(root).resolve()
    meta = json.loads((root / "meta/info.json").read_text())
    session = json.loads((root / "session.json").read_text())
    config = session["config_snapshot"]
    if (
        "lemo" not in config["robot"].lower()
        or "degrees" not in config["joints"].lower()
        or "0-100" not in config["gripper"]
    ):
        raise ValueError("此归档缺少 LEMO 角度/夹爪 0–100 标定。其他日志可按会话 CSV 导入。")
    names = [f"{s}_joint_{j}.pos" for s in SIDES for j in range(1, 7)] + [f"{s}_gripper.pos" for s in SIDES]
    fields = ["action", "observation.state"]
    indices = {}
    for key in fields:
        layout = meta["features"][key]["names"]
        if len(set(layout)) != len(layout):
            raise ValueError(f"{key} 含重复的通道名")
        indices[key] = [layout.index(n) for n in names]
    tables, sources = [], {}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(
            path, columns=["timestamp", "frame_index", *fields], filters=[("episode_index", "=", episode)]
        )
        if table.num_rows:
            tables.append(table)
            with path.open("rb") as stream:
                sources[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not tables:
        raise ValueError(f"找不到 episode {episode}")

    tab = pa.concat_tables(tables).sort_by([("frame_index", "ascending")])
    stamps = np.asarray(tab["timestamp"])
    full_t = stamps.astype(float)
    t = full_t - full_t[0]
    if (
        not np.isfinite(t).all()
        or (np.diff(t) <= 0).any()
        or not np.all(np.diff(np.array(tab["frame_index"])) == 1)
    ):
        raise ValueError("归档存在重复、缺帧或时钟倒退")
    # LeRobot writes frame-index/fps as float32. Recover the exact grid only
    # if every original timestamp agrees at its stored precision.
    fps = float(meta["fps"])
    grid = np.arange(len(t)) / fps if np.isfinite(fps) and fps > 0 else None
    grid_clock = grid is not None and np.array_equal((full_t[0] + grid).astype(stamps.dtype), stamps)
    if grid_clock:
        t = grid
    keep = len(t) if duration is None else int(np.searchsorted(t, duration + 1e-7, side="right"))
    if keep < 2:
        raise ValueError("截取时长不足两个采样点")
    t = t[:keep]
    trial = {
        "id": f"episode_{episode}",
        "kind": "multi_joint",
        "split": "validation",
        "feedback_gripper_unit": "pct",
    }
    for key, filekey in zip(fields, ("commands", "feedback")):
        data = np.asarray(tab[key][:keep].to_pylist(), dtype=float)[:, indices[key]]
        if not np.isfinite(data).all():
            raise ValueError(f"{key} 含无效值")
        trial[filekey] = filekey + ".csv"
        write_csv(out / trial[filekey], ["t_s", *JOINTS, *OPENINGS], np.column_stack((t, data)))
    alignment_path = root / "ALIGNMENT.json"
    provenance = {
        "directory": str(root),
        "session": session["session_id"],
        "episode": episode,
        "frames": keep,
        "available_frames": len(full_t),
        "duration_s": float(t[-1]),
        "clock": config.get("clock"),
        "timestamp_basis": "frame_index/fps (verified against stored timestamps)"
        if grid_clock
        else "recorded timestamps",
        "source_sha256": sources,
        "alignment": json.loads(alignment_path.read_text()) if alignment_path.exists() else None,
    }
    return dict(DEFAULT, poses=None, trials=[trial], recording=provenance)
