#!/usr/bin/env python3
"""将 outputs/demos/full 下成功 scripted JSON 转为 Robomimic HDF5。

结构：
  data/demo_N/actions, obs/policy, rewards, dones
  mask/train, mask/valid
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


def _load_episodes(demo_dir: Path, task: str, robot: str) -> list[dict]:
    pattern = f"scripted_{task}_{robot}_*.json"
    eps: list[dict] = []
    for path in sorted(demo_dir.glob(pattern)):
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics = data.get("metrics", {})
        if not metrics.get("success", False):
            continue
        if metrics.get("physics_ok") is False:
            continue
        steps = data.get("steps") or []
        if len(steps) < 2:
            continue
        if not isinstance(steps[0].get("observation"), dict) or "policy" not in steps[0]["observation"]:
            continue
        eps.append(data)
    return eps


def _write_hdf5(episodes: list[dict], out_path: Path, env_id: str, valid_ratio: float) -> dict:
    if not episodes:
        raise ValueError("no valid episodes to write")

    act_dim = None
    pol_dim = None
    for ep in episodes:
        for st in ep["steps"]:
            a = np.asarray(st["action"], dtype=np.float32).reshape(-1)
            p = np.asarray(st["observation"]["policy"], dtype=np.float32).reshape(-1)
            if act_dim is None:
                act_dim = int(a.size)
                pol_dim = int(p.size)
            if int(a.size) != act_dim:
                raise ValueError(f"action dim mismatch {a.size} vs {act_dim}")
            if int(p.size) != pol_dim:
                raise ValueError(f"policy dim mismatch {p.size} vs {pol_dim}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(episodes)
    n_valid = max(1, int(round(n * valid_ratio))) if n > 1 else 0
    valid_idx = set(range(n - n_valid, n)) if n_valid else set()

    train_keys: list[bytes] = []
    valid_keys: list[bytes] = []

    with h5py.File(out_path, "w") as f:
        data_grp = f.create_group("data")
        data_grp.attrs["total"] = n
        data_grp.attrs["env_args"] = json.dumps({"env_name": env_id, "type": 2})

        for i, ep in enumerate(episodes):
            steps = ep["steps"]
            actions = np.stack([np.asarray(s["action"], dtype=np.float32).reshape(-1) for s in steps])
            policy = np.stack(
                [np.asarray(s["observation"]["policy"], dtype=np.float32).reshape(-1) for s in steps]
            )
            rewards = np.asarray([float(s.get("reward", 0.0)) for s in steps], dtype=np.float32)
            dones = np.asarray([1.0 if s.get("done") else 0.0 for s in steps], dtype=np.float32)
            dones[-1] = 1.0

            key = f"demo_{i}"
            g = data_grp.create_group(key)
            g.create_dataset("actions", data=actions)
            g.create_dataset("rewards", data=rewards)
            g.create_dataset("dones", data=dones)
            obs = g.create_group("obs")
            obs.create_dataset("policy", data=policy)
            g.attrs["num_samples"] = int(actions.shape[0])

            bkey = key.encode("utf-8")
            if i in valid_idx:
                valid_keys.append(bkey)
            else:
                train_keys.append(bkey)

        if not train_keys and valid_keys:
            train_keys.append(valid_keys.pop())

        mask = f.create_group("mask")
        mask.create_dataset("train", data=np.array(train_keys, dtype="S"))
        if valid_keys:
            mask.create_dataset("valid", data=np.array(valid_keys, dtype="S"))
        else:
            mask.create_dataset("valid", data=np.array(train_keys[:1], dtype="S"))

    return {
        "path": str(out_path),
        "num_episodes": n,
        "train": len(train_keys),
        "valid": len(valid_keys) or 1,
        "action_dim": act_dim,
        "policy_dim": pol_dim,
        "env_id": env_id,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo_dir", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--robot", type=str, default="")
    parser.add_argument("--valid_ratio", type=float, default=0.1)
    parser.add_argument("--all", action="store_true", help="转换八组合全部")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    demo_dir = Path(args.demo_dir) if args.demo_dir else root / "outputs" / "demos" / "full"
    out_root = Path(args.out_dir) if args.out_dir else root / "outputs" / "robomimic"

    from simulation_rl_infra.tasks.registry import resolve_env_id

    combos: list[tuple[str, str]] = []
    if args.all:
        for task in ("pick_place", "bimanual_box", "soft_lift", "nut_thread"):
            for robot in ("openarm", "piper"):
                combos.append((task, robot))
    else:
        if not args.task or not args.robot:
            raise SystemExit("需要 --task/--robot，或传 --all")
        combos.append((args.task, args.robot))

    reports = []
    for task, robot in combos:
        eps = _load_episodes(demo_dir, task, robot)
        if not eps:
            print(f"[skip] {task}/{robot}: no usable full demos in {demo_dir}")
            continue
        env_id = resolve_env_id(task, robot)
        out_path = out_root / f"{task}_{robot}" / "dataset.hdf5"
        info = _write_hdf5(eps, out_path, env_id, args.valid_ratio)
        info["task"] = task
        info["robot"] = robot
        print(f"[ok] {info}")
        reports.append(info)

    report_path = out_root / "convert_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # merge by task_robot，避免单组合覆盖整份报告（A11）
    merged: dict[str, dict] = {}
    if report_path.is_file():
        try:
            prev = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(prev, list):
                for item in prev:
                    key = f"{item.get('task','')}_{item.get('robot','')}"
                    if key.strip("_"):
                        merged[key] = item
                    elif "path" in item:
                        # 旧格式无 task/robot：用路径推断
                        p = str(item["path"])
                        for t in ("pick_place", "bimanual_box", "soft_lift", "nut_thread"):
                            for r in ("openarm", "piper"):
                                if f"{t}_{r}" in p:
                                    item = {**item, "task": t, "robot": r}
                                    merged[f"{t}_{r}"] = item
        except Exception as exc:
            print(f"[warn] convert_report merge skip old: {exc}")
    for info in reports:
        merged[f"{info['task']}_{info['robot']}"] = info
    out_list = list(merged.values())
    report_path.write_text(json.dumps(out_list, indent=2), encoding="utf-8")
    print(f"[ok] wrote {report_path} n={len(out_list)}")
    return 0 if reports else 1


if __name__ == "__main__":
    raise SystemExit(main())
