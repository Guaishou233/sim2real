"""Offline checks for the paired ATOM collection contract."""

import json

import numpy as np
import pytest

from simulation_rl_infra.data.atom_v3.export import commands, rollout
from simulation_rl_infra.data.atom_v3.layout import catalogue, digest, dump, propose
from simulation_rl_infra.data.atom_v3.validate import check_edits


@pytest.fixture
def family():
    g = {"ids": ["A", "B", "C", "D"], "yaw": 0.2, "background": [[-0.5, 0.51, 0.7], [-0.27, 0.45, -0.6]]}
    rng = np.random.default_rng(42)
    rows = [propose(g, 0, rng)]
    for i in range(1, 5):
        rows.append(propose(g, i, rng, rows[0], rows[1:]))
    return json.loads(json.dumps(rows, default=lambda a: a.tolist()))


def test_family_edits(family):
    delta = np.asarray(check_edits(family))
    np.testing.assert_array_equal(delta > 0, [[0, 0], [1, 0], [0, 1], [1, 0], [0, 1]])
    assert [r["ids"][0] for r in family] == ["A", "A", "A", "B", "A"]
    assert [r["bin"] for r in family] == ["WhiteBin"] * 4 + ["BlueBin"]
    assert all(r["poses"][1:] == family[0]["poses"][1:] for r in family)


@pytest.mark.parametrize("bad", ["yaw", "background", "bin", "pick", "identity"])
def test_illegal_edits_are_rejected(family, bad):
    if bad == "yaw":
        family[1]["poses"][0][-1] += 0.1
    elif bad == "background":
        family[2]["poses"][2][0] += 0.1
    elif bad == "bin":
        family[4]["bin"] = family[0]["bin"]
    elif bad == "pick":
        family[4]["poses"][0][1] += 0.01
    else:
        family[3]["ids"][0] = "A"
    with pytest.raises(ValueError):
        check_edits(family)


def test_v3_identity_and_hash(tmp_path):
    texture = tmp_path / "front.png"
    texture.write_bytes(b"test texture")
    face = {"path": texture.name, "sha256": digest(texture), "size": [600, 300]}
    dump(
        tmp_path / "index.json",
        {"count": 1, "models": {"cn_test": {"name_zh": "药盒", "faces": {"front": face}}}},
    )
    dump(
        tmp_path / "primary.json",
        {"textures": [{"id": "cn_test", "texture": texture.name, "texture_sha256": face["sha256"]}]},
    )
    row = catalogue(tmp_path)["cn_test"]
    assert row["name_zh"] == "药盒" and len(row["size_m"]) == 3
    texture.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid V3 texture"):
        catalogue(tmp_path)


def test_reference_clock_quaternion_and_contact_order():
    names = ["a", "b"]
    actions = np.zeros((9, 16), np.float32)
    actions[:4, 7] = 100.0
    raw = {
        "actions": actions,
        "joint_names": ["b", "a", "fixed"],
        "controls": np.arange(9 * 3 * 3, dtype=np.float32).reshape(9, 3, 3),
        "filters": ["/World/env/Geometry/index", "/World/env/Geometry/thumb"],
        "poses": np.zeros((2, 3, 7)),
        "joints": np.array([[2, 1, 0], [3, 4, 0]]),
        "phases": np.arange(9),
        "forces": np.arange(12).reshape(2, 2, 3),
    }
    raw["poses"][:, :, 6] = 1.0
    ctrl, ids = commands(raw, names)
    state = rollout(raw, names, ids, ["/World/Robot/Geometry/thumb", "/World/Robot/Geometry/index"])
    np.testing.assert_array_equal(ctrl["position_targets_rad"][0], [1, 0])
    np.testing.assert_array_equal(ctrl["left_raw_command"][0], [178, 60, 220, 210, 0, 0])
    np.testing.assert_array_equal(ctrl["left_raw_command"][-1], [93, 40, 115, 105, 0, 0])
    np.testing.assert_array_equal(state["time_s"], ctrl["state_time_s"][3::4])
    np.testing.assert_array_equal(state["box_quaternion_wxyz"][0], [1.0, 0, 0, 0])
    np.testing.assert_array_equal(state["phase"], [3, 7])
    np.testing.assert_array_equal(state["joint_positions_rad"], [[1, 2], [4, 3]])
    np.testing.assert_array_equal(state["contact_forces_N"], raw["forces"][:, ::-1])
