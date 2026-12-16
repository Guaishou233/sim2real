"""实拍标定按 LEMO 与工位生效，保留其他臂型、仓库和生成点。"""

import pytest
from pxr import Sdf

from simulation_rl_infra.envs.scene import catalog, resolve_task_scene
from simulation_rl_infra.paths import assets_dir


LAB = assets_dir() / "Sences" / "VideoLabAZ1.usda"
WAREHOUSE = assets_dir() / "Sences" / "ConveyorBeltAZ1.usda"


def test_videolab_lemo_spacing_in_trial_and_original_scene(tmp_path):
    path = tmp_path / "trial.usda"
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(LAB)]
    layer.defaultPrim = "World"
    layer.Save()
    for scene in (LAB, path):
        spec = resolve_task_scene("box_flip", usd_path=scene)
        assert spec.robot_spawn.arm_spacing == pytest.approx(0.552)
        assert spec.robot_spawn.base_pos == pytest.approx(
            catalog.robot_spawn_point_pose(scene, "/World/robopoint")[0]
        )


def test_spacing_preserves_other_scenes_and_assets(tmp_path):
    assert resolve_task_scene("box_flip", usd_path=WAREHOUSE).robot_spawn.arm_spacing == 0.5
    piper = resolve_task_scene("box_flip", usd_path=LAB, robot_asset_id="piper_bi")
    assert piper.robot_spawn.arm_spacing == 0.5
    different = tmp_path / LAB.name
    Sdf.Layer.CreateNew(str(different)).Save()
    block = catalog.load_task_config("box_flip")["robot"]
    assert catalog._scene_arm_spacing(block, "lemo_bi", different) == 0.5


def test_nested_override_precedence_and_invalid_spacing(monkeypatch, tmp_path):
    path = tmp_path / "trial.usda"
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(LAB)]
    layer.defaultPrim = "World"
    layer.Save()
    raw = catalog.load_task_config("box_flip")
    entries = raw["robot"]["arm_spacing_by_scene"]["lemo_bi"]
    monkeypatch.setattr(catalog, "load_task_config", lambda *args: raw)
    entries[str(path)] = 0.54
    assert resolve_task_scene("box_flip", usd_path=path).robot_spawn.arm_spacing == 0.54
    entries[str(path)] = -1
    with pytest.raises(ValueError, match="arm_spacing"):
        resolve_task_scene("box_flip", usd_path=path)
