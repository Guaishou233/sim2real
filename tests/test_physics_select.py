"""物理后端和解析器组合。不启动 Isaac。"""

from __future__ import annotations

import pytest

from simulation_rl_infra.physics_select import (
    apply_physics_from_environ,
    describe_physics_choice,
    ensure_orphan_fixed_articulations,
    physics_choice_from_cfg,
    repair_kamino_singular_bodies,
    resolve_physics_selection,
)


def test_supported_pairs() -> None:
    assert resolve_physics_selection("physx", "physx") == "physx"
    assert resolve_physics_selection("Newton", "Newton") == "newton"
    assert resolve_physics_selection("newton", "mujoco_warp") == "newton_mjwarp"
    assert resolve_physics_selection("newton", "mjwarp") == "newton_mjwarp"


def test_rejected_pairs() -> None:
    with pytest.raises(ValueError):
        resolve_physics_selection("physx", "newton")
    with pytest.raises(ValueError):
        resolve_physics_selection("newton", "physx")
    with pytest.raises(ValueError):
        resolve_physics_selection("ovphysx", "physx")


class _Sim:
    def __init__(self) -> None:
        self.physics = "task-physx"


class _Cfg:
    def __init__(self) -> None:
        self.sim = _Sim()


def test_environ_defaults_keep_task_physx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIMRL_PHYSICS_BACKEND", raising=False)
    monkeypatch.delenv("SIMRL_PHYSICS_PARSER", raising=False)
    cfg = _Cfg()
    assert apply_physics_from_environ(cfg) == "physx"
    assert cfg.sim.physics == "task-physx"


def test_environ_rejects_mismatched_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIMRL_PHYSICS_BACKEND", "newton")
    monkeypatch.setenv("SIMRL_PHYSICS_PARSER", "physx")
    with pytest.raises(ValueError):
        apply_physics_from_environ(_Cfg())


def test_kamino_repair_keeps_static_bodies_and_fixes_fixed_frames() -> None:
    pytest.importorskip("newton")
    import warp as wp
    from newton import ModelBuilder

    inertia = wp.mat33(0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.02)
    builder = ModelBuilder()
    static = builder.add_body(mass=0.0, label="table")
    link = builder.add_body(mass=1.0, inertia=inertia, label="link7")
    frame = builder.add_body(mass=0.0, label="ee_tcp")
    builder.add_joint_fixed(-1, static)
    builder.add_joint_fixed(link, frame)
    link_mass = builder.body_mass[link]

    repaired = repair_kamino_singular_bodies(builder)

    assert repaired == 1
    assert builder.body_mass[static] == 0.0
    assert builder.body_mass[link] == link_mass
    assert builder.body_mass[frame] > 0.0
    assert repair_kamino_singular_bodies(builder) == 0


def test_orphan_fixed_joint_becomes_articulation() -> None:
    pytest.importorskip("newton")
    import warp as wp
    from newton import ModelBuilder

    inertia = wp.mat33(1.0e-4, 0.0, 0.0, 0.0, 1.0e-4, 0.0, 0.0, 0.0, 1.0e-4)
    builder = ModelBuilder()
    bolt = builder.add_link(mass=0.05, inertia=inertia, label="/World/envs/env_0/Bolt/factory_bolt_loose")
    builder.add_joint_fixed(-1, bolt, label="/World/envs/env_0/Bolt/root_joint")
    assert builder.articulation_label == []

    created = ensure_orphan_fixed_articulations(builder)

    assert created == 1
    assert builder.articulation_label == ["/World/envs/env_0/Bolt/root_joint"]
    assert ensure_orphan_fixed_articulations(builder) == 0


def test_newton_replication_and_deformable_detection() -> None:
    from simulation_rl_infra.physics_select import (
        enable_newton_scene_replication,
        scene_has_volume_deformable,
    )

    class _Spawn:
        def __init__(self, deformable: bool) -> None:
            self.volume_deformable_props = [object()] if deformable else None

    class _Scene:
        def __init__(self) -> None:
            self.replicate_physics = False
            self.object = type("Asset", (), {"spawn": _Spawn(True)})()
            self.robot = type("Asset", (), {"spawn": _Spawn(False)})()

    class _Cfg:
        def __init__(self) -> None:
            self.scene = _Scene()

    cfg = _Cfg()
    assert scene_has_volume_deformable(cfg) is True
    assert enable_newton_scene_replication(cfg) is True
    assert cfg.scene.replicate_physics is True
    assert enable_newton_scene_replication(cfg) is False


def test_cfg_defaults_and_overrides() -> None:
    assert physics_choice_from_cfg(object()) == ("physx", "physx")
    chosen = physics_choice_from_cfg({"physics_backend": "newton", "physics_parser": "newton"})
    assert chosen == ("newton", "newton")
    nested = {"init_params": {"physics_backend": "newton", "physics_parser": "mujoco_warp"}}
    assert physics_choice_from_cfg(nested) == ("newton", "mujoco_warp")
    assert "selection=newton" in describe_physics_choice(
        {"physics_backend": "newton", "physics_parser": "newton"}
    )
<<<<<<< HEAD


def test_task_backend_reaches_teleop_scripted_and_rl(tmp_path, monkeypatch):
    import yaml
    from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
    from simulation_rl_infra.envs.scene import catalog
    from simulation_rl_infra.envs.usd_task_env import task_cfg_from_rl
    from simulation_rl_infra.tasks.box_flip.env_cfg import BoxFlipEnvCfg

    raw = catalog.load_task_config("box_flip")
    raw["physics"].update(backend="newton", parser="newton")
    (tmp_path / "box_flip_piper.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(catalog, "TASK_CONFIG_DIR", tmp_path)
    for cfg in (build_teleop_cfg("box_flip"), build_scripted_cfg("box_flip"), task_cfg_from_rl(BoxFlipEnvCfg())):
        assert (cfg.physics_backend, cfg.physics_parser) == ("newton", "newton")
=======
>>>>>>> 575071c (修复openarm的urdf补上夹爪的质量和惯量。多后端接通rsl库)
