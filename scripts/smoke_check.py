#!/usr/bin/env python3
"""无仿真冒烟：协议 / 资产适配 / Gym 注册 / RLinf 扩展表 / 物理门禁 / Action 桥。

说明：完整 Gym 注册需要 Isaac/pxr；无 Sim 时仍校验协议与门禁，并跳过 gym.spec。
可用：source ~/.venvs/lab3/bin/activate && python scripts/smoke_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    # 避免 policy/__init__ 拉取 scripted_demo → objects → pxr
    from simulation_rl_infra.policy.action_bridge import ActionChunkBridge, BIMANUAL_JOINT_ACTION_DIM
    from simulation_rl_infra.policy.adapter import DummyPolicy, ReservedVLAPolicyAdapter
    from simulation_rl_infra.protocol import ACTION_DIM, ActionChunk
    from simulation_rl_infra.robots import DEFAULT_PRIMARY_ROBOT, get_robot_asset, list_robot_assets
    from simulation_rl_infra.rlinf import register
    from simulation_rl_infra.eval import assert_physics_ok, evaluate_physics, evaluate_random_baseline
    from simulation_rl_infra.tasks.registry import TASK_ENV_IDS

    chunk = ActionChunk.zeros(4)
    assert chunk.actions.shape == (4, ACTION_DIM)

    policy = DummyPolicy(chunk_size=2, noise=0.01)
    out = policy.predict(images={}, proprioception=[0.0] * 10, instruction="test")
    assert out.chunk_size == 2

    vla = ReservedVLAPolicyAdapter()
    try:
        vla.predict({}, [], "pick")
        raise AssertionError("VLA reserved should raise")
    except RuntimeError:
        pass

    bridge = ActionChunkBridge(primary_side="left")
    sample = ActionChunk(actions=[0.1, -0.05, 0.02, 0.0, 0.1, -0.1, -1.0])
    joint = bridge.to_joint_position_action(sample)
    assert joint.shape == (BIMANUAL_JOINT_ACTION_DIM,)
    back = bridge.from_joint_position_action(joint)
    assert back.actions.shape == (1, ACTION_DIM)
    assert abs(float(back.actions[0, 0]) - 0.1) < 1e-5
    assert float(back.actions[0, -1]) < 0.0
    print(f"[ok] action bridge dim={BIMANUAL_JOINT_ACTION_DIM}")

    ok, reasons = evaluate_physics(precontact_moves=0, airborne_frames=0, max_obj_step=0.01)
    assert ok and not reasons
    bad = SimpleNamespace(
        precontact_moves=99,
        airborne_frames=3,
        max_obj_step=0.2,
        physics_ok=False,
    )
    try:
        assert_physics_ok(bad, hard_fail=True)
        raise AssertionError("physics gate should hard-fail")
    except AssertionError as e:
        assert "physics gate failed" in str(e)
        print(f"[ok] physics gate hard-fail: {e}")

    assets = list_robot_assets()
    assert "openarm_uni" in assets and "piper_uni" in assets
    primary = get_robot_asset(DEFAULT_PRIMARY_ROBOT)
    assert primary.brand == "openarm"
    print(f"[ok] robots: {assets}")

    gym_ok = False
    try:
        import simulation_rl_infra

        simulation_rl_infra.register_tasks()
        import gymnasium as gym

        for key, env_id in TASK_ENV_IDS.items():
            spec = gym.spec(env_id)
            assert spec is not None, env_id
            print(f"[ok] gym env registered: {key} -> {env_id}")
        gym_ok = True
    except Exception as e:
        print(f"[skip] gym register (needs Isaac/pxr): {e}")

    registry = register()
    print(f"[ok] rlinf registry size={len(registry)}")
    assert "SimRL-Infra-PickPlace-Piper-v0" in registry

    from simulation_rl_infra.tasks.nut_thread.forge_cfg import NutThreadMigrationSpec

    plan = NutThreadMigrationSpec(target_robot_asset_id="openarm_uni")

    for task in ("pick_place", "bimanual_box", "soft_lift", "nut_thread"):
        summary = evaluate_random_baseline(task, num_episodes=5, seed=0)
        print(f"[ok] metrics stub {task}: success_rate={summary['success_rate']:.2f}")

    report = {
        "robots": assets,
        "tasks": TASK_ENV_IDS,
        "rlinf_envs": list(registry.keys()),
        "primary_robot": primary.to_dict(),
        "nut_thread_migration": plan.checklist,
        "physics_gate": {"max_precontact_moves": 8, "max_airborne_frames": 0, "max_obj_step": 0.055},
        "action_bridge_dim": BIMANUAL_JOINT_ACTION_DIM,
        "gym_registered": gym_ok,
    }
    out_path = ROOT / "outputs" / "smoke_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
