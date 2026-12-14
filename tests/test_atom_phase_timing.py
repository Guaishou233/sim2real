from types import SimpleNamespace

import pytest

from simulation_rl_infra.envs import atom_medicine_env
from simulation_rl_infra.envs.atom_medicine_env import AtomMedicineEnv
from simulation_rl_infra.envs.lemo_reach_env import TabletopReachEnv


@pytest.mark.parametrize("success", [True, False])
def test_phase_timing_uses_executed_steps_and_includes_interstep_capture(monkeypatch, capsys, success):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(atom_medicine_env, "monotonic", lambda: clock.now)
    env = object.__new__(AtomMedicineEnv)
    env.dt, env.episode = .025, 1
    env.phases = [("transfer", None)] * 2 + [("verify_place", None)] * (3 if success else 1)

    def reset(self, *args, **kwargs):
        self.tick = 0
        clock.now += 60.  # FK, IK, workspace sampling and settling
        return {}, {}

    def step(self, action):
        self.tick += 1
        clock.now += .5
        terminal = self.tick == 3
        return {}, float(terminal and success), terminal and success, terminal and not success, {}

    monkeypatch.setattr(TabletopReachEnv, "reset", reset)
    monkeypatch.setattr(TabletopReachEnv, "step", step)
    env.reset()
    clock.now += 30.  # initial RGB and target mask
    env.step(None)
    clock.now += 1.5  # capture after the first transfer step
    env.step(None)
    assert env.phase_timing()["phases"][0]["wall_seconds"] == 2.5
    clock.now += 2.  # capture after the last transfer step, before verify_place
    env.step(None)
    clock.now += 30.  # terminal RGB, compression and manifest writing
    times = env.phase_timing()
    assert times["source"] == "runtime"
    assert times["physics_steps"] == 3
    assert times["simulation_seconds"] == pytest.approx(.075)
    assert times["wall_seconds"] == 5.
    assert times["phases"] == [
        {"phase": "transfer", "start_step": 0, "end_step": 2, "physics_steps": 2,
         "simulation_seconds": .05, "wall_seconds": 4.5},
        {"phase": "verify_place", "start_step": 2, "end_step": 3, "physics_steps": 1,
         "simulation_seconds": .025, "wall_seconds": .5},
    ]
    output = capsys.readouterr().out
    assert output.count("阶段 transfer") == output.count("阶段 verify_place") == output.count("抓放合计") == 1
    env.reset()
    assert env.phase_timing() == {
        "source": "runtime", "physics_steps": 0, "simulation_seconds": 0., "wall_seconds": 0., "phases": [],
    }
