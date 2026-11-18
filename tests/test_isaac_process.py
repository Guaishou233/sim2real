"""Spawned-worker namespace repair must retain the installed app package."""
import importlib
import sys
from types import ModuleType

from simulation_rl_infra.rlinf.isaac_process import ensure_isaaclab_core


def test_namespace_root_executes_installed_core_and_preserves_app(monkeypatch):
    original = importlib.import_module("isaaclab")
    app = importlib.import_module("isaaclab.app")
    namespace = ModuleType("isaaclab")
    namespace.__path__ = list(original.__path__)
    monkeypatch.setitem(sys.modules, "isaaclab", namespace)
    ensure_isaaclab_core()
    assert callable(sys.modules["isaaclab"]._deprioritize_prebundle_paths)
    assert sys.modules["isaaclab.app"] is app
    repaired = sys.modules["isaaclab"]
    ensure_isaaclab_core()
    assert sys.modules["isaaclab"] is repaired
