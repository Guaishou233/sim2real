"""Isaac Lab bootstrap for RLinf simulator processes."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path


def ensure_isaaclab_core() -> None:
    """Repair a namespace-only root while preserving already imported submodules.

    In spawned workers, editable/Kit namespace paths can resolve ``isaaclab.app``
    while skipping core ``__init__.py``. KitLauncher requires the core path
    sanitization helper after creating SimulationApp. Execute the initializer
    belonging to the installed app package before starting Kit.
    """
    core = importlib.import_module("isaaclab")
    if callable(getattr(core, "_deprioritize_prebundle_paths", None)):
        return
    app = importlib.util.find_spec("isaaclab.app")
    if app is None or not app.origin:
        raise ImportError("Cannot locate the installed isaaclab.app package")
    initializer = Path(app.origin).parents[1] / "__init__.py"
    if not initializer.is_file():
        raise ImportError(f"Isaac Lab core initializer missing: {initializer}")
    spec = importlib.util.spec_from_file_location("isaaclab", initializer)
    replacement = importlib.util.module_from_spec(spec)
    sys.modules["isaaclab"] = replacement
    try:
        spec.loader.exec_module(replacement)
    except BaseException:
        sys.modules["isaaclab"] = core
        raise
    if not callable(getattr(replacement, "_deprioritize_prebundle_paths", None)):
        raise ImportError(f"Installed Isaac Lab is incompatible with KitLauncher: {initializer}")
