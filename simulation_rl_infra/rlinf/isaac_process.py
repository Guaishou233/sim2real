"""Isaac Lab bootstrap and optional physics UI for RLinf simulator processes."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path


def enable_physx_debug_ui() -> None:
    """Enable collider menus and Window > Physics > Debug after Kit starts.

    Isaac Lab's minimal experience loads the solver without its authoring UI.
    Load only the UI extension for a visible PhysX run; leave collider display
    settings and physical properties under the user's control.
    """
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    extension = "omni.physx.ui"
    if not manager.is_extension_enabled(extension):
        manager.set_extension_enabled_immediate(extension, True)
    if not manager.is_extension_enabled(extension):
        raise RuntimeError(f"无法加载 {extension}，训练视口的碰撞菜单和物理调试面板不可用")
    print(
        "[simrl] PhysX 调试界面已启用：眼睛菜单 > Show By Type > Physics > Colliders；"
        "物理面板：Window > Physics > Debug",
        flush=True,
    )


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
