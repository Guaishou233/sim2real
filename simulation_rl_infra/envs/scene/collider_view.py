"""Collider display controls for a running Kit viewport."""

from contextlib import ExitStack, contextmanager


class PhysxColliderViewportControl:
    """Share the display mode with Kit's Physics > Colliders menu."""

    def __init__(self, sensors) -> None:
        import carb.settings
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        extension = "omni.physx.ui"
        if not manager.is_extension_enabled(extension):
            manager.set_extension_enabled_immediate(extension, True)
        if not manager.is_extension_enabled(extension):
            raise RuntimeError(f"无法加载 {extension}，视口碰撞体显示不可用")

        from omni.kit.viewport.menubar.core import ViewportButtonItem
        from omni.physx.bindings._physx import SETTING_DISPLAY_COLLIDERS

        self._settings = carb.settings.get_settings()
        self._setting = SETTING_DISPLAY_COLLIDERS
        # IsaacRtxRenderer owns one Replicator Hydra texture per tiled camera.
        self._textures = []
        for sensor in sensors:
            product = getattr(getattr(sensor, "_render_data", None), "render_product", None)
            texture = getattr(product, "hydra_texture", None)
            if texture is not None:
                self._textures.append(texture)
        self._paused = []
        self._capturing = False
        self._internal_change = False
        self.button = ViewportButtonItem(text="Colliders", name="Colliders", onclick_fn=self.toggle)
        self._subscription = omni.kit.app.SettingChangeSubscription(self._setting, self._sync)
        self._sync()

    def _sync(self, *_args) -> None:
        if self._internal_change:
            return
        self._mode = self._settings.get_as_int(self._setting)
        self.button.checked = self._mode == 2
        if self._capturing:
            self._write_native_mode(0)
        elif self._mode:
            for texture in self._textures:
                if texture.get_updates_enabled():
                    texture.set_updates_enabled(False)
                    self._paused.append(texture)
        else:
            self._resume_sensors()

    def _resume_sensors(self) -> None:
        for texture in self._paused:
            texture.set_updates_enabled(True)
        self._paused.clear()

    def _write_native_mode(self, mode):
        self._internal_change = True
        try:
            self._settings.set_int(self._setting, mode)
        finally:
            self._internal_change = False

    def toggle(self) -> None:
        # Kit uses 0 = None, 1 = Selected, 2 = All.
        mode = 0 if self._mode == 2 else 2
        if self._capturing:
            self._mode = mode
            self.button.checked = mode == 2
        else:
            self._settings.set_int(self._setting, mode)

    @contextmanager
    def camera_capture(self):
        """Keep PhysX's scene-wide debug lines out of policy RGB and its render history."""
        if not self._textures:
            yield
            return

        with ExitStack() as restore:
            self._capturing = True
            try:
                if self._mode:
                    from omni.kit.viewport.window import get_viewport_window_instances

                    for window in get_viewport_window_instances():
                        viewport = window.viewport_api
                        if viewport.updates_enabled:
                            viewport.updates_enabled = False
                            restore.callback(setattr, viewport, "updates_enabled", True)
                    self._write_native_mode(0)
                    self._resume_sensors()
                yield
            finally:
                self._capturing = False
                if self._mode:
                    self._write_native_mode(self._mode)
                    self._sync()

    def close(self) -> None:
        self._subscription = None
        self._resume_sensors()
        self.button.destroy()
