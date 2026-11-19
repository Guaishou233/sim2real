"""Kit panel for the rigid collision geometry of the active Newton model."""

import math

import numpy as np
import omni.timeline
import omni.ui as ui
from omni.kit.viewport.menubar.core import ViewportButtonItem
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf


class NewtonColliderViewportControl:
    """Render the Newton viewer's collision pass alongside the Kit viewport."""

    _SIZE = (800, 450)
    _CALLBACK = "simrl.newton.colliders"

    def __init__(self, sim):
        self._sim = sim
        self._viewer = None
        self._window = None
        self._rgb = None
        self._rgba = None
        self._image = None
        self.button = ViewportButtonItem(text="Colliders", name="Colliders", onclick_fn=self.toggle)

    def toggle(self):
        if self._window is not None:
            self._window.visible = not self._window.visible
            return
        from newton.viewer import ViewerGL

        width, height = self._SIZE
        self._viewer = ViewerGL(width=width, height=height, headless=True)
        try:
            self._viewer.set_model(self._sim.physics_manager.get_model())
            # Replicated bodies already carry the env origins visible in Kit.
            self._viewer.set_world_offsets((0.0, 0.0, 0.0))
            self._viewer.show_visual = False
            self._viewer.show_collision = True
            self._viewer.show_static = False
            self._image = ui.ByteImageProvider()
            self._rgba = np.full((height, width, 4), 255, dtype=np.uint8)
            self._window = ui.Window("Newton Colliders", width=width, height=height + 24)
            with self._window.frame:
                ui.ImageWithProvider(self._image, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
            self._window.set_visibility_changed_fn(self._set_visible)
            self._set_visible(True)
        except Exception:
            self._release_panel()
            raise

    def _set_visible(self, visible):
        self.button.checked = visible
        if visible:
            self._render()
            self._sim.add_render_callback(self._CALLBACK, self._render)
        else:
            self._sim.remove_render_callback(self._CALLBACK)

    def _render(self, _event=None):
        from pyglet.math import Vec3

        viewport = get_active_viewport()
        if viewport is None:
            return
        camera = viewport.transform
        eye = camera.ExtractTranslation()
        self._viewer.camera.pos = Vec3(*eye)
        self._viewer.camera.look_at(camera.Transform(Gf.Vec3d(0, 0, -1)))
        focal_scale = abs(viewport.projection[1][1])
        if focal_scale:
            self._viewer.camera.fov = math.degrees(2 * math.atan(1 / focal_scale))
        self._viewer.begin_frame(omni.timeline.get_timeline_interface().get_current_time())
        self._viewer.log_state(self._sim.physics_manager.get_state_0())
        self._viewer.end_frame()
        self._rgb = self._viewer.get_frame(self._rgb)
        self._rgba[..., :3] = self._rgb.numpy()
        self._image.set_data_array(self._rgba.reshape(-1), self._SIZE, strict=True)

    def _release_panel(self):
        self._set_visible(False)
        if self._window is not None:
            self._window.set_visibility_changed_fn(None)
            self._window.destroy()
            self._window = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        self._rgb = self._rgba = self._image = None

    def close(self):
        self._release_panel()
        self.button.destroy()
