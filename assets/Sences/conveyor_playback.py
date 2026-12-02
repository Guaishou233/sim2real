"""Drive the physical belt supports when ConveyorBelt.usd is played in Isaac Sim."""

from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
from omni.behavior.scripting.core import BehaviorScript
from pxr import Sdf, Usd

from simulation_rl_infra.envs.scene.conveyor import ConveyorModel, prepare_conveyors


class ConveyorPlayback(BehaviorScript):
    def on_init(self):
        self._callbacks = []
        self._layer = Sdf.Layer.CreateAnonymous("conveyor_playback.usda")
        self.stage.GetSessionLayer().subLayerPaths.insert(0, self._layer.identifier)
        try:
            with Usd.EditContext(self.stage, self._layer):
                surfaces = prepare_conveyors(self.stage, str(self.stage.GetDefaultPrim().GetPath()))
            self._conveyors = ConveyorModel(surfaces)
            self._callbacks.append(SimulationManager.register_callback(self._bind, SimulationEvent.SIMULATION_SETUP))
            self._callbacks.append(SimulationManager.register_callback(self._drive, SimulationEvent.PHYSICS_PRE_STEP))
        except Exception:
            self.on_destroy()
            raise

    def _bind(self, event):
        self._conveyors.bind_physx(SimulationManager.get_physics_simulation_view())

    def _drive(self, dt, context):
        self._conveyors.drive_step()

    def on_destroy(self):
        for callback in self._callbacks:
            SimulationManager.deregister_callback(callback)
        self._callbacks.clear()
        layers = self.stage.GetSessionLayer().subLayerPaths
        if self._layer.identifier in layers:
            layers.remove(self._layer.identifier)
