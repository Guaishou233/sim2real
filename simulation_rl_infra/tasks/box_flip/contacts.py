"""Filtered PhysX forces for rigid parcels and geometric support for bending shells."""
import torch


def _normal_forces(view, dt):
    import warp as wp

    forces = view.get_normal_contact_force_matrix(dt)
    return wp.to_torch(forces) if isinstance(forces, wp.array) else forces


class BoxContacts:
    def __init__(self, env, landing_paths):
        from pxr import UsdPhysics

        self.runtime = runtime = env.runtime
        self.dt = runtime.sim.get_physics_dt()
        self.views = []
        self.surfaces = {}
        self.backing_views = {}
        self.num_envs = env.num_envs
        for index, root in enumerate(runtime.env_roots):
            links = [path for robot in runtime.robots.values() for path in robot.root_view.link_paths[index]]
            belts = [path for s in runtime.conveyor_surfaces if s.proxy_path.startswith(root + "/")
                     for path in (s.proxy_path, s.roller_path) if path]
            landing = [root + "/" + p for p in landing_paths]
            for path in landing:
                prim = runtime.sim.stage.GetPrimAtPath(path)
                if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
                    raise ValueError(f"landing surface must be a USD collider: {path}")
            filters = links + belts + landing
            def force_view(path):
                view = runtime.physics_sim_view.create_rigid_contact_view(path, filters)
                if view.sensor_count < 1 or view.filter_count != len(filters):
                    raise RuntimeError(f"incomplete PhysX contact view for {path}")
                return view, len(links), len(links) + len(belts)

            for suffix, box in zip(env.box_suffixes, env.env_box_paths[index], strict=True):
                if suffix in runtime.deformable_suffixes:
                    from .surface_contacts import SurfaceContacts

                    surface = SurfaceContacts(runtime, suffix, index, links, belts, landing)
                    slot = len(self.views)
                    self.surfaces[slot] = surface
                    supports = getattr(runtime, "parcel_supports", {}).get(suffix, ())
                    self.backing_views[slot] = [force_view(root + s) for s in supports]
                    self.views.append(None)
                    continue
                self.views.append(force_view(box))

    def link_normal_forces(self, box_index):
        """Normal force per robot link, or None when the solver exposes no pair forces."""
        rigid = self.views[box_index]
        if rigid is None:
            return None
        view, end_links, _ = rigid
        return _normal_forces(view, self.dt)[:, :end_links].norm(dim=-1).sum(0)

    def backing_link_normal_forces(self, box_index):
        """Measured backing-to-link forces only. The shell has no solver force report."""
        forces = [_normal_forces(view, self.dt)[:, :end_links].norm(dim=-1).sum(0)
                  for view, end_links, _ in self.backing_views.get(box_index, ())]
        return sum(forces) if forces else None

    def read(self):
        result = []
        worktop_forces = []
        for i, rigid in enumerate(self.views):
            if rigid is None:
                flags = torch.tensor((*self.surfaces[i].read(), True), device=self.runtime.device)
                force_views = self.backing_views[i]
            else:
                flags = torch.zeros(5, dtype=torch.bool, device=self.runtime.device)
                force_views = (rigid,)
            for view, end_links, end_belts in force_views:
                forces = _normal_forces(view, self.dt)
                active = (forces.norm(dim=-1) > 1e-4).any(0)
                landed = active[end_belts:].any()
                flags[:3] |= torch.stack((active[:end_links].any(), active[end_links:end_belts].any(), landed))
                if rigid is not None:
                    flags[3] |= landed
                    worktop_forces.append(forces[:, end_belts:, 2].sum())
            result.append(flags)
        masks = torch.stack(result).reshape(self.num_envs, -1, 5)
        flags = dict(zip(("robot_contact", "belt_contact", "worktop_contact", "worktop_support",
                          "contact_estimated"), masks.unbind(-1)))
        if len(worktop_forces) == len(self.views):
            flags["worktop_up_force_N"] = torch.stack(worktop_forces).reshape(self.num_envs, -1)
        return flags
