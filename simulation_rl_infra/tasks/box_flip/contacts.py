"""PhysX box-to-link, box-to-belt and box-to-worktop normal forces."""
import torch


class BoxContacts:
    def __init__(self, env, landing_paths):
        from pxr import UsdPhysics

        runtime = env.runtime
        self.dt = runtime.sim.get_physics_dt()
        self.views = []
        self.num_envs = env.num_envs
        for index, root in enumerate(runtime.env_roots):
            links = [path for robot in runtime.robots.values() for path in robot.root_view.link_paths[index]]
            belts = [s.proxy_path for s in runtime.conveyor_surfaces if s.proxy_path.startswith(root + "/")]
            landing = [root + "/" + p for p in landing_paths]
            for path in landing:
                prim = runtime.sim.stage.GetPrimAtPath(path)
                if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
                    raise ValueError(f"landing surface must be a USD collider: {path}")
            filters = links + belts + landing
            for box in env.env_box_paths[index]:
                view = runtime.physics_sim_view.create_rigid_contact_view(box, filters)
                if view.sensor_count < 1 or view.filter_count != len(filters):
                    raise RuntimeError(f"incomplete PhysX contact view for {box}")
                self.views.append((view, len(links), len(links) + len(belts)))

    def read(self):
        import warp as wp

        result = []
        for view, end_links, end_belts in self.views:
            forces = view.get_normal_contact_force_matrix(self.dt)
            if isinstance(forces, wp.array):
                forces = wp.to_torch(forces)
            active = (forces.norm(dim=-1) > 1e-4).any(0)
            result.append(torch.stack((active[:end_links].any(), active[end_links:end_belts].any(),
                                       active[end_belts:].any())))
        masks = torch.stack(result).reshape(self.num_envs, -1, 3)
        return dict(zip(("robot_contact", "belt_contact", "worktop_contact"), masks.unbind(-1)))
