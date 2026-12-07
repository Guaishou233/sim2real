"""Geometric shell scoring can reject unsupported, obstructed and held landings."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simulation_rl_infra.tasks.box_flip.moving_colliders import MovingColliders, _intersects, _sdf_intersects
from simulation_rl_infra.tasks.box_flip.surface_contacts import SurfaceContacts, surrounds_center


class Query:
    """Rigid collision query stand-in, horizontal finite support and a robot probe."""
    def __init__(self, *, normal_z=1.0, blocked=False, robot_position=None):
        self.normal_z = normal_z
        self.blocked = blocked
        self.robot_position = robot_position

    def overlap_box(self, half_size, center, rot, callback, any_hit):
        extent = np.asarray(half_size)
        center = np.asarray(center)
        if abs(center[2]) <= extent[2]:
            if not callback(SimpleNamespace(collision="table", rigid_body="")):
                return
        if self.robot_position is not None and np.all(abs(self.robot_position - center) <= extent):
            callback(SimpleNamespace(collision="finger/shape", rigid_body="finger"))

    def raycast_all(self, origin, direction, distance, callback):
        if 0 <= origin[2] <= distance:
            callback(SimpleNamespace(collision="table", rigid_body="", distance=origin[2],
                                     normal=(0, 0, self.normal_z)))
            if self.blocked:
                blocker = "obstacle" if self.blocked is True else self.blocked
                callback(SimpleNamespace(collision=f"{blocker}/shape", rigid_body=blocker, distance=origin[2] / 2,
                                         normal=(0, 0, 1.0)))


def _shell(query, z=0.0015):
    s = SurfaceContacts.__new__(SurfaceContacts)
    s.query = query
    s.moving = SimpleNamespace(near_link=lambda *_: query.robot_position is not None,
                               belt_contact=lambda *_: False)
    s.index = 0
    nodes = np.array([[-.1, -.1, z], [-.1, .1, z], [.1, .1, z], [.1, -.1, z]])
    s.asset = SimpleNamespace(data=SimpleNamespace(nodal_pos_w=torch.tensor(nodes).unsqueeze(0)))
    s.links = {"finger"}
    s.backing_paths, s.backing_assets = {"backing"}, []
    s.landing, s.belts = {"table"}, {"belt"}
    s.gaps, s.shell_path = {"table": .0015, "belt": .0015}, "shell"
    s.shell_margin, s.ray_length = .0025, .0035
    s.faces = np.array([[0, 1, 2], [0, 2, 3]])
    s.node_weights = np.full(4, .25)
    return s


@pytest.mark.parametrize("points", [
    [(0, 0), (1, 0), (-1, 0)], [(1, 1), (1, -1), (2, 0)],
    [(-1, 0), (1, 0), (0, 1)], [(0, 0)],
])
def test_support_requires_area_around_projected_center(points):
    assert not surrounds_center(points, np.zeros(2))


def test_support_footprint_and_robot_release_are_independent():
    assert _shell(Query()).read() == (False, False, True, True)
    assert _shell(Query(robot_position=np.array([-.1, -.1, .002]))).read() == (True, False, True, True)


def test_shell_requires_the_designated_unobstructed_upward_face_in_rest_range():
    for shell in (_shell(Query(), z=.01), _shell(Query(normal_z=.1)), _shell(Query(blocked=True))):
        assert shell.read() == (False, False, False, False)


def test_own_backing_does_not_block_table_rays_but_its_com_must_be_supported():
    shell = _shell(Query(blocked="backing"))
    pose = torch.zeros((1, 7))
    shell.backing_assets = [SimpleNamespace(data=SimpleNamespace(root_com_pose_w=pose))]
    assert shell.read() == (False, False, True, True)
    pose[0, 0] = 0.25
    assert shell.read() == (False, False, True, False)


def test_triangle_through_convex_finger_detected_even_when_all_nodes_are_outside():
    a = np.eye(3)
    planes = np.column_stack((np.vstack([a, -a]), [-1.] * 6))
    triangles = np.array([[[3., 0., 0.], [-2., 3., 0.], [-2., -3., 0.]]])
    assert _intersects(triangles, planes, 0.)
    assert not _intersects(triangles + [0., 0., 2.], planes, 0.)
    # Touching halfspaces separately does not establish a common intersection.
    skims_corner = np.array([[[2., .4, 0.], [.4, 2., 0.], [2., 2., 0.]]])
    assert not _intersects(skims_corner, planes, 0.)


def test_shell_triangle_uses_sdf_interior_and_keeps_the_center_hole_clear():
    # A torus has a 20 mm hole. A convex hull or an AABB reports contact in the hole.
    def torus_distance(points):
        radial = np.linalg.norm(points[:, :2], axis=1) - .015
        return np.hypot(radial, points[:, 2]) - .005

    hole = np.array([[[-.003, -.003, 0], [.003, -.003, 0], [0, .003, 0]]])
    assert not _sdf_intersects(hole, torus_distance, .001)
    across_ring = np.array([[[-.035, -.03, 0], [.035, -.03, 0], [0, .06, 0]]])
    assert (torus_distance(across_ring[0]) > .001).all()
    assert _sdf_intersects(across_ring, torus_distance, .001)


def test_attached_backing_forces_combine_with_release_and_keep_partial_force_labeled():
    from simulation_rl_infra.tasks.box_flip.contacts import BoxContacts

    monitor = BoxContacts.__new__(BoxContacts)
    monitor.runtime = SimpleNamespace(device="cpu")
    monitor.num_envs, monitor.dt = 1, 1 / 60
    monitor.views = [None]
    monitor.surfaces = {0: SimpleNamespace(read=lambda: (True, False, False, False))}
    matrix = torch.zeros(1, 3, 3)
    matrix[0, 2, 2] = 3.
    view = SimpleNamespace(get_normal_contact_force_matrix=lambda _: matrix)
    monitor.backing_views = {0: [(view, 1, 2)]}
    flags = monitor.read()
    assert flags["robot_contact"].item() and flags["worktop_contact"].item()
    assert not flags["worktop_support"].item()
    assert flags["contact_estimated"].item() and not flags["belt_contact"].item()
    assert monitor.link_normal_forces(0) is None
    assert monitor.backing_link_normal_forces(0).item() == 0.

    matrix[0, 0, 0] = 1.
    assert monitor.backing_link_normal_forces(0).item() == 1.
    monitor.surfaces[0] = SimpleNamespace(read=lambda: (False, False, True, True))
    flags = monitor.read()
    assert flags["robot_contact"].item() and flags["worktop_support"].item()

    # Existing rigid-only parcels use the measured table normal directly.
    monitor.views[0] = (view, 1, 2)
    flags = monitor.read()
    assert flags["worktop_contact"].item() and flags["worktop_support"].item()
    assert not flags["contact_estimated"].item()
    assert flags["worktop_up_force_N"].item() == 3
    # A side collision still registers as contact, but cannot carry the carton.
    matrix[0, 2] = torch.tensor([3., 0., 0.])
    flags = monitor.read()
    assert flags["worktop_contact"].item() and flags["worktop_up_force_N"].item() == 0


def test_shell_sees_discharge_arc_and_rounded_end():
    moving = MovingColliders.__new__(MovingColliders)
    moving.index, moving.plates = 0, []
    pose = torch.tensor([[1., 2., 3., 0., 0., 0., 1.]])
    body = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=pose))
    moving.rollers = [(body, "roller", .04, .46)]
    for surface_point in ([1.04, 2., 3.], [1., 2.50, 3.], [1., 2., 3.04]):
        assert moving.belt_contact(np.array([surface_point]), {"roller": 0.}, .001)
    assert not moving.belt_contact(np.array([[1.04, 2.50, 3.]]), {"roller": 0.}, .001)
