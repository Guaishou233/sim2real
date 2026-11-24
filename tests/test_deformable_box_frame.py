"""Box scoring and selective reset use the whole shell's original USD frame."""

from itertools import product
from types import SimpleNamespace

import torch
from isaaclab.utils.math import matrix_from_quat

from simulation_rl_infra.envs.scene.deformable_frame import DeformableFrame


def test_fitted_frame_preserves_xyzw_convention_and_separates_local_crushing():
    # An offset mesh inside an initially yawed prim in two translated environments.
    local = torch.tensor(list(product((-.06, .10), (-.11, .15), (-.07, .09))))
    pose = torch.tensor([[1., 2., 3., 0., 0., .6, .8], [21., 2., 3., 0., 0., .6, .8]])
    nodes = local @ matrix_from_quat(pose[:, 3:]).transpose(1, 2) + pose[:, None, :3]
    default = torch.cat((nodes, torch.zeros_like(nodes)), dim=-1)
    # PhysX's tensor defaults may already include the first contact step.
    startup = default.clone()
    startup[:, 0, 2] += .008
    data = SimpleNamespace(default_nodal_state_w=startup, nodal_pos_w=nodes.clone(),
                           nodal_vel_w=torch.zeros_like(nodes))
    frame = DeformableFrame(SimpleNamespace(data=data), pose, default)
    torch.testing.assert_close(frame.pose(), pose, atol=2e-5, rtol=0)

    # Env 1 flips upside-down about +X, then twists about the world +Y axis.
    target_rotation = torch.diag(torch.tensor([1., -1., -1.]))
    data.nodal_pos_w[1] = local @ target_rotation.T + pose[1, :3]
    fit = frame.pose()
    torch.testing.assert_close(fit[:, :3], pose[:, :3], atol=2e-5, rtol=0)
    torch.testing.assert_close(matrix_from_quat(fit[1:, 3:])[0], target_rotation, atol=2e-5, rtol=0)
    xyz = data.nodal_pos_w[1]
    omega = torch.tensor([0., 2., 0.])
    data.nodal_vel_w[1] = 1 + torch.cross(omega.expand_as(xyz), xyz - xyz.mean(0), dim=-1)
    torch.testing.assert_close(frame.velocity()[1], torch.cat((torch.ones(3), omega)), atol=2e-5, rtol=0)
    assert frame.displacements().abs().max() < 1e-5

    data.nodal_pos_w[1, 7, 2] += .02
    displacement = frame.displacements().norm(dim=-1)
    assert displacement[0].max() < 1e-5
    assert displacement[1].argmax() == 7
    assert displacement[1, 7] > .01

    state = torch.cat((data.nodal_pos_w, data.nodal_vel_w), dim=-1)
    data.nodal_state_w = state
    frame.asset.write_nodal_state_to_sim_index = lambda rows, env_ids: state.index_copy_(
        0, torch.as_tensor(env_ids), rows,
    )
    before = state.clone()
    frame.reset([0])
    torch.testing.assert_close(state[1], before[1])
    frame.reset([1])
    torch.testing.assert_close(state, default)
