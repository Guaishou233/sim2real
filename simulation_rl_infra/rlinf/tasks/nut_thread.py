from simulation_rl_infra.rlinf.tasks.base import SimRLInfraIsaaclabTaskEnv


class SimRLInfraNutThreadEnv(SimRLInfraIsaaclabTaskEnv):
    """FORGE NutThread Direct 环境适配。"""

    front_cam_key = "front_camera"
    wrist_cam_key = "wrist_camera"
