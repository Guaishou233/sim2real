from simulation_rl_infra.rlinf.tasks.base import SimRLInfraIsaaclabTaskEnv


class SimRLInfraSoftLiftEnv(SimRLInfraIsaaclabTaskEnv):
    front_cam_key = "front_camera"
    wrist_cam_key = "wrist_camera"
