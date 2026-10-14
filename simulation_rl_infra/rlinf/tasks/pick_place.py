from simulation_rl_infra.rlinf.tasks.base import SimRLInfraIsaaclabTaskEnv


class SimRLInfraPickPlaceEnv(SimRLInfraIsaaclabTaskEnv):
    front_cam_key = "front_camera"
    wrist_cam_key = "wrist_camera"
