from simulation_rl_infra.rlinf.tasks.base import SimRLInfraIsaaclabTaskEnv


class SimRLInfraBimanualBoxEnv(SimRLInfraIsaaclabTaskEnv):
    """双臂任务：无相机时用零图 + 关节状态。"""

    front_cam_key = "front_camera"
    wrist_cam_key = "wrist_camera"
