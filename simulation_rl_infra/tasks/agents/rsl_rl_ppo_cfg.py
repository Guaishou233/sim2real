"""共享 RSL-RL PPO 配置（本地 Online RL 链路）。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


def _ppo_algorithm(*, entropy_coef: float = 0.006) -> RslRlPpoAlgorithmCfg:
    return RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=entropy_coef,
        num_learning_epochs=5,
        num_mini_batches=4,
        # 与 Isaac Lab lift 相同。1e-3 在接触任务上容易把策略冲散。
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class SimRLInfraPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "simrl_infra"
    obs_groups = {"policy": ["policy"], "actor": ["policy"], "critic": ["policy"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        # log-std 避免 scalar 参数被更新成负值（BC 热启动后尤易触发）
        noise_std_type="log",
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
    )
    algorithm = _ppo_algorithm()


@configclass
class PickPlacePPORunnerCfg(SimRLInfraPPORunnerCfg):
    experiment_name = "l_infra_pick_place"


@configclass
class BimanualBoxPPORunnerCfg(SimRLInfraPPORunnerCfg):
    experiment_name = "l_infra_bimanual_box"
    max_iterations = 2000


@configclass
class SoftLiftPPORunnerCfg(SimRLInfraPPORunnerCfg):
    experiment_name = "l_infra_soft_lift"
    max_iterations = 2000


@configclass
class NutThreadPPORunnerCfg(SimRLInfraPPORunnerCfg):
    experiment_name = "l_infra_nut_thread"
    max_iterations = 3000
    algorithm = _ppo_algorithm(entropy_coef=0.01)
