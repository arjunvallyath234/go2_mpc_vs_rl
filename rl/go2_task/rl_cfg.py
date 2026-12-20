"""PPO settings: same as mjlab's Go1, saved under logs/rsl_rl/go2_velocity/."""
from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg


def unitree_go2_ppo_runner_cfg():
    cfg = unitree_go1_ppo_runner_cfg()
    cfg.experiment_name = "go2_velocity"
    return cfg
