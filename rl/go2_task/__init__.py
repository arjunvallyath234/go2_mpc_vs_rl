"""Unitree Go2 velocity-tracking (walking) task for mjlab.

Built from mjlab's Go1 walking task: same observations, rewards, terminations,
randomization and PPO settings; only the robot is swapped for the Go2
(MuJoCo Menagerie model, the same one used by the MPC in ~/quad_mpc).

Importing this package registers:
  Mjlab-Velocity-Flat-Unitree-Go2
"""
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import unitree_go2_flat_env_cfg
from .rl_cfg import unitree_go2_ppo_runner_cfg

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Unitree-Go2",
    env_cfg=unitree_go2_flat_env_cfg(),
    play_env_cfg=unitree_go2_flat_env_cfg(play=True),
    rl_cfg=unitree_go2_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
