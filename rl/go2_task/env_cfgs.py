"""Go2 walking task = mjlab's Go1 flat walking task with the robot swapped,
plus stronger random pushes during training.

Push recovery: mjlab's default training pushes change the robot's speed by at most
0.5 m/s sideways/forward. A 100 N, 0.2 s push on the 15 kg Go2 is about 1.3 m/s, so the
first trained policy fell to it. Here the pushes go up to PUSH_SPEED (default 1.5 m/s),
so pushes of that size are part of training.
"""
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.velocity.config.go1.env_cfgs import unitree_go1_flat_env_cfg

from .go2_constants import GO2_ACTION_SCALE, get_go2_robot_cfg

PUSH_SPEED = 1.5              # m/s, largest sudden sideways/forward speed change in training
PUSH_INTERVAL = (2.0, 4.0)    # s between pushes (mjlab default 1-3 s; bigger pushes need recovery time)


def unitree_go2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_go1_flat_env_cfg(play=play)
    cfg.scene.entities = {"robot": get_go2_robot_cfg()}

    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.scale = GO2_ACTION_SCALE

    push = cfg.events.get("push_robot")          # removed in play mode
    if push is not None:
        push.params["velocity_range"]["x"] = (-PUSH_SPEED, PUSH_SPEED)
        push.params["velocity_range"]["y"] = (-PUSH_SPEED, PUSH_SPEED)
        push.interval_range_s = PUSH_INTERVAL

    cfg.viewer.distance = 1.8          # Go2 is a bit bigger than the Go1
    return cfg
