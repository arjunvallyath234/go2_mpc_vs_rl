"""
Drive a trained mjlab velocity policy with the keyboard (same keys as go2_trot.py).

The trained policy expects a velocity command (vx, vy, yaw rate) as part of its input.
During training and in `play`, mjlab samples that command at random. This script loads
the policy exactly like `play` does, but overwrites the command with your keys.

Keys (click the viewer window first):
  Up / Down      forward speed  +/- 0.1 m/s
  Left / Right   turn rate      +/- 0.1 rad/s   (left = counter-clockwise)
  Page Up / Down sideways speed +/- 0.1 m/s     (Page Up = left)
  End            stop (all commands to zero)
mjlab's own viewer keys still work: Space pause, Enter reset, '-'/'=' playback speed.
Kick the robot with the mouse: double-click the body, then Ctrl + right-drag.

Run (inside the mjlab environment, from the folder that holds logs/):
  python keyboard_play.py Mjlab-Velocity-Flat-Unitree-Go2 \
      --checkpoint-file "$(ls -t logs/rsl_rl/go2_velocity/*/model_*.pt | head -1)"
"""
import argparse
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

# GLFW key codes
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_PGUP, KEY_PGDN, KEY_END = 266, 267, 269


class KeyboardCommand:
    def __init__(self, vx_range, vy_range, wz_range):
        self.cmd = [0.0, 0.0, 0.0]          # vx, vy, wz (body frame)
        self.lim = [vx_range, vy_range, wz_range]

    def _add(self, i, d):
        lo, hi = self.lim[i]
        self.cmd[i] = round(min(max(self.cmd[i] + d, lo), hi), 2)

    def key(self, keycode):
        if keycode == KEY_UP:
            self._add(0, +0.1)
        elif keycode == KEY_DOWN:
            self._add(0, -0.1)
        elif keycode == KEY_LEFT:
            self._add(2, +0.1)
        elif keycode == KEY_RIGHT:
            self._add(2, -0.1)
        elif keycode == KEY_PGUP:
            self._add(1, +0.1)
        elif keycode == KEY_PGDN:
            self._add(1, -0.1)
        elif keycode == KEY_END:
            self.cmd = [0.0, 0.0, 0.0]
        else:
            return
        print(f"[cmd] vx={self.cmd[0]:+.1f} m/s  vy={self.cmd[1]:+.1f} m/s  wz={self.cmd[2]:+.1f} rad/s")


def build(task, checkpoint, num_envs, device):
    env_cfg = load_env_cfg(task, play=True)
    agent_cfg = load_rl_cfg(task)
    env_cfg.scene.num_envs = num_envs

    twist = env_cfg.commands["twist"]
    # the command will come from the keyboard: no random resampling or heading control
    twist.resampling_time_range = (1e9, 1e9)
    twist.rel_standing_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.heading_command = False
    twist.ranges.heading = None
    ranges = (tuple(twist.ranges.lin_vel_x), tuple(twist.ranges.lin_vel_y), tuple(twist.ranges.ang_vel_z))

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    if checkpoint:
        runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
        print(f"[INFO] loaded {checkpoint}")
    else:
        print("[WARN] no checkpoint given: running an untrained policy")
    policy = runner.get_inference_policy(device=device)

    kb = KeyboardCommand(*ranges)
    term = env.unwrapped.command_manager.get_term("twist")
    original_compute = term.compute

    def keyboard_compute(dt, env_ids=None):
        original_compute(dt, env_ids)                     # keeps mjlab's bookkeeping
        term.vel_command_b[:] = torch.tensor(kb.cmd, device=term.vel_command_b.device)

    term.compute = keyboard_compute
    return env, policy, kb, term


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", help="e.g. Mjlab-Velocity-Flat-Unitree-Go1")
    ap.add_argument("--checkpoint-file", required=False)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--test", action="store_true", help="no window: scripted commands, print tracking")
    args = ap.parse_args()

    import mjlab.tasks  # noqa: F401  (registers the tasks)
    try:
        import go2_task  # noqa: F401  (registers Mjlab-Velocity-Flat-Unitree-Go2, if present)
    except ImportError:
        pass
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env, policy, kb, term = build(args.task, args.checkpoint_file, args.num_envs, device)

    if args.test:
        obs, _ = env.reset()
        robot = env.unwrapped.scene["robot"]
        for seg, cmd in enumerate([(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.0, 0.5)]):
            kb.cmd = list(cmd)
            for k in range(100):
                with torch.no_grad():
                    obs, *_ = env.step(policy(obs))
            v = robot.data.root_link_lin_vel_b[0]
            w = robot.data.root_link_ang_vel_b[0]
            print(f"cmd {cmd}: command seen by policy {term.vel_command_b[0].tolist()}, "
                  f"robot vx={v[0]:+.2f} vy={v[1]:+.2f} wz={w[2]:+.2f}")
        return

    print(__doc__.split("Run (")[0])
    from mjlab.viewer import NativeMujocoViewer
    NativeMujocoViewer(env, policy, key_callback=kb.key).run()
    env.close()


if __name__ == "__main__":
    main()
