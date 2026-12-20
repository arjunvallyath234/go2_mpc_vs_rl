"""
Drive the trained Go2 walking policy with the keyboard, in plain MuJoCo.

Why this script: mjlab's own player runs the physics through Warp, which is built for
training thousands of robots at once and is slow for one robot (about 1 FPS on a
laptop under WSL). Here mjlab is used only once at start-up, to get the exact
compiled Go2 model it trained with and the trained network. After that, everything
runs in plain MuJoCo (like go2_trot.py), with the standard MuJoCo viewer and panels.

What the policy needs each 20 ms (48 numbers, same order and meaning as in training):
  base linear velocity (IMU, body frame)  3
  base angular velocity (IMU gyro)        3
  gravity direction in the body frame     3
  joint angles minus the standing pose   12
  joint velocities                       12
  its previous action                    12
  velocity command (vx, vy, wz)           3   <- your keys
It outputs 12 actions; joint target = standing pose + scale * action, sent to the
position motors; the physics then runs 4 steps of 5 ms.

Keys (click the viewer window first):
  Up / Down      forward speed  +/- 0.1 m/s
  Left / Right   turn rate      +/- 0.1 rad/s   (left = counter-clockwise)
  Page Up / Down sideways speed +/- 0.1 m/s     (Page Up = left)
  End            stop
  Delete         reset the robot to standing (don't use Backspace: MuJoCo's reset
                 puts the legs straight, a pose the policy never saw in training)
  F8 / F9        push left / right   (size and duration: --push-force, --push-time)
  F11 / F12      push forward / backward
Keyboard pushes are recorded with their exact force; closing the window saves
push_logs/RL_<time>.csv and .png. Mouse pushes (double-click, Ctrl + right-drag) still work.

Run (from ~/go2_rl, environment active):
  python rl_go2_play.py --checkpoint-file "$(ls logs/rsl_rl/go2_velocity/*/model_1499.pt)"
"""
import argparse
import time

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

TASK = "Mjlab-Velocity-Flat-Unitree-Go2"
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_PGUP, KEY_PGDN, KEY_END = 266, 267, 269
KEY_DELETE = 261


class KeyboardCommand:
    def __init__(self, vx_range, vy_range, wz_range):
        self.cmd = np.zeros(3)                # vx, vy, wz (body frame)
        self.lim = [vx_range, vy_range, wz_range]
        self.reset_requested = False

    def _add(self, i, d):
        lo, hi = self.lim[i]
        self.cmd[i] = round(float(np.clip(self.cmd[i] + d, lo, hi)), 2)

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
            self.cmd[:] = 0.0
        elif keycode == KEY_DELETE:
            self.cmd[:] = 0.0
            self.reset_requested = True
            print("[INFO] reset: robot back to standing")
            return
        else:
            return
        print(f"[cmd] vx={self.cmd[0]:+.1f} m/s  vy={self.cmd[1]:+.1f} m/s  wz={self.cmd[2]:+.1f} rad/s")


def load_from_mjlab(checkpoint):
    """Use mjlab once (on CPU) to get the trained policy and the exact compiled model."""
    from dataclasses import asdict

    import mjlab.tasks  # noqa: F401
    import go2_task     # noqa: F401  (registers the Go2 task)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.scene.num_envs = 1
    for name in ("encoder_bias", "base_com", "foot_friction_slide",
                 "foot_friction_spin", "foot_friction_roll"):
        env_cfg.events.pop(name, None)            # no random changes: the nominal Go2
    agent_cfg = load_rl_cfg(TASK)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"),
                             clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device="cpu")
    if checkpoint:
        runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
        print(f"[INFO] loaded {checkpoint}")
    else:
        print("[WARN] no checkpoint: untrained policy")
    policy = runner.get_inference_policy(device="cpu")

    u = env.unwrapped
    robot = u.scene["robot"]
    act = u.action_manager.get_term("joint_pos")
    joint_names = [robot.joint_names[i] for i in act._target_ids.tolist()]
    info = dict(
        model=u.sim.mj_model,
        joint_names=joint_names,
        default_q=act._offset[0].numpy().copy(),
        scale=(act._scale[0] if torch.is_tensor(act._scale) and act._scale.ndim > 1
               else act._scale).numpy().copy() if torch.is_tensor(act._scale) else np.full(12, act._scale),
        ranges=tuple(tuple(getattr(env_cfg.commands["twist"].ranges, k))
                     for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")),
        critic_dim=u.observation_manager.group_obs_dim["critic"][0],
        decimation=env_cfg.decimation,
    )
    return policy, info, env


class Go2Policy:
    """Everything needed to run the policy on a plain MuJoCo MjData."""

    def __init__(self, policy, info):
        m = self.m = info["model"]
        self.policy = policy
        self.default_q = info["default_q"]
        self.scale = info["scale"]
        self.critic_dim = info["critic_dim"]
        self.decimation = info["decimation"]
        self.last_action = np.zeros(12)

        jids = [m.joint("robot/" + n).id for n in info["joint_names"]]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jids])
        trn = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.act_ids = np.array([trn[j] for j in jids])          # actuator for each joint, in policy order
        self.base = m.body("robot/trunk").id
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
        self.base_qadr = m.jnt_qposadr[free]
        s = lambda n: slice(m.sensor_adr[m.sensor(n).id], m.sensor_adr[m.sensor(n).id] + 3)
        self.s_linvel, self.s_gyro = s("robot/imu_lin_vel"), s("robot/imu_ang_vel")

    def reset(self, d):
        mujoco.mj_resetData(self.m, d)
        d.qpos[self.base_qadr:self.base_qadr + 3] = [0.0, 0.0, 0.27]
        d.qpos[self.base_qadr + 3:self.base_qadr + 7] = [1, 0, 0, 0]
        d.qpos[self.qadr] = self.default_q
        d.ctrl[self.act_ids] = self.default_q
        self.last_action[:] = 0.0
        mujoco.mj_forward(self.m, d)

    def observation(self, d, cmd):
        R = d.xmat[self.base].reshape(3, 3)
        return np.concatenate([
            d.sensordata[self.s_linvel],
            d.sensordata[self.s_gyro],
            R.T @ np.array([0.0, 0.0, -1.0]),          # gravity in the body frame
            d.qpos[self.qadr] - self.default_q,
            d.qvel[self.vadr],
            self.last_action,
            cmd,
        ]).astype(np.float32)

    def act(self, d, cmd):
        obs = torch.from_numpy(self.observation(d, cmd))[None]
        td = TensorDict({"actor": obs, "critic": torch.zeros(1, self.critic_dim)}, batch_size=[1])
        with torch.no_grad():
            a = self.policy(td)[0].numpy().astype(np.float64)
        self.last_action = a
        d.ctrl[self.act_ids] = self.default_q + self.scale * a

    def step(self, d, cmd):
        self.act(d, cmd)
        for _ in range(self.decimation):
            mujoco.mj_step(self.m, d)


def compare_with_mjlab(env, go2):
    """Check: for the same robot state, our 48 observations equal mjlab's."""
    obs, _ = env.reset()
    u = env.unwrapped
    d = mujoco.MjData(go2.m)
    worst = 0.0
    for k in range(60):
        cmd = np.array([0.4, 0.0, 0.3], dtype=np.float32)
        u.command_manager.get_term("twist").vel_command_b[:] = torch.tensor(cmd)
        obs_mj = u.observation_manager.compute()["actor"][0].numpy()
        d.qpos[:] = u.sim.data.qpos[0].cpu().numpy()
        d.qvel[:] = u.sim.data.qvel[0].cpu().numpy()
        mujoco.mj_forward(go2.m, d)
        mujoco.mj_rnePostConstraint(go2.m, d)       # velocimeter/gyro need this after mj_forward
        go2.last_action = u.action_manager.action[0].numpy().astype(np.float64)
        obs_me = go2.observation(d, cmd)
        if k > 0:          # skip the first step: the command is set just after reset
            worst = max(worst, float(np.abs(obs_me - obs_mj).max()))
        action = torch.randn(1, 12) * 0.3
        env.step(action)
    print(f"max difference between our observation and mjlab's over 60 steps: {worst:.2e}")

    # same state + same action: does plain MuJoCo move the robot like mjlab's Warp physics?
    d.qpos[:] = u.sim.data.qpos[0].cpu().numpy()
    d.qvel[:] = u.sim.data.qvel[0].cpu().numpy()
    mujoco.mj_forward(go2.m, d)
    a = torch.randn(1, 12) * 0.3
    env.step(a)
    go2.last_action = a[0].numpy().astype(np.float64)
    d.ctrl[go2.act_ids] = go2.default_q + go2.scale * go2.last_action
    for _ in range(go2.decimation):
        mujoco.mj_step(go2.m, d)
    dq = np.abs(d.qpos - u.sim.data.qpos[0].cpu().numpy()).max()
    print(f"after one 20 ms step from the same state: max joint/body difference {dq:.2e}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-file", default=None)
    ap.add_argument("--test", action="store_true", help="no window: check against mjlab and walk a script")
    ap.add_argument("--push-force", type=float, default=100.0, help="keyboard push size (N)")
    ap.add_argument("--push-time", type=float, default=0.2, help="keyboard push duration (s)")
    ap.add_argument("--auto-reset", action="store_true",
                    help="put the robot back on its feet automatically after it falls")
    args = ap.parse_args()

    torch.set_num_threads(1)
    print("[INFO] loading the trained policy and Go2 model through mjlab (one time)...")
    policy, info, env = load_from_mjlab(args.checkpoint_file)
    go2 = Go2Policy(policy, info)
    kb = KeyboardCommand(*info["ranges"])
    d = mujoco.MjData(go2.m)
    go2.reset(d)

    if args.test:
        compare_with_mjlab(env, go2)
        go2.reset(d)
        t0 = time.perf_counter()
        for cmd in ([0, 0, 0], [0.5, 0, 0], [0, 0, 0.5]):
            kb.cmd[:] = cmd
            for _ in range(100):
                go2.step(d, kb.cmd)
            R = d.xmat[go2.base].reshape(3, 3)
            v = R.T @ d.qvel[go2.base_qadr:go2.base_qadr + 3]
            print(f"cmd {cmd}: base height {d.qpos[go2.base_qadr + 2]:.2f} m, vx={v[0]:+.2f} vy={v[1]:+.2f}")
        print(f"speed: {(time.perf_counter() - t0) / 300 * 1e3:.2f} ms per 20 ms control step")
        return
    env.close()

    print(__doc__.split("Run (")[0])
    from mujoco import viewer as mj_viewer
    FRAME = 1.0 / 60.0
    step_dt = go2.m.opt.timestep * go2.decimation
    from disturbance_logger import DisturbanceLogger, PushKeys
    pusher = PushKeys(d, go2.base, args.push_force, args.push_time)
    logger = DisturbanceLogger(go2.m, d, go2.base, "RL", pusher=pusher)

    def on_key(k):
        pusher.key(k)
        kb.key(k)
    with mj_viewer.launch_passive(go2.m, d, key_callback=on_key) as v:
        v.cam.distance = 1.8
        wall0, sim0, report = time.time(), d.time, time.time()
        rep_sim = d.time
        was_fallen = False
        while v.is_running():
            frame_start = time.time()
            target = sim0 + (frame_start - wall0)
            n = 0
            while d.time < target and n < int(FRAME / step_dt) + 1:
                pusher.apply()                             # keyboard push, if active
                go2.step(d, kb.cmd)
                logger.record(*kb.cmd)                     # mouse push + robot state
                n += 1
            if d.time < target - 0.1:
                wall0, sim0 = frame_start, d.time
            fallen = d.qpos[go2.base_qadr + 2] < 0.12 and d.time > 1.0
            if fallen and not was_fallen:
                print("[INFO] fell over" + (": resetting" if args.auto_reset else
                                            " (the policy wasn't trained to get up; press Delete to reset)"))
            was_fallen = fallen
            if kb.reset_requested or (fallen and args.auto_reset):
                kb.reset_requested = False
                go2.reset(d)
                logger.reset_marker()
                was_fallen = False
                wall0, sim0 = time.time(), d.time
            v.cam.lookat[:] = d.qpos[go2.base_qadr:go2.base_qadr + 3]
            v.sync()
            logger.update_push(v)                          # read the current mouse push
            now = time.time()
            if now - report > 3.0:
                print(f"[sim] real-time factor {(d.time - rep_sim) / (now - report):.2f}")
                report, rep_sim = now, d.time
            sleep = FRAME - (time.time() - frame_start)
            if sleep > 0:
                time.sleep(sleep)
    logger.save()          # window closed: write push_logs/RL_<time>.csv and .png


if __name__ == "__main__":
    main()
