"""
Records the mouse push (perturbation force) and the robot's state while you drive it,
then saves a CSV and a plot when the viewer window is closed.

How the push is measured: when you grab the robot in the MuJoCo viewer (double-click a
body, then Ctrl + right-drag), the viewer stores the drag in its perturbation object
(viewer.perturb) and turns it into a force on that body. After every window update,
update_push(viewer) asks MuJoCo for that force (mjv_applyPerturbForce, the same function
the viewer uses), so the plot shows the push the robot actually received.

Keyboard pushes (PushKeys): the script applies a known force to the trunk, so the logged
force is exact and the same push can be repeated on MPC and RL:
  F8  push to the left     F9  push to the right
  F11 push forward         F12 push backward
Size and duration: --push-force (N) and --push-time (s) on the command line.

Used by go2_trot.py (MPC) and rl_go2_play.py (RL). Needs matplotlib:  pip install matplotlib
"""
import csv
import os
import time

import mujoco
import numpy as np

FIELDS = ["t", "Fx", "Fy", "Fz", "F_norm", "roll_deg", "pitch_deg", "height",
          "vx", "vy", "yaw_rate", "cmd_vx", "cmd_vy", "cmd_wz"]


KEY_F8, KEY_F9, KEY_F11, KEY_F12 = 297, 298, 300, 301
PUSH_DIRS = {KEY_F8: ("left", (0.0, 1.0, 0.0)), KEY_F9: ("right", (0.0, -1.0, 0.0)),
             KEY_F11: ("forward", (1.0, 0.0, 0.0)), KEY_F12: ("backward", (-1.0, 0.0, 0.0))}


class PushKeys:
    """Keyboard-triggered pushes on the trunk with a known force and duration."""

    def __init__(self, data, trunk_body_id, force=100.0, duration=0.2):
        self.d, self.b = data, trunk_body_id
        self.force, self.duration = force, duration
        self.dir_body = np.zeros(3)
        self.t_end = -1.0
        self.active = False
        self.force_world = np.zeros(3)

    def key(self, keycode):
        if keycode in PUSH_DIRS:
            name, v = PUSH_DIRS[keycode]
            self.dir_body = np.array(v)
            self.t_end = self.d.time + self.duration
            print(f"[push] {self.force:.0f} N {name} for {self.duration:.2f} s")

    def apply(self):
        """Call before each physics step."""
        d = self.d
        if d.time < self.t_end:
            R = d.xmat[self.b].reshape(3, 3)
            self.force_world = self.force * (R @ self.dir_body)   # direction follows the robot
            d.xfrc_applied[self.b, :3] = self.force_world
            self.active = True
        elif self.active:                                         # push just ended
            d.xfrc_applied[self.b, :3] = 0.0
            self.force_world = np.zeros(3)
            self.active = False


class DisturbanceLogger:
    def __init__(self, model, data, trunk_body_id, label, period=0.01, folder="push_logs",
                 pusher=None):
        self.m, self.d, self.b = model, data, trunk_body_id
        self.pusher = pusher
        self.label, self.period, self.folder = label, period, folder
        self.rows = []
        self._next_t = 0.0
        self._vel = np.zeros(6)
        self._push = np.zeros(3)
        self._next_debug = 0.0

    def update_push(self, viewer):
        """Call right after viewer.sync(): reads the force of the current mouse drag."""
        d = self.d
        with viewer.lock():
            pert = viewer.perturb
            after_sync = d.xfrc_applied[:, :3].sum(axis=0).copy()   # what sync() applied
            from_pert = np.zeros(3)
            if (pert.active or pert.active2) and pert.select > 0:
                saved = d.xfrc_applied.copy()
                d.xfrc_applied[:] = 0.0
                mujoco.mjv_applyPerturbForce(self.m, d, pert)
                from_pert = d.xfrc_applied[:, :3].sum(axis=0).copy()
                d.xfrc_applied[:] = saved          # leave the simulation untouched
            self._push = from_pert if from_pert.any() else after_sync
            if os.environ.get("PUSH_DEBUG") and pert.select > 0 and d.time >= self._next_debug:
                self._next_debug = d.time + 0.5
                print(f"[push-debug] t={d.time:.2f} select={pert.select} active={pert.active} "
                      f"active2={pert.active2} localmass={pert.localmass:.2f} "
                      f"force_from_pert={np.round(from_pert, 1)} xfrc_after_sync={np.round(after_sync, 1)}")

    def record(self, cmd_vx, cmd_vy, cmd_wz):
        """Call after each physics step; keeps one sample every `period` seconds."""
        d = self.d
        if d.time + 1e-9 < self._next_t:
            return
        self._next_t = d.time + self.period
        if self.pusher is not None and self.pusher.active:      # keyboard push: exact force
            F = self.pusher.force_world
        else:                                                   # mouse push, if the viewer exposes it
            F = self._push if self._push.any() else d.xfrc_applied[:, :3].sum(axis=0)
        R = d.xmat[self.b].reshape(3, 3)
        roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        pitch = np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1)))
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.b, self._vel, 1)
        ang, lin = self._vel[:3], self._vel[3:]                 # body frame
        self.rows.append([d.time, F[0], F[1], F[2], float(np.linalg.norm(F)), roll, pitch,
                          d.xpos[self.b][2], lin[0], lin[1], ang[2], cmd_vx, cmd_vy, cmd_wz])

    def reset_marker(self):
        """Note a robot reset (adds a gap so lines don't join across it)."""
        if self.rows:
            self.rows.append([self.d.time] + [np.nan] * (len(FIELDS) - 1))

    def save(self):
        if len(self.rows) < 2:
            print("[log] nothing recorded")
            return
        os.makedirs(self.folder, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(self.folder, f"{self.label.replace(' ', '_')}_{stamp}")
        with open(base + ".csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(self.rows)
        self.plot(base + ".png")
        print(f"[log] saved {base}.csv and {base}.png")

    def plot(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        a = np.array(self.rows, dtype=float)
        c = {k: a[:, i] for i, k in enumerate(FIELDS)}
        t = c["t"]
        pushing = np.nan_to_num(c["F_norm"]) > 1.0

        fig, ax = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
        ax[0].plot(t, c["F_norm"], color="k", lw=2, label="|F|")
        ax[0].plot(t, c["Fx"], lw=1, label="Fx")
        ax[0].plot(t, c["Fy"], lw=1, label="Fy")
        ax[0].plot(t, c["Fz"], lw=1, label="Fz")
        ax[0].set_ylabel("Push force (N)")

        ax[1].plot(t, c["roll_deg"], label="roll")
        ax[1].plot(t, c["pitch_deg"], label="pitch")
        ax[1].set_ylabel("Body tilt (deg)")

        ax[2].plot(t, c["height"], color="tab:green")
        ax[2].axhline(0.15, color="gray", ls=":", lw=1)
        ax[2].set_ylabel("Trunk height (m)")

        ax[3].plot(t, c["vx"], color="tab:blue", label="vx")
        ax[3].plot(t, c["cmd_vx"], color="tab:blue", ls="--", lw=1, label="vx command")
        ax[3].plot(t, c["vy"], color="tab:orange", label="vy")
        ax[3].plot(t, c["cmd_vy"], color="tab:orange", ls="--", lw=1, label="vy command")
        ax[3].set_ylabel("Velocity, body (m/s)")

        ax[4].plot(t, c["yaw_rate"], color="tab:purple", label="yaw rate")
        ax[4].plot(t, c["cmd_wz"], color="tab:purple", ls="--", lw=1, label="command")
        ax[4].set_ylabel("Yaw rate (rad/s)")
        ax[4].set_xlabel("Simulation time (s)")

        for x in ax:                       # shade the moments a push was applied
            x.fill_between(t, 0, 1, where=pushing, color="red", alpha=0.12,
                           transform=x.get_xaxis_transform(), lw=0)
            x.grid(alpha=0.3)
            if x.get_legend_handles_labels()[0]:
                x.legend(loc="upper right", fontsize=8, frameon=False, ncol=4)
        ax[0].set_title(f"{self.label}: pushes (red) and robot response", fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
