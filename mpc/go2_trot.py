"""
Step 4: Go2 trotting with the paper's hierarchical controller, driven from the keyboard.

Blocks (same as the block diagram):
  Gait scheduler (FSM, Sec. IV-C)  -> which legs are in stance / swing, now and over the horizon
  Reference (eq. 17)               -> x_ref over the horizon from the keyboard command, with ramps
  LTV MPC (eq. 12-20, ltv_mpc.py)  -> foot forces f_i, 50 Hz
  Stance control (eq. 23)          -> tau = h - J^T f    (h = leg gravity/Coriolis, see step 3)
  Swing control (eq. 21-22)        -> Raibert landing spot -> foot path -> IK -> joint PD + inverse dynamics
  Plant                            -> MuJoCo, 500 Hz

Keys (click the viewer window first):
  Up / Down      forward speed  +/- 0.1 m/s
  Left / Right   turn rate      +/- 0.2 rad/s   (left = counter-clockwise)
  Page Up / Down sideways speed +/- 0.1 m/s     (Page Up = left)
  End            stop (all commands to zero; keeps trotting in place)
  Home           stand still (gait off) / start trotting again
  F8 / F9        push left / right   (size and duration: --push-force, --push-time)
  F11 / F12      push forward / backward
Keyboard pushes are recorded with their exact force; closing the window saves
push_logs/MPC_<time>.csv and .png. Mouse pushes (double-click, Ctrl + right-drag) still work.

Run:
  python go2_trot.py --model mujoco_menagerie/unitree_go2/scene.xml
  python go2_trot.py --model ... --headless        # scripted test: walk, turn, stop
  python go2_trot.py --model ... --solver daqp     # a different QP solver (default qpoases)
Needs: pip install mujoco casadi scipy numpy
"""
import argparse
import os
import sys
import time

# Small matrices run fastest on one thread. Multi-threaded BLAS (numpy/scipy/qpOASES) can be
# many times slower for this controller, especially on laptops with many cores under WSL.
# Set before numpy is imported; run with --threads N to override.
if "--threads" in sys.argv:
    _n = sys.argv[sys.argv.index("--threads") + 1]
else:
    _n = "1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, _n)

import mujoco
import numpy as np

from ltv_mpc import LTVMPC

LEGS = ["FL", "FR", "RL", "RR"]
SIDE = np.array([1, -1, 1, -1])          # +1 left legs, -1 right legs
L1, L2, L3 = 0.0955, 0.213, 0.213         # Go2 leg geometry (hip offset, thigh, calf)

# ---- gait (FSM) ------------------------------------------------------------------
# Paper's trot (Table I) is 0.1 s stance / 0.18 s swing, which has a flight phase.
# For the 15 kg Go2 a walking trot (equal stance/swing, always two feet down) is easier.
T_STANCE, T_SWING = 0.16, 0.16
T_GAIT = T_STANCE + T_SWING
OFFSET = np.array([0.0, 0.5, 0.5, 0.0])   # trot: FL+RR together, FR+RL half a cycle later

# ---- MPC ------------------------------------------------------------------------
MPC_DT = 0.02                             # 50 Hz, as in the paper
# state weights [roll pitch yaw | x y z | wx wy wz | vx vy vz | g], tuned for trotting
Q_TROT = [50, 50, 20, 50, 50, 100, 1, 1, 2, 5, 5, 5, 0]
HORIZON = int(round(T_GAIT / MPC_DT))     # one gait cycle (paper: about one cycle)

# ---- references / limits -----------------------------------------------------------
BODY_HEIGHT = 0.29
MAX_VX, MAX_VY, MAX_WZ = 0.8, 0.4, 1.2
ACC_V, ACC_W = 0.5, 1.5                   # eq. 17 ramp rates (m/s^2, rad/s^2)

# ---- swing leg ------------------------------------------------------------------
SWING_HEIGHT = 0.08
KP_SWING = np.array([60.0, 60.0, 60.0])
KD_SWING = np.array([2.0, 2.0, 2.0])
K_RAIBERT = np.sqrt(BODY_HEIGHT / 9.81)   # paper: k = sqrt(h / g)
FOOT_RADIUS = 0.022
KD_STANCE = 0.5


# ---------------------------------------------------------------------------------
def rpy_from_R(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]),
                     -np.arcsin(np.clip(R[2, 0], -1, 1)),
                     np.arctan2(R[1, 0], R[0, 0])])


def rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def composite_inertia(m, d, base):
    """Whole-robot inertia about the CoM, in trunk axes (legs included).
    The SRB model lumps the robot into one body, so it needs this, not the trunk's own inertia:
    for the Go2 the legs make it about 5x larger in pitch and yaw."""
    mujoco.mj_forward(m, d)
    com = d.subtree_com[base]
    Rb = d.xmat[base].reshape(3, 3)
    I = np.zeros((3, 3))
    for b in range(1, m.nbody):
        if m.body_rootid[b] != base:
            continue
        Rw = np.zeros(9)
        mujoco.mju_quat2Mat(Rw, d.xquat[b])
        Rq = np.zeros(9)
        mujoco.mju_quat2Mat(Rq, m.body_iquat[b])
        Ri = Rw.reshape(3, 3) @ Rq.reshape(3, 3)
        r = d.xipos[b] - com
        I += Ri @ np.diag(m.body_inertia[b]) @ Ri.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    return Rb.T @ I @ Rb


def full_mass_matrix(m, d, M):
    """Dense mass matrix; the mj_fullM signature differs between MuJoCo 3.x and 4.x."""
    try:
        mujoco.mj_fullM(m, d, M)            # MuJoCo >= 4
    except TypeError:
        mujoco.mj_fullM(m, M, d.qM)         # MuJoCo 3.x


def leg_ik(p, side):
    """Foot position relative to the hip (abduction joint), trunk axes -> [hip, thigh, calf]."""
    x, y, z = p
    d = side * L1
    L = np.sqrt(max(y * y + z * z - d * d, 1e-6))
    q1 = np.arctan2(z * d + y * L, y * d - z * L)
    c3 = np.clip((x * x + L * L - L2 ** 2 - L3 ** 2) / (2 * L2 * L3), -1.0, 1.0)
    q3 = -np.arccos(c3)
    q2 = np.arctan2(-x, L) - np.arctan2(L3 * np.sin(q3), L2 + L3 * np.cos(q3))
    return np.array([q1, q2, q3])


def leg_jacobian(q, side):
    """d(foot position)/dq for one leg, trunk axes (verified against MuJoCo)."""
    q1, q2, q3 = q
    s2, c2, s23, c23 = np.sin(q2), np.cos(q2), np.sin(q2 + q3), np.cos(q2 + q3)
    foot = Rx(q1) @ np.array([-L2 * s2 - L3 * s23, side * L1, -L2 * c2 - L3 * c23])
    J = np.zeros((3, 3))
    J[:, 0] = np.cross([1.0, 0, 0], foot)
    J[:, 1] = Rx(q1) @ np.array([-L2 * c2 - L3 * c23, 0, L2 * s2 + L3 * s23])
    J[:, 2] = Rx(q1) @ np.array([-L3 * c23, 0, L3 * s23])
    return J


class Command:
    """Keyboard command (body-frame velocities). Arrow keys etc. change the targets."""
    UP, DOWN, LEFT, RIGHT, PGUP, PGDN, HOME, END = 265, 264, 263, 262, 266, 267, 268, 269

    def __init__(self):
        self.vx = self.vy = self.wz = 0.0
        self.walking = True

    def key(self, keycode):
        if keycode == self.UP:
            self.vx = min(self.vx + 0.1, MAX_VX)
        elif keycode == self.DOWN:
            self.vx = max(self.vx - 0.1, -MAX_VX)
        elif keycode == self.LEFT:
            self.wz = min(self.wz + 0.2, MAX_WZ)
        elif keycode == self.RIGHT:
            self.wz = max(self.wz - 0.2, -MAX_WZ)
        elif keycode == self.PGUP:
            self.vy = min(self.vy + 0.1, MAX_VY)
        elif keycode == self.PGDN:
            self.vy = max(self.vy - 0.1, -MAX_VY)
        elif keycode == self.END:
            self.vx = self.vy = self.wz = 0.0
        elif keycode == self.HOME:
            self.vx = self.vy = self.wz = 0.0
            self.walking = not self.walking
        else:
            return
        state = "trotting" if self.walking else "standing"
        print(f"[cmd] vx={self.vx:+.1f} m/s  vy={self.vy:+.1f} m/s  wz={self.wz:+.1f} rad/s  ({state})")


class TrotController:
    def __init__(self, model, data, cmd, solver="qpoases"):
        self.m, self.d, self.cmd = model, data, cmd
        self.base = model.body("base").id
        self.mass = model.body_subtreemass[self.base]
        I_body = composite_inertia(model, data, self.base)
        self.mpc = LTVMPC(self.mass, I_body, horizon=HORIZON, dt=MPC_DT, q_weights=Q_TROT,
                          solver=solver)

        self.foot_geoms = [model.geom(n).id for n in LEGS]
        self.foot_bodies = [model.geom_bodyid[g] for g in self.foot_geoms]
        self.hip_bodies = [model.body(n + "_hip").id for n in LEGS]
        self.jacp = np.zeros((3, model.nv))
        self.Mfull = np.zeros((model.nv, model.nv))
        self.mpc_every = int(round(MPC_DT / model.opt.timestep))
        self.step = 0

        mujoco.mj_forward(model, data)
        x = self.state()
        # filtered (ramped) command, eq. 17
        self.v_cmd = np.zeros(2)          # body-frame vx, vy
        self.wz_cmd = 0.0
        self.yaw_des = x[2]
        self.f = np.zeros((4, 3))
        self.gait_t = 0.0                 # gait clock
        self.walking = cmd.walking
        self.swing_start = np.array([data.geom_xpos[g].copy() for g in self.foot_geoms])
        self.was_stance = np.ones(4, dtype=bool)
        self.prev_qd_ref = np.zeros(12)
        self.swing_target = self.swing_start.copy()

    # ---- measurements ------------------------------------------------------------
    def state(self):
        d = self.d
        mujoco.mj_subtreeVel(self.m, d)
        R = d.xmat[self.base].reshape(3, 3)
        return np.concatenate([rpy_from_R(R),
                               d.subtree_com[self.base],
                               R @ d.qvel[3:6],
                               d.subtree_linvel[self.base],      # true CoM velocity
                               [9.81]])

    # ---- gait scheduler (FSM) --------------------------------------------------------
    def phase(self, t):
        """Per-leg phase in [0,1) and stance flag at gait time t."""
        ph = (t / T_GAIT + OFFSET) % 1.0
        stance = ph < T_STANCE / T_GAIT
        return ph, stance

    def contact_schedule(self):
        if not self.walking:
            return np.ones((HORIZON, 4))
        return np.array([self.phase(self.gait_t + k * MPC_DT)[1] for k in range(HORIZON)], float)

    # ---- reference trajectory (eq. 17) -----------------------------------------------
    def update_command(self, dt):
        tgt_v = np.array([self.cmd.vx, self.cmd.vy])
        dv = np.clip(tgt_v - self.v_cmd, -ACC_V * dt, ACC_V * dt)
        self.v_cmd += dv
        self.wz_cmd += np.clip(self.cmd.wz - self.wz_cmd, -ACC_W * dt, ACC_W * dt)

    def reference(self, x):
        yaw = x[2]
        # integrate desired yaw, but keep it within 3 deg of the real yaw
        # (no wind-up: the robot stops turning when you stop commanding a turn)
        self.yaw_des += self.wz_cmd * MPC_DT
        self.yaw_des = yaw + np.clip((self.yaw_des - yaw + np.pi) % (2 * np.pi) - np.pi, -0.05, 0.05)
        ref = np.zeros((HORIZON, 13))
        for k in range(HORIZON):
            t = (k + 1) * MPC_DT
            psi = self.yaw_des + self.wz_cmd * t
            v_world = rz(psi) @ np.array([self.v_cmd[0], self.v_cmd[1], 0.0])
            ref[k, 0:2] = 0.0                                   # roll, pitch
            ref[k, 2] = psi
            ref[k, 3:5] = x[3:5] + v_world[:2] * t              # x, y move with the command
            ref[k, 5] = BODY_HEIGHT
            ref[k, 6:9] = [0.0, 0.0, self.wz_cmd]               # angular velocity (world)
            ref[k, 9:12] = v_world                              # linear velocity (world)
            ref[k, 12] = 9.81
        return ref

    # ---- swing foot planning (eq. 21) ---------------------------------------------------
    def landing_spot(self, i, x, R, t_left):
        """Raibert heuristic: hip position at touchdown + 1/2 stance length + velocity feedback."""
        v = x[9:12]
        yaw = x[2]
        v_des = rz(yaw) @ np.array([self.v_cmd[0], self.v_cmd[1], 0.0])
        hip = self.d.xpos[self.hip_bodies[i]].copy()
        # hip position at touchdown (CoM moving at v_des, turning at wz_cmd)
        hip_offset = hip - x[3:6]
        hip_td = x[3:6] + v_des * t_left + rz(self.wz_cmd * t_left) @ hip_offset
        lateral = R[:, 1] * SIDE[i] * L1                         # foot sits under the thigh, not the hip
        p = hip_td + lateral + 0.5 * T_STANCE * v_des + K_RAIBERT * (v - v_des)
        # centrifugal term (MIT Cheetah): lean into turns
        p += 0.5 * np.sqrt(BODY_HEIGHT / 9.81) * np.cross(v, [0, 0, self.wz_cmd])
        p[2] = FOOT_RADIUS
        return p

    def swing_path(self, i, s):
        """Foot position and velocity at swing phase s in [0,1] (world frame)."""
        p0, p1 = self.swing_start[i], self.swing_target[i]
        b = 3 * s * s - 2 * s ** 3                               # smooth step
        db = (6 * s - 6 * s * s) / T_SWING
        p = p0 + (p1 - p0) * b
        v = (p1 - p0) * db
        p[2] = p0[2] + (p1[2] - p0[2]) * b + SWING_HEIGHT * np.sin(np.pi * s)
        v[2] = (p1[2] - p0[2]) * db + SWING_HEIGHT * np.pi * np.cos(np.pi * s) / T_SWING
        return p, v

    # ---- main control ------------------------------------------------------------------
    def control(self):
        m, d = self.m, self.d
        dt = m.opt.timestep
        x = self.state()
        R = d.xmat[self.base].reshape(3, 3)
        feet = np.array([d.geom_xpos[g] for g in self.foot_geoms])

        if self.cmd.walking != self.walking:
            self.walking = self.cmd.walking
            self.gait_t = 0.0
        self.update_command(dt)

        ph, stance = self.phase(self.gait_t)
        if not self.walking:
            stance = np.ones(4, dtype=bool)

        # liftoff events: remember where each foot left the ground
        for i in range(4):
            if self.was_stance[i] and not stance[i]:
                self.swing_start[i] = feet[i].copy()
        self.was_stance = stance.copy()

        # ---- MPC at 50 Hz -----------------------------------------------------------
        if self.step % self.mpc_every == 0:
            ref = self.reference(x)
            contacts = self.contact_schedule()
            # lever arms for each horizon step: stance feet where they are,
            # swing feet where they will land; CoM follows the reference
            r = np.zeros((HORIZON, 4, 3))
            for i in range(4):
                if stance[i]:
                    foot_world = feet[i]
                else:
                    t_left = (1.0 - (ph[i] - T_STANCE / T_GAIT) / (T_SWING / T_GAIT)) * T_SWING
                    foot_world = self.landing_spot(i, x, R, t_left)
                for k in range(HORIZON):
                    r[k, i] = foot_world - ref[k, 3:6]
            self.f = self.mpc.solve(x, ref, r, contacts)

        # ---- leg torques ------------------------------------------------------------
        full_mass_matrix(m, d, self.Mfull)
        tau = np.zeros(12)
        q = d.qpos[7:19]
        dq = d.qvel[6:18]
        for i in range(4):
            sl = slice(3 * i, 3 * i + 3)
            jl = slice(6 + 3 * i, 9 + 3 * i)
            if stance[i]:
                # eq. 23 (world-frame Jacobian, plus leg gravity/Coriolis compensation)
                mujoco.mj_jac(m, d, self.jacp, None, feet[i], self.foot_bodies[i])
                tau[sl] = d.qfrc_bias[jl] - self.jacp[:, jl].T @ self.f[i] - d.qfrc_passive[jl] - KD_STANCE * dq[sl]
            else:
                # eq. 21: landing spot, updated every tick with the latest velocity
                s = (ph[i] - T_STANCE / T_GAIT) / (T_SWING / T_GAIT)
                t_left = (1.0 - s) * T_SWING
                self.swing_target[i] = self.landing_spot(i, x, R, t_left)
                p_ref, v_ref = self.swing_path(i, np.clip(s, 0, 1))
                # foot reference relative to the hip, trunk axes -> IK
                hip = d.xpos[self.hip_bodies[i]]
                p_rel = R.T @ (p_ref - hip)
                v_rel = R.T @ (v_ref - x[9:12])
                q_ref = leg_ik(p_rel, SIDE[i])
                J = leg_jacobian(q_ref, SIDE[i])
                qd_ref = np.linalg.lstsq(J, v_rel, rcond=None)[0]
                qdd_ref = (qd_ref - self.prev_qd_ref[sl]) / dt
                self.prev_qd_ref[sl] = qd_ref
                # eq. 22: inverse dynamics + PD
                M_leg = self.Mfull[jl, jl]
                tau[sl] = (M_leg @ np.clip(qdd_ref, -200, 200) + d.qfrc_bias[jl] - d.qfrc_passive[jl]
                           + KP_SWING * (q_ref - q[sl]) + KD_SWING * (qd_ref - dq[sl]))

        if self.walking:
            self.gait_t += dt
        self.step += 1
        return np.clip(tau, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])


# ---------------------------------------------------------------------------------
def headless_test(model, data, ctrl, cmd):
    script = [(0.0, 0.0, 0.0, 0.0, "stand"),
              (1.0, 0.0, 0.0, 0.0, "trot in place"),
              (3.0, 0.5, 0.0, 0.0, "forward 0.5 m/s"),
              (8.0, 0.5, 0.0, 0.6, "forward + turn left 0.6 rad/s"),
              (12.0, 0.0, 0.0, 0.0, "stop"),
              (14.0, 0.0, 0.3, 0.0, "sideways 0.3 m/s"),
              (17.0, -0.3, 0.0, 0.0, "backward 0.3 m/s"),
              (20.0, 0.0, 0.0, 0.0, "stop")]
    cmd.walking = False
    t_end = 22.0
    seg = 0
    solve_ms = []
    base = ctrl.base
    while data.time < t_end:
        if seg < len(script) and data.time >= script[seg][0]:
            _, cmd.vx, cmd.vy, cmd.wz, label = script[seg]
            cmd.walking = label != "stand"
            print(f"--- t={data.time:4.1f}s  {label}")
            seg += 1
        t0 = time.perf_counter()
        solve = ctrl.step % ctrl.mpc_every == 0
        data.ctrl[:] = ctrl.control()
        if solve:
            solve_ms.append(1e3 * (time.perf_counter() - t0))
        mujoco.mj_step(model, data)
        if ctrl.step % int(0.5 / model.opt.timestep) == 0:
            x = ctrl.state()
            vb = rz(x[2]).T @ x[9:12]
            print(f"t={data.time:5.2f}  z={x[5]:.3f}  vx={vb[0]:+.2f} vy={vb[1]:+.2f} "
                  f"wz={x[8]:+.2f}  yaw={np.degrees(x[2]):+6.1f}  "
                  f"roll={np.degrees(x[0]):+5.1f} pitch={np.degrees(x[1]):+5.1f}")
        if data.subtree_com[base][2] < 0.12:
            print(f"FELL at t={data.time:.2f}s")
            break
    print(f"MPC+control step time: mean {np.mean(solve_ms):.1f} ms, "
          f"95th pct {np.percentile(solve_ms, 95):.1f} ms (budget {MPC_DT * 1e3:.0f} ms)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mujoco_menagerie/unitree_go2/scene.xml")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--solver", default="qpoases", help="qpoases (paper), daqp, osqp, proxqp")
    ap.add_argument("--threads", default="1", help="math-library threads (default 1)")
    ap.add_argument("--push-force", type=float, default=100.0, help="keyboard push size (N)")
    ap.add_argument("--push-time", type=float, default=0.2, help="keyboard push duration (s)")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    cmd = Command()
    ctrl = TrotController(model, data, cmd, solver=args.solver)
    print(f"Go2 {ctrl.mass:.1f} kg | trot {T_STANCE}s stance / {T_SWING}s swing | "
          f"MPC {1/MPC_DT:.0f} Hz, horizon {HORIZON} steps ({HORIZON * MPC_DT:.2f} s) | "
          f"solver {args.solver}, {os.environ['OPENBLAS_NUM_THREADS']} thread(s)")

    if args.headless:
        headless_test(model, data, ctrl, cmd)
        return

    print(__doc__.split("Keys")[1].split("Run:")[0])
    from mujoco import viewer as mj_viewer
    # Step the physics in batches and redraw the window at ~60 fps.
    # (Redrawing after every 2 ms physics step is what made the sim run several times
    #  slower than real time, especially under WSL.)
    FRAME = 1.0 / 60.0
    from disturbance_logger import DisturbanceLogger, PushKeys
    pusher = PushKeys(data, ctrl.base, args.push_force, args.push_time)
    logger = DisturbanceLogger(model, data, ctrl.base, "MPC", pusher=pusher)

    def on_key(k):
        pusher.key(k)
        cmd.key(k)

    with mj_viewer.launch_passive(model, data, key_callback=on_key) as v:
        wall0, sim0 = time.time(), data.time
        report_wall, report_sim = wall0, sim0
        while v.is_running():
            frame_start = time.time()
            # advance the simulation until it catches up with the wall clock
            # (at most one frame's worth of physics per redraw, so the window stays responsive)
            target = sim0 + (frame_start - wall0)
            n = 0
            while data.time < target and n < int(FRAME / model.opt.timestep) + 1:
                pusher.apply()                             # keyboard push, if active
                data.ctrl[:] = ctrl.control()
                mujoco.mj_step(model, data)
                logger.record(cmd.vx, cmd.vy, cmd.wz)      # mouse push + robot state
                n += 1
            if data.time < target - 0.1:          # can't keep up: don't try to catch up forever
                wall0, sim0 = frame_start, data.time
            v.cam.lookat[:] = data.subtree_com[ctrl.base]   # camera follows the robot
            v.sync()
            logger.update_push(v)                          # read the current mouse push
            # print how fast the sim runs compared with real time, every 3 s
            now = time.time()
            if now - report_wall > 3.0:
                rtf = (data.time - report_sim) / (now - report_wall)
                print(f"[sim] t={data.time:6.1f}s  real-time factor {rtf:.2f}"
                      f"{'' if rtf > 0.9 else '  (slower than real time: compute-limited)'}")
                report_wall, report_sim = now, data.time
            sleep = FRAME - (time.time() - frame_start)
            if sleep > 0:
                time.sleep(sleep)
    logger.save()          # window closed: write push_logs/MPC_<time>.csv and .png


if __name__ == "__main__":
    main()
