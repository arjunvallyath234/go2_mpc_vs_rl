"""
LTV MPC for quadruped locomotion -- following Zheng & Narayanan (arXiv 2212.05154),
which itself follows the MIT Cheetah 3 convex MPC (Di Carlo et al. 2018).

State (13):   x = [Theta(3) roll,pitch,yaw | p(3) | w(3) world | v(3) | g]
Input (12):   u = [f_FL, f_FR, f_RL, f_RR]  ground reaction forces, world frame
Dynamics (paper eq. 11-12, small roll/pitch):
    Theta_dot = Rz(yaw)^T w
    p_dot     = v
    w_dot     = I_world^-1 * sum(r_i x f_i)
    v_dot     = sum(f_i)/m - g e_z
Discretized per horizon step k with the reference yaw psi_k -> A_k, B_k (linear time-varying).

QP (paper eq. 18-20), condensed / single shooting:
    X = Aqp x0 + Bqp U
    min  (X - Xref)^T Q (X - Xref) + U^T K U
    s.t. per stance foot: fz_min <= fz <= fz_max, |fx|,|fy| <= mu fz   (eq. 15-16)
         swing feet: f = 0 (handled by fixing their bounds to 0)
Solved with qpOASES through CasADi, as in the paper.
"""
import casadi as ca
import numpy as np
from scipy.linalg import expm

NX, NU = 13, 12

# QP solvers available through CasADi. The paper uses qpOASES; DAQP is a small dense
# active-set solver that is usually faster for MPC problems of this size.
SOLVER_OPTS = {
    "qpoases": {"printLevel": "none"},
    "daqp": {},
    "osqp": {"osqp": {"verbose": False, "eps_abs": 1e-5, "eps_rel": 1e-5}},
    "hpipm": {},
    "proxqp": {},
}


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class LTVMPC:
    def __init__(self, mass, I_body, horizon=10, dt=0.02, mu=0.6,
                 fz_min=5.0, fz_max=150.0, q_weights=None, r_weight=1e-6, solver="qpoases"):
        self.m, self.Ib = mass, np.asarray(I_body)
        self.N, self.dt, self.mu = horizon, dt, mu
        self.fz_min, self.fz_max = fz_min, fz_max
        # state weights, order [rpy, p, w, v, g]. Tuned in MuJoCo for the 15 kg Go2:
        # the weaker MIT-Cheetah-style weights let the body drift after a side push.
        if q_weights is None:
            q_weights = [20, 20, 10, 50, 50, 100, 1, 1, 1, 5, 5, 5, 0]
        self.Qk = np.diag(q_weights)
        self.Rk = r_weight * np.eye(NU)
        self._solvers = {}
        self.solver = solver

    # ---- model --------------------------------------------------------------
    def discrete_AB(self, psi, r_feet):
        """Continuous A_c(psi), B_c(r, psi) -> zero-order-hold discrete A, B."""
        Ac = np.zeros((NX, NX))
        Ac[0:3, 6:9] = rz(psi).T          # Theta_dot = Rz^T w
        Ac[3:6, 9:12] = np.eye(3)         # p_dot = v
        Ac[11, 12] = -1.0                 # v_z_dot = ... - g   (g is state 12)
        Iw_inv = np.linalg.inv(rz(psi) @ self.Ib @ rz(psi).T)
        Bc = np.zeros((NX, NU))
        for i in range(4):
            Bc[6:9, 3 * i:3 * i + 3] = Iw_inv @ skew(r_feet[i])
            Bc[9:12, 3 * i:3 * i + 3] = np.eye(3) / self.m
        # exact ZOH via the block matrix exponential
        M = np.zeros((NX + NU, NX + NU))
        M[:NX, :NX], M[:NX, NX:] = Ac, Bc
        E = expm(M * self.dt)
        return E[:NX, :NX], E[:NX, NX:]

    # ---- QP -----------------------------------------------------------------
    def solve(self, x0, x_ref, r_feet, contacts):
        """
        x0       : (13,) current state
        x_ref    : (N, 13) reference states for k = 1..N
        r_feet   : (4, 3) foot positions relative to CoM, world frame (held over horizon),
                   or (N, 4, 3) to give a different value for each horizon step
        contacts : (N, 4) 1 = stance, 0 = swing, for each horizon step
        returns  : (4, 3) foot forces for the first step
        """
        N = self.N
        r_feet = np.asarray(r_feet)
        contacts = np.asarray(contacts, dtype=bool)

        # ---- stack prediction matrices  X = Aqp x0 + Bqp U   (paper eq. 18b) ----
        As, Bs = [], []
        for k in range(N):
            rk = r_feet[k] if r_feet.ndim == 3 else r_feet
            A, B = self.discrete_AB(x_ref[k, 2], rk)
            As.append(A)
            Bs.append(B)
        Aqp = np.zeros((NX * N, NX))
        Bqp = np.zeros((NX * N, NU * N))
        Phi = np.eye(NX)
        for k in range(N):
            Phi = As[k] @ Phi
            Aqp[NX * k:NX * (k + 1)] = Phi
            rows = slice(NX * k, NX * (k + 1))
            Bqp[rows, NU * k:NU * (k + 1)] = Bs[k]
            if k > 0:                                   # effect of earlier forces, propagated
                prev = slice(NX * (k - 1), NX * k)
                Bqp[rows, :NU * k] = As[k] @ Bqp[prev, :NU * k]

        # ---- keep only the forces of feet in stance (paper: n feet in contact, eq. 12-13d) ----
        active = np.repeat(contacts.reshape(-1), 3)    # per variable: True if that foot is in stance
        Bqp_a = Bqp[:, active]
        nv = Bqp_a.shape[1]

        q_diag = np.tile(np.diag(self.Qk), N)          # Q-bar is diagonal
        r_diag = np.full(nv, self.Rk[0, 0])
        y = x_ref.reshape(-1)
        BtQ = Bqp_a.T * q_diag
        H = 2 * (BtQ @ Bqp_a + np.diag(r_diag))         # eq. 20a
        g = 2 * BtQ @ (Aqp @ x0 - y)                    # eq. 20b

        # friction pyramid (eq. 15b-c, 16) for each stance foot: 4 rows per foot
        n_feet = nv // 3
        C1 = np.array([[1, 0, -self.mu], [-1, 0, -self.mu],
                       [0, 1, -self.mu], [0, -1, -self.mu]])
        Cfric = np.kron(np.eye(n_feet), C1)
        lbx = np.tile([-np.inf, -np.inf, self.fz_min], n_feet)   # eq. 15a as variable bounds
        ubx = np.tile([np.inf, np.inf, self.fz_max], n_feet)

        key = (nv, Cfric.shape[0])                      # problem size changes with the gait
        if key not in self._solvers:
            opts = {"error_on_fail": False}
            opts.update(SOLVER_OPTS.get(self.solver, {}))
            self._solvers[key] = ca.conic("mpc", self.solver,
                                          {"h": ca.DM.ones(nv, nv).sparsity(),
                                           "a": ca.DM.ones(*Cfric.shape).sparsity()},
                                          opts)
        sol = self._solvers[key](h=H, g=g, a=Cfric, lba=-np.inf, uba=0.0, lbx=lbx, ubx=ubx)
        U = np.zeros(NU * N)
        U[active] = np.array(sol["x"]).ravel()          # swing feet stay at zero force
        return U[:NU].reshape(4, 3)
