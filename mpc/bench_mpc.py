"""
Times one MPC solve with each QP solver, on a typical trotting problem.
Run:  python bench_mpc.py
"""
import os, time, sys
import numpy as np
import casadi as ca
from ltv_mpc import LTVMPC

print(f"python {sys.version.split()[0]} | numpy {np.__version__} | casadi {ca.__version__} | "
      f"CPU threads {os.cpu_count()} | OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}")

N = 16
x0 = np.zeros(13); x0[5] = 0.29; x0[12] = 9.81
ref = np.tile(x0, (N, 1)); ref[:, 9] = 0.5; ref[:, 3] = 0.5 * 0.02 * np.arange(1, N + 1)
r = np.array([[0.19, 0.14, -0.29], [0.19, -0.14, -0.29], [-0.19, 0.14, -0.29], [-0.19, -0.14, -0.29]])
contacts = np.zeros((N, 4))
contacts[:8, [0, 3]] = 1          # trot: FL+RR down, then FR+RL down
contacts[8:, [1, 2]] = 1
I = np.diag([0.17, 0.48, 0.54])

ref_f = None
for name in ["qpoases", "daqp", "osqp", "proxqp"]:
    if not ca.has_conic(name):
        print(f"{name:8s}  not available")
        continue
    try:
        mpc = LTVMPC(15.2, I, horizon=N, dt=0.02, solver=name)
        f = mpc.solve(x0, ref, r, contacts)           # first call sets up the solver
        ts = []
        t_end = time.time() + 5.0                     # at most ~5 s per solver
        for _ in range(20):
            t = time.perf_counter(); f = mpc.solve(x0, ref, r, contacts); ts.append(time.perf_counter() - t)
            if time.time() > t_end:
                break
        if ref_f is None:
            ref_f = f
        err = np.abs(f - ref_f).max()
        print(f"{name:8s}  {1e3 * np.mean(ts):7.1f} ms per solve  ({len(ts)} solves)  "
              f"FL fz={f[0, 2]:6.1f} N  diff vs first solver {err:.2f} N")
    except Exception as e:
        print(f"{name:8s}  failed: {e}")
print("Budget: 20 ms per solve for real time.")
