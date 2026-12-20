# MPC vs RL for Quadruped Locomotion (Unitree Go2, MuJoCo)

Two ways to make the same Unitree Go2 walk in MuJoCo, compared side by side:

- **Model-based control (MPC):** a hierarchical controller built on a linear time-varying model predictive controller, written from scratch in Python.
- **Learning-based control (RL):** a neural-network policy trained with PPO in [mjlab](https://github.com/mujocolab/mjlab), with 2,048 robots simulated in parallel on a laptop GPU.

Both run on the same Go2 model, take the same keyboard velocity commands, and are tested with the same measured pushes.

![MPC (left) vs RL (right)](media/Go2_MPC_vs_RL.gif)

---

## Results at a glance

| | MPC (model-based) | RL (learning-based) |
|---|---|---|
| Time to a walking robot | ~3 days to learn, derive and implement | ~2 hours, including about 1 hour of training |
| Standing still | keeps stepping in place while the gait scheduler runs (a stand mode with all feet planted is available) | stands calmly |
| Measured push test (100 N for 0.2 s, applied from the keyboard) | **stayed up** | **knocked over** (first policy) |
| Interpretability | every torque can be traced to the model and the optimization | a black box that works |

**Push recovery:** with identical, measured pushes, the MPC was the more robust controller. The first RL policy had been trained with mjlab's default random pushes, which change the robot's speed by at most 0.5 m/s. A 100 N, 0.2 s push on the 15 kg Go2 is about 1.3 m/s, well outside what the policy saw in training, so it fell. The MPC has no training distribution: it reacts through its physics model, so it handles pushes it has never "seen". A second RL policy, trained with pushes up to 1.5 m/s, is in progress (see [Training with stronger pushes](#training-with-stronger-pushes)).

Example push plots (force applied, body tilt, height, velocity vs command, yaw rate):

| MPC | RL |
|---|---|
| ![MPC push plot](media/MPC_push.png) | ![RL push plot](media/RL_push.png) |

---

## Repository layout

```
├── mpc/
│   ├── ltv_mpc.py              # LTV MPC: model, QP construction, solver (qpOASES/DAQP via CasADi)
│   ├── go2_trot.py             # full trotting controller, keyboard control, keyboard pushes, logging
│   ├── go2_mpc_stand.py        # MPC standing test
│   ├── bench_mpc.py            # QP solver timing benchmark
│   └── disturbance_logger.py   # records pushes + robot state, saves CSV and plot
├── rl/
│   ├── go2_task/               # Go2 walking task for mjlab
│   ├── train_go2.py            # mjlab `train`, with the Go2 task registered
│   ├── play_go2.py             # mjlab `play`, with the Go2 task registered
│   ├── rl_go2_play.py          # runs the trained policy in plain MuJoCo + keyboard, pushes, logging
│   ├── keyboard_play.py        # keyboard control through mjlab's own viewer
│   └── disturbance_logger.py
├── policies/                   # trained RL policy checkpoint(s)
└── media/                      # videos, GIFs, plots
```

---

## Model-based controller (MPC)

The controller follows the hierarchical structure of Zheng & Narayanan's LTV MPC for quadrupeds (see [References](#references)), adapted to the Go2:

```
keyboard command ─▶ reference trajectory ─┐
gait scheduler (FSM) ─────────────────────┼─▶ LTV MPC (50 Hz) ─▶ foot forces ─▶ stance legs: τ = qfrc_bias − Jᵀf ─┐
                                          └─▶ swing legs: Raibert foothold → swing path → IK → PD + inverse dynamics ┴─▶ 12 joint torques ─▶ MuJoCo
```

- **Model:** single rigid body, linearized for small roll/pitch around the current heading (linear time-varying in yaw).
- **MPC:** 50 Hz, horizon 16 steps × 0.02 s = 0.32 s (one gait cycle). Condensed QP over the forces of stance feet only, with friction-pyramid and normal-force limits.
- **Gait:** trot, 0.16 s stance / 0.16 s swing.
- **Swing legs:** Raibert foot placement, smooth swing trajectory with 8 cm foot lift, closed-form Go2 leg inverse kinematics (verified against MuJoCo), joint PD plus inverse dynamics.

**What it took to make it work on the Go2** (beyond the paper):

- **Whole-robot inertia** instead of the trunk's: the Go2's legs make the pitch and yaw inertia about 5× larger than the trunk alone. With trunk-only inertia, turning lagged at about half the commanded rate and the body pitched forward.
- **Leg-mass compensation:** over half the Go2's mass is in its legs, which the single-rigid-body model treats as massless. Stance torques include the legs' gravity and Coriolis terms.
- **Joint damping compensation** for the damping in the Go2 MuJoCo model.
- **Corrected typos** in the paper's printed state-space matrices (eq. 11–12), checked against the underlying physics equations.

Measured in headless simulation: forward speed 0.44–0.48 m/s for a 0.5 m/s command; 0.74 m/s at the 0.8 m/s maximum; turning 0.76 rad/s for 0.8 rad/s commanded; about 3.5 ms per MPC solve (20 ms budget).

---

## Learning-based controller (RL)

- **Framework:** mjlab (MuJoCo Warp on the GPU), PPO via RSL-RL.
- **Task:** mjlab's Go1 flat-ground velocity-tracking task with the robot swapped for the Go2 (same rewards and randomization), plus full collision geometry.
- **Policy:** 48 inputs (body velocity, angular velocity, gravity direction, joint angles and velocities, previous action, velocity command) → 12 joint-angle targets, tracked by PD motors. Runs at 50 Hz; physics at 200 Hz.
- **Training:** 2,048 parallel robots; about 2.4 s per iteration on an RTX 4070 laptop GPU, so 1,500 iterations took about an hour.
- **Playback:** `rl_go2_play.py` loads the policy and the exact compiled model from mjlab, then runs everything in plain MuJoCo, which is much faster for a single robot. Its observations and physics were checked against mjlab's to about 1e-7.

### Training with stronger pushes

`rl/go2_task/env_cfgs.py` raises the random training pushes to a speed change of up to **1.5 m/s** (from mjlab's 0.5 m/s), every 2–4 s, so that the 100 N keyboard push is inside the training range. Results will be added here.

---

## Setup

Tested on Ubuntu 24.04 (WSL2) with Python 3.12. The two controllers use separate virtual environments, because mjlab needs specific MuJoCo and PyTorch versions.

### 1. Get the Go2 model (MuJoCo Menagerie)

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set unitree_go2 && cd ..
export GO2_MENAGERIE_DIR=$PWD/mujoco_menagerie/unitree_go2   # used by the RL task
```

### 2. MPC environment

```bash
python3 -m venv ~/mj_env && source ~/mj_env/bin/activate
pip install mujoco numpy scipy casadi matplotlib
```

### 3. RL environment (needs an NVIDIA GPU for training)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv: fast installer
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install mjlab "torch==2.15.0" matplotlib
```

PyTorch is pinned to 2.15 because newer versions removed `torch.jit.script`, which mjlab still uses.

---

## Running

### MPC: drive the Go2

```bash
source ~/mj_env/bin/activate && cd mpc
python go2_trot.py --model ../mujoco_menagerie/unitree_go2/scene.xml
```

Add `--solver daqp` for a faster QP solver, or `--headless` for a scripted test without a window.

### RL: train

```bash
source .venv/bin/activate && cd rl
python train_go2.py Mjlab-Velocity-Flat-Unitree-Go2 \
  --env.scene.num-envs 2048 --agent.max-iterations 2500 --agent.logger tensorboard
```

Checkpoints are saved every 50 iterations in `logs/rsl_rl/go2_velocity/`. Watch progress with `tensorboard --logdir logs/rsl_rl`.

### RL: drive the trained Go2

```bash
python rl_go2_play.py --checkpoint-file ../policies/<checkpoint>.pt
```

### Keys (both players)

| Key | Action |
|---|---|
| ↑ / ↓ | forward speed ±0.1 m/s |
| ← / → | turn rate ±0.1 rad/s (MPC: ±0.2) |
| Page Up / Page Down | sideways speed ±0.1 m/s |
| End | stop |
| Home (MPC) | toggle stand mode (gait off) / trotting |
| Delete (RL) | reset the robot to standing |
| **F8 / F9** | **push left / right** |
| **F11 / F12** | **push forward / backward** |

Push size and duration: `--push-force` (N, default 100) and `--push-time` (s, default 0.2). Click the viewer window first; on some laptops F-keys need **Fn**.

When the window is closed, each player saves `push_logs/<MPC|RL>_<time>.csv` and a `.png` plot of the pushes and the robot's response. Keyboard pushes are logged with their exact force; mouse pushes (double-click, Ctrl + right-drag) move the robot but are not measured in MuJoCo 4.1.

---

## References

- A. Zheng and S. S. K. S. Narayanan, "Optimal Control for Quadruped Locomotion using LTV MPC," arXiv:2212.05154.
- J. Di Carlo, P. M. Wensing, B. Katz, G. Bledt, and S. Kim, "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control," IROS 2018.
- [mjlab](https://github.com/mujocolab/mjlab): GPU robot-learning framework on MuJoCo Warp.
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): Unitree Go2 model.
- [MuJoCo](https://mujoco.org), [CasADi](https://web.casadi.org), [qpOASES](https://github.com/coin-or/qpOASES).
