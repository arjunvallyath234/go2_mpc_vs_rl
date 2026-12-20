# MPC vs RL for Quadruped Locomotion (Unitree Go2, MuJoCo)

![Go2 walking: MPC (left) vs RL (right)](media/Go2_walking_MPC_vs_RL.gif)

*The same Go2 walking: MPC on the left, RL policy on the right.*

Two ways to make the same Unitree Go2 walk in MuJoCo, compared side by side:

- **Model-based control (MPC):** a hierarchical controller built on a linear time-varying model predictive controller, written from scratch in Python.
- **Learning-based control (RL):** a neural-network policy trained with PPO in [mjlab](https://github.com/mujocolab/mjlab), with 2,048 robots simulated in parallel on a laptop GPU.

Both run on the same Go2 model, take the same keyboard velocity commands, and are tested with measured 100 N pushes.

---

## Results at a glance

| | MPC (model-based) | RL (learning-based) |
|---|---|---|
| Time to a walking robot | ~3 days to learn, derive and implement | ~2 hours, including about 1 hour of training |
| Standing still | keeps stepping in place while the gait scheduler runs (a stand mode with all feet planted is available) | stands calmly with all feet planted |
| Push test: 100 N, 0.2 s taps | recovered from every one | recovered from every one |
| Push test: longest push survived | **0.98 s** (fell during a 1.43 s push) | 0.40 s (fell during a 0.76 s push) |
| Body tilt while recovering (before the final push) | up to 26° | up to 18° |
| Interpretability | every torque can be traced to the model and the optimization | a black box that works |

### Push tests, synced with the data

Each GIF shows the screen recording next to the logged data, starting at the first push and playing in simulation time. Red bands are pushes of 100 N applied from the keyboard (F8/F9/F11/F12). A tap lasts 0.2 s; holding the key down makes the push longer. The video and the CSV log were aligned by matching the robot's motion in the recording to the logged velocities (to within about 0.1 s); nothing in the plots is interpolated or edited.

**MPC**: 23 pushes, 10.6 s of total push time. It recovered from pushes up to 0.98 s long and fell during a 1.43 s push.

![MPC push test](media/MPC_push_test_synced.gif)

**RL**: 15 pushes, 4.0 s of total push time. It recovered from every push up to 0.40 s long and fell during a 0.76 s push that came right after two quick taps.

![RL push test](media/RL_push_test_synced.gif)

**What this shows:** both controllers shrug off short 100 N taps. The RL policy reacts more calmly (smaller tilt, no stepping when undisturbed), while the MPC kept its balance under longer, sustained pushes. The MPC has no training distribution: it reacts through its physics model, so it can handle disturbances it was never tuned for. The RL policy is only as robust as the pushes it saw in training. The first policy, trained with mjlab's default pushes (speed changes up to 0.5 m/s), fell from a single 0.2 s tap; the policy tested here was retrained with pushes up to 1.5 m/s (see [Training with stronger pushes](#training-with-stronger-pushes)).

These are single hand-driven runs, not a controlled benchmark: the pushes were applied by hand, so their timing and direction differ between the two tests.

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

![Trained RL policy running in mjlab](media/Go2_RL_policy_mjlab.gif)

*The trained policy running in mjlab with 16 parallel robots.*

- **Training:** 2,048 parallel robots; about 2.4 s per iteration on an RTX 4070 laptop GPU, so 1,500 iterations took about an hour.
- **Playback:** `rl_go2_play.py` loads the policy and the exact compiled model from mjlab, then runs everything in plain MuJoCo, which is much faster for a single robot. Its observations and physics were checked against mjlab's to about 1e-7.

### Training with stronger pushes

`rl/go2_task/env_cfgs.py` raises the random training pushes to a speed change of up to **1.5 m/s** (from mjlab's 0.5 m/s), every 2–4 s, so that the 100 N keyboard push is inside the training range. With this policy the robot went from falling after a single 0.2 s tap to recovering from repeated taps and pushes up to 0.40 s (see [Push tests](#push-tests-synced-with-the-data)).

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
