"""Unitree Go2 robot definition for mjlab.

Uses the MuJoCo Menagerie Go2 model (the one the MPC uses). mjlab wants a model
without motors (it adds its own PD position actuators), with names it can find:
  - trunk body      "trunk"                 (Menagerie calls it "base")
  - foot geoms      "FL_foot_collision" ... (Menagerie calls them "FL" ...)
  - foot sites      "FL", "FR", "RL", "RR"  (used by foot clearance / slip rewards)
  - IMU sensors     imu_ang_vel, imu_lin_vel, ... (observations), as in mjlab's Go1 model
These edits are made in code below, so the Menagerie files are not modified.

Set GO2_MENAGERIE_DIR if your Menagerie Go2 folder is somewhere else.
"""
import os
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

GO2_DIR = Path(os.environ.get(
    "GO2_MENAGERIE_DIR",
    Path.home() / "quad_mpc" / "mujoco_menagerie" / "unitree_go2"))
GO2_XML = GO2_DIR / "go2.xml"

LEGS = ("FL", "FR", "RL", "RR")


def _set(obj, attr, value):
    """Set a joint property; some MuJoCo versions store it as a small array."""
    try:
        setattr(obj, attr, value)
    except TypeError:
        cur = getattr(obj, attr)
        setattr(obj, attr, [value] * len(cur))


def get_spec() -> mujoco.MjSpec:
    if not GO2_XML.exists():
        raise FileNotFoundError(
            f"Go2 model not found at {GO2_XML}. Set GO2_MENAGERIE_DIR to your "
            "mujoco_menagerie/unitree_go2 folder.")
    spec = mujoco.MjSpec.from_file(str(GO2_XML))

    spec.body("base").name = "trunk"
    for leg in LEGS:
        spec.geom(leg).name = f"{leg}_foot_collision"
        spec.body(f"{leg}_calf").add_site(
            name=leg, pos=[-0.002, 0, -0.213], size=[0.022, 0, 0], group=5)

    # Name the other collision shapes (trunk, hips, thighs, calves) so mjlab keeps them
    # colliding: mjlab switches off collisions for every geom it isn't told about.
    counts = {}
    for g in spec.geoms:
        g.margin = 0.0          # mjlab's collision detection (multi-CCD) needs zero margin
        if g.classname.name == "collision" and not g.name:
            body = g.parent.name
            counts[body] = counts.get(body, 0) + 1
            g.name = f"{body}_collision{counts[body]}"

    # IMU sensors read by the observations and rewards (same as mjlab's Go1 model).
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    spec.add_sensor(name="imu_ang_vel", type=S.mjSENS_GYRO, objtype=O.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="imu_lin_vel", type=S.mjSENS_VELOCIMETER, objtype=O.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="imu_lin_acc", type=S.mjSENS_ACCELEROMETER, objtype=O.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="imu_upvector", type=S.mjSENS_FRAMEZAXIS, objtype=O.mjOBJ_BODY, objname="world",
                    reftype=O.mjOBJ_SITE, refname="imu")
    spec.add_sensor(name="root_angmom", type=S.mjSENS_SUBTREEANGMOM, objtype=O.mjOBJ_BODY, objname="trunk")

    # mjlab adds its own actuators; remove Menagerie's torque motors and keyframe.
    for act in list(spec.actuators):
        spec.delete(act)
    for key in list(spec.keys):
        spec.delete(key)
    # Joint damping/friction are left to the actuator model, as in mjlab's Go1.
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_FREE:
            _set(j, "damping", 0.0)
            _set(j, "frictionloss", 0.0)
    return spec


##
# Actuators: PD position control, gains from a 10 Hz / damping-ratio-2 rule (as mjlab's Go1).
##
ARMATURE = 0.01                      # rotor inertia reflected at the joint (Menagerie Go2 value)
EFFORT_HIP = 23.7                    # Nm, hip abduction + thigh (Menagerie ctrlrange)
EFFORT_KNEE = 45.43                  # Nm, knee
NATURAL_FREQ = 10 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0
STIFFNESS = ARMATURE * NATURAL_FREQ ** 2                    # about 39.5 Nm/rad
DAMPING = 2 * DAMPING_RATIO * ARMATURE * NATURAL_FREQ       # about 2.5 Nm s/rad

GO2_HIP_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS, damping=DAMPING, effort_limit=EFFORT_HIP, armature=ARMATURE)
GO2_KNEE_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS, damping=DAMPING, effort_limit=EFFORT_KNEE, armature=ARMATURE)

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.27),
    joint_pos={".*_hip_joint": 0.0, ".*_thigh_joint": 0.9, ".*_calf_joint": -1.8},
    joint_vel={".*": 0.0},
)

_foot_regex = "^[FR][LR]_foot_collision$"
_collision_regex = r".*_collision\d*"
# All collision shapes collide (as mjlab's Go1 FULL_COLLISION); feet get rolling/torsional
# friction (condim 6), the rest are frictionless contacts (condim 1).
FULL_COLLISION = CollisionCfg(
    geom_names_expr=(_foot_regex, _collision_regex),
    contype=1,
    conaffinity=1,
    solref=(0.01, 1),
    condim={_foot_regex: 6, _collision_regex: 1},
    priority={_foot_regex: 1, ".*": 0},
    friction={_foot_regex: (1, 5e-3, 5e-4)},
)

GO2_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(GO2_HIP_ACTUATOR_CFG, GO2_KNEE_ACTUATOR_CFG),
    soft_joint_pos_limit_factor=0.9,
)


def get_go2_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=GO2_ARTICULATION,
    )


# Policy action a -> joint target offset = scale * a  (same rule as mjlab's Go1)
GO2_ACTION_SCALE: dict[str, float] = {}
for _a in GO2_ARTICULATION.actuators:
    for _n in _a.target_names_expr:
        GO2_ACTION_SCALE[_n] = 0.25 * _a.effort_limit / _a.stiffness
