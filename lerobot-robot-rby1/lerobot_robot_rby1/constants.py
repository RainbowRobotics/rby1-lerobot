"""Shared constants for the RB-Y1 robot package.

These describe *physical* properties of the robot — joint counts, joint names,
URDF position limits, the Cartesian impedance solver defaults, and the
Dynamixel gripper bus parameters.  They are deliberately kept out of the
user-tunable :class:`~lerobot_robot_rby1.config_rby1.Rby1Config` because they
describe the hardware itself rather than a user preference.

The joint names mirror ``lerobot_teleoperator_rby1.constants`` so that the
teleoperator action dict and this robot's ``action_features`` stay aligned.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Joint-limit dictionary type alias: joint name -> (lower, upper) in radians.
JointLimits = dict[str, tuple[float, float]]

# ---------------------------------------------------------------------------
# Degrees of freedom
# ---------------------------------------------------------------------------

TORSO_DOF = 6
ARM_DOF = 7
HEAD_DOF = 2
TOTAL_BODY_DOF = TORSO_DOF + 2 * ARM_DOF  # 20

# ---------------------------------------------------------------------------
# Joint names — must match the teleoperator output and the dataset keys.
# ---------------------------------------------------------------------------

TORSO_NAMES: list[str] = [f"torso_{i}" for i in range(TORSO_DOF)]
RIGHT_ARM_NAMES: list[str] = [f"right_arm_{i}" for i in range(ARM_DOF)]
LEFT_ARM_NAMES: list[str] = [f"left_arm_{i}" for i in range(ARM_DOF)]
GRIPPER_NAMES: list[str] = ["right_gripper_0", "left_gripper_0"]

# LeRobot key convention: joint / gripper positions carry a ".pos" suffix
# (see lerobot.robots.lekiwi). lerobot-rollout filters the robot features by
# this suffix, so bare names are dropped from the policy-facing tensors. The
# names above stay bare — they are the base for the ".pos", ".vel" and
# ".torque" observation channels.
POS_SUFFIX = ".pos"


def with_pos_suffix(action: dict[str, Any]) -> dict[str, Any]:
    """Accept bare joint / gripper keys (``right_arm_0``) as their ``.pos`` keys.

    Plugins before 0.2 recorded datasets with the bare names; the values are the
    same (rad, gripper 1 = open). If both spellings are present, ``.pos`` wins.
    """
    if _BARE_POS_NAMES.isdisjoint(action):
        return action
    renamed = {f"{k}{POS_SUFFIX}": v for k, v in action.items() if k in _BARE_POS_NAMES}
    return {**renamed, **{k: v for k, v in action.items() if k not in _BARE_POS_NAMES}}


_BARE_POS_NAMES = frozenset(TORSO_NAMES + RIGHT_ARM_NAMES + LEFT_ARM_NAMES + GRIPPER_NAMES)

# Mobile-base velocity action keys (body frame), following the LeRobot
# mobile-base convention (LeKiwi, the keyboard / gamepad base teleops):
# linear x / y in m/s, yaw rate in deg/s, counter-clockwise positive.
BASE_VEL_NAMES: list[str] = ["x.vel", "y.vel", "theta.vel"]

# End-effector action keys (``action_mode="ee"``): pose of each enabled
# component in the robot base frame, following the LeRobot EE convention —
# position in metres plus a rotation vector in radians.
EE_SUFFIXES: list[str] = ["x", "y", "z", "wx", "wy", "wz"]
TORSO_EE_NAMES: list[str] = [f"torso_ee.{s}" for s in EE_SUFFIXES]
RIGHT_EE_NAMES: list[str] = [f"right_ee.{s}" for s in EE_SUFFIXES]
LEFT_EE_NAMES: list[str] = [f"left_ee.{s}" for s in EE_SUFFIXES]

# Wrist force/torque sensor observation keys (``use_ft_sensor``): force in N
# and torque in Nm, in the sensor frame, as reported by rby1-sdk.
FT_SUFFIXES: list[str] = ["fx", "fy", "fz", "tx", "ty", "tz"]
RIGHT_FT_NAMES: list[str] = [f"right_ft.{s}" for s in FT_SUFFIXES]
LEFT_FT_NAMES: list[str] = [f"left_ft.{s}" for s in FT_SUFFIXES]

# Body joints in command order: torso (6) | right arm (7) | left arm (7).
ALL_JOINT_NAMES: list[str] = TORSO_NAMES + RIGHT_ARM_NAMES + LEFT_ARM_NAMES

# Whole-body action keys (``action_mode="wholebody"``), on top of the three
# EE poses: per-tick arm nullspace joint targets (radians) — the teleoperator's
# IK solution, which sets the elbow (swivel) — and the head joint positions.
# Only the three shoulder joints (arm_0..2) carry a nullspace target: with the
# hand pose fixed, the arm has one free DOF (the elbow swivel) and the shoulder
# joints pin it; arm_3 follows from the hand pose and the wrist from both. This
# keeps the whole-body action within 32 dimensions (18 EE + 6 null + 2 head +
# 2 grippers + 3 base = 31).
NULL_SUFFIX = ".null"
WB_NULL_DOF = 3
RIGHT_NULL_NAMES: list[str] = [f"{n}{NULL_SUFFIX}" for n in RIGHT_ARM_NAMES[:WB_NULL_DOF]]
LEFT_NULL_NAMES: list[str] = [f"{n}{NULL_SUFFIX}" for n in LEFT_ARM_NAMES[:WB_NULL_DOF]]
HEAD_NAMES: list[str] = [f"head_{i}" for i in range(HEAD_DOF)]

# ---------------------------------------------------------------------------
# EE action mode defaults (Cartesian impedance).
# ---------------------------------------------------------------------------

# Nullspace arm targets (degrees) used by the EE arm solvers.
DEFAULT_NULL_RIGHT_DEG = [40.0, -30.0, -5.0, -135.0, -10.0, 20.0,  40.0]
DEFAULT_NULL_LEFT_DEG  = [40.0,  30.0, -5.0, -135.0,  10.0, 20.0, -40.0]

# Joint limits enforced by the Cartesian impedance solvers (radians).
DEFAULT_TORSO_JOINT_LIMITS: JointLimits = {
    "torso_1": (-0.523598776, 1.6),
    "torso_2": (-2.617993878, -0.2),
}

DEFAULT_RIGHT_ARM_JOINT_LIMITS: JointLimits = {"right_arm_3": (-2.6, -0.5)}
DEFAULT_LEFT_ARM_JOINT_LIMITS: JointLimits  = {"left_arm_3":  (-2.6, -0.5)}

# Cartesian target limit tuples, passed positionally to rby1_sdk
# CartesianImpedanceControlCommandBuilder.add_target(ref, link, T, ...):
#   (linear_velocity_limit [m/s], angular_velocity_limit [rad/s],
#    linear_acceleration_limit [m/s^2], angular_acceleration_limit [rad/s^2])
_PI = math.pi
TORSO_TARGET_GAINS = (1.0, _PI * 0.5, 20.0, _PI * 40.0)
ARM_TARGET_GAINS   = (3.0, _PI * 2.0, 150.0, _PI * 80.0)

# ---------------------------------------------------------------------------
# Whole-body action mode defaults (one Cartesian impedance solver for torso +
# both arms). Values from the semi-humanoid CES teleoperation (rby1_ces_elbow).
# ---------------------------------------------------------------------------

WB_STIFFNESS = [400.0] * TORSO_DOF + [60.0] * ARM_DOF + [60.0] * ARM_DOF
WB_TORQUE_LIMIT = [500.0] * TORSO_DOF + [30.0] * ARM_DOF + [30.0] * ARM_DOF
WB_TORSO_TARGET_GAINS = (1.0, _PI * 0.5, 10.0, _PI * 20.0)
WB_ARM_TARGET_GAINS = (2.0, _PI * 2.0, 20.0, _PI * 80.0)
# torso_2 stops short of the straight-knee singularity (vendor example value).
WB_JOINT_LIMITS: JointLimits = {
    "torso_1": (math.radians(-30.0), math.radians(90.0)),
    "torso_2": (math.radians(-150.0), -0.2),
}
# Arm nullspace weight: shoulder (swivel) and elbow strong, wrist weak.
# Weight of the arm_0..2 nullspace targets (the other arm joints get 0).
WB_NULLSPACE_WEIGHT = [2.0] * WB_NULL_DOF

# ---------------------------------------------------------------------------
# Dynamixel gripper bus (two motors on /dev/rby1_gripper).
# Motor ID 0 = right hand, ID 1 = left hand.
# ---------------------------------------------------------------------------

GRIPPER_BAUD_RATE = 2_000_000
GRIPPER_IDS = [0, 1]
GRIPPER_HOMING_TORQUE = 0.46     # Nm, applied during the homing sweeps
GRIPPER_HOMING_STEPS = 30        # 0.1 s x 30 = 3 s per direction
GRIPPER_POSITION_TORQUE = 0.46   # Nm, default of Rby1Config.gripper_position_torque
GRIPPER_PING_TIMEOUT_S = 10.0    # wait for the motors to boot after flange power-on

# ---------------------------------------------------------------------------
# Ready pose (radians) — a safe, known configuration the robot moves to on
# connect.
#
# RB-Y1 v1.2 and v1.3 differ in the joint configuration near the wrist, so each
# version needs its own arm ready pose. The v1.3 pose zeroes the three wrist
# joints (arm_4, arm_5, arm_6). The torso and head poses are version-independent.
# ---------------------------------------------------------------------------

READY_TORSO = np.deg2rad([0.0, 0.0, 0.0, 20.0, 0.0, 0.0])
READY_HEAD = np.deg2rad([0.0, 49.0])  # head_0, head_1

# v1.2 (and earlier) arm ready pose.
READY_RIGHT = np.deg2rad([15.0, -65.0, -15.0, -115.0, 75.0, -65.0, -5.0])
READY_LEFT = np.deg2rad([15.0, 65.0, 15.0, -115.0, -75.0, -65.0, -5.0])
READY_POSE = np.concatenate([READY_TORSO, READY_RIGHT, READY_LEFT])  # (20,)

# v1.3 arm ready pose: wrist joints (arm_4, arm_5, arm_6) are zeroed.
READY_RIGHT_V13 = np.deg2rad([15.0, -65.0, -15.0, -115.0, 0.0, 0.0, 0.0])
READY_LEFT_V13 = np.deg2rad([15.0, 65.0, 15.0, -115.0, 0.0, 0.0, 0.0])
READY_POSE_V13 = np.concatenate([READY_TORSO, READY_RIGHT_V13, READY_LEFT_V13])  # (20,)


def ready_pose_for_version(version: str):
    """Return ``(body_pose, right_arm, left_arm, head)`` for a firmware version.

    ``body_pose`` is the 20-DOF [torso | right arm | left arm] vector. v1.3 uses
    the wrist-zeroed arm pose; every other version uses the v1.2 pose.
    """
    if (version or "").strip() == "1.3":
        return READY_POSE_V13, READY_RIGHT_V13, READY_LEFT_V13, READY_HEAD
    return READY_POSE, READY_RIGHT, READY_LEFT, READY_HEAD
