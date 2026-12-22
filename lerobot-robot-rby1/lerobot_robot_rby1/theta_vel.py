"""Unit of the base yaw rate in actions and datasets (``theta.vel``).

LeRobot's convention is deg/s. Datasets and policies made with plugin 0.3.x or
the whole-body branch hold rad/s, so the robot takes either
(``Rby1Config.theta_vel_unit``). The RB-Y1 VR teleoperators produce ``theta.vel``
themselves and send the unit the robot of the same process expects, so the two
cannot disagree.
"""

from __future__ import annotations

import math

DEG_PER_S = "deg/s"
RAD_PER_S = "rad/s"
UNITS = (DEG_PER_S, RAD_PER_S)

_robot_unit: str | None = None


def set_robot_unit(unit: str) -> None:
    """Called by the robot of this process when it is created."""
    global _robot_unit
    _robot_unit = unit


def robot_unit() -> str:
    """Unit the robot takes: that of the robot in this process, else the one in robot.yaml, else deg/s."""
    if _robot_unit is not None:
        return _robot_unit
    from . import robot_defaults
    from .config_rby1 import Rby1Config

    return robot_defaults.defaults_for(Rby1Config, set()).get("theta_vel_unit", DEG_PER_S)


def to_rad(value: float, unit: str) -> float:
    return math.radians(value) if unit == DEG_PER_S else float(value)


def from_rad(value: float, unit: str) -> float:
    return math.degrees(value) if unit == DEG_PER_S else float(value)
