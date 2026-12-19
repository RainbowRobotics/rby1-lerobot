"""Which leader arm model (URDF folder) is attached, where its URDF is, and its defaults.

RB-Y1 ships two leader arms with the same 14 joint names and order:

* ``leader_arm``     -- the original wrist.
* ``leader_arm_ypr`` -- the YPR wrist (robot version v1.3 / v1.4, any model). Its URDF has passive
  parallelogram joints with ``<mimic>``; rby1-sdk welds them (``in_model_type="fixed"``),
  so it loads with the same 14 DOF.

The rule "robot (model, version) -> leader arm model" lives in rby1-sdk
(``rby1_sdk.upc.select_leader_arm_model``), shared by the SDK examples, the web
QC and this plugin. It ships in the same release as the ``leader_arm_ypr`` model, so its
presence is the feature test: an older SDK never gets the YPR model from here.
"""

from __future__ import annotations

import importlib.resources
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

from .constants import ARM_DOF, leader_init_pose_for_version

logger = logging.getLogger(__name__)

LEADER_ARM = "leader_arm"
LEADER_ARM_YPR = "leader_arm_ypr"
AUTO = "auto"
LEADER_ARM_MODELS: tuple[str, ...] = (LEADER_ARM, LEADER_ARM_YPR)
LEADER_ARM_MODEL_CHOICES: tuple[str, ...] = (AUTO, *LEADER_ARM_MODELS)

URDF_FILE_NAME = "model.urdf"
# Source checkout of rby1-sdk in the home directory (the UPC default layout).
HOME_SDK_MODELS_DIR = "~/rby1-sdk/models"

OLD_SDK_YPR_ERROR = (
    "leader_arm_ypr needs an rby1-sdk that ships the leader_arm_ypr model "
    "(rby1_sdk.upc.select_leader_arm_model); the installed rby1-sdk is older. "
    "Upgrade rby1-sdk."
)


def _old_sdk_robot_ships_ypr_error(reason: str) -> str:
    """Refusal for "auto" on a robot that ships leader_arm_ypr while rby1-sdk predates that model."""
    return (
        f"The robot ({reason}) ships with the YPR wrist leader arm ({LEADER_ARM_YPR}), but the "
        "installed rby1-sdk is older than that model (no rby1_sdk.upc.select_leader_arm_model). "
        "Upgrade rby1-sdk. If this robot really has the original leader arm, "
        f"pass --teleop.leader_arm_model={LEADER_ARM}."
    )


_LEADER_DOF = 2 * ARM_DOF


@dataclass(frozen=True)
class LeaderArmModelSelection:
    """The chosen model folder and why; ``fallback`` means auto could not decide."""

    model: str
    reason: str
    fallback: bool = False


# --------------------------------------------------------------------------- #
# Model selection
# --------------------------------------------------------------------------- #
def sdk_upc() -> ModuleType | None:
    """``rby1_sdk.upc``, or None when rby1-sdk is not installed."""
    try:
        import rby1_sdk
    except ImportError:
        return None
    return getattr(rby1_sdk, "upc", None)


def sdk_selects_leader_arm_model(upc: ModuleType | None = None) -> bool:
    """True when the installed rby1-sdk selects the leader arm model (and therefore ships leader_arm_ypr)."""
    upc = sdk_upc() if upc is None else upc
    return callable(getattr(upc, "select_leader_arm_model", None))


def select_leader_arm_model(
    requested: str,
    robot_model_name: str | None,
    robot_model_version: str | None,
) -> LeaderArmModelSelection:
    """Explicit model > auto from the robot's raw ``get_robot_info()`` strings > ``leader_arm``.

    ``robot_model_name`` / ``robot_model_version`` are the robot's own strings
    (e.g. ``"M"``, ``"v1.3"``); both None means no robot information. Raises
    ``ValueError`` for an unknown name, and when the installed rby1-sdk predates
    ``leader_arm_ypr`` but it is requested explicitly or "auto" finds a robot that ships with it.
    """
    # rby1-sdk's select_leader_arm_model compares names case-sensitively ("AUTO" throws); the
    # plugin has always accepted any case, so it normalises before asking the SDK.
    requested = (requested or AUTO).strip().lower()
    if requested not in LEADER_ARM_MODEL_CHOICES:
        raise ValueError(f"leader arm model must be one of {LEADER_ARM_MODEL_CHOICES}, got {requested!r}.")
    has_info = robot_model_name is not None or robot_model_version is not None

    upc = sdk_upc()
    if sdk_selects_leader_arm_model(upc):
        if requested != AUTO or not has_info:
            selection = upc.select_leader_arm_model(requested, None)
        else:
            selection = upc.resolve_leader_arm_model(robot_model_name or "", robot_model_version or "")
        return _known_model(LeaderArmModelSelection(str(selection.model), str(selection.reason), bool(selection.fallback)))

    # rby1-sdk without the selector predates leader_arm_ypr: the plugin does not run that arm on it.
    if requested == LEADER_ARM_YPR:
        raise ValueError(OLD_SDK_YPR_ERROR)
    if requested == LEADER_ARM:
        return LeaderArmModelSelection(LEADER_ARM, "explicit")
    if not has_info:
        return LeaderArmModelSelection(LEADER_ARM, "auto: no robot info", fallback=True)
    local = _resolve_without_sdk(robot_model_name or "", robot_model_version or "")
    if local.model == LEADER_ARM_YPR:
        # Every robot in that table ships with the YPR arm, so falling back to leader_arm would run
        # its init pose (J6_Wrist_Yaw2_R -90 deg, J13_Wrist_Yaw2_L +90 deg) into the YPR wrist's
        # +-85 deg stop. Refused before 12V; an explicit leader_arm stays possible for a swapped arm.
        raise ValueError(_old_sdk_robot_ships_ypr_error(local.reason.removeprefix("auto: ")))
    # Same fallbacks as the SDK (an M without a usable version may carry the YPR arm), so the
    # warning does not depend on which rby1-sdk is installed.
    return LeaderArmModelSelection(
        LEADER_ARM, f"{local.reason} (rby1-sdk without leader arm model selection)", local.fallback
    )


def _known_model(selection: LeaderArmModelSelection) -> LeaderArmModelSelection:
    """Refuse a model a newer rby1-sdk knows but this plugin has no defaults (offsets, barrier) for."""
    if selection.model not in LEADER_ARM_MODELS:
        raise ValueError(
            f"rby1-sdk chose the leader arm model {selection.model!r} ({selection.reason}), which this "
            f"version of the plugin does not know (it knows {LEADER_ARM_MODELS}). Upgrade "
            "lerobot-teleoperator-rby1, or pass --teleop.leader_arm_model with the attached leader arm."
        )
    return selection


def robot_ships_leader_arm_ypr(robot_model_name: str | None, robot_model_version: str | None) -> bool:
    """True when the robot's raw (model, version) is one that ships with leader_arm_ypr."""
    if robot_model_name is None and robot_model_version is None:
        return False
    upc = sdk_upc()
    resolve = getattr(upc, "resolve_leader_arm_model", None) if sdk_selects_leader_arm_model(upc) else None
    if resolve is not None:
        selection = resolve(robot_model_name or "", robot_model_version or "")
    else:
        selection = _resolve_without_sdk(robot_model_name or "", robot_model_version or "")
    return selection.model == LEADER_ARM_YPR and not selection.fallback


# Mirror of rby1_sdk.upc.resolve_leader_arm_model (src/upc/leader_arm_model.cpp), only used when
# the installed rby1-sdk predates it: same normalisation, check order, table and fallbacks.
# The C++ side works on bytes in the "C" locale, so everything here is ASCII-only: std::isspace
# trims " \t\n\v\f\r" (str.strip() would also trim U+00A0, U+3000, ...), std::toupper/tolower map
# a-z only, std::regex \d is 0-9 (Python's \d also matches U+0661, U+FF11, ...), libstdc++'s
# ECMAScript "." stops at \n and \r, and std::from_chars into int rejects numbers past INT32_MAX.
_ASCII_WHITESPACE = " \t\n\v\f\r"
_ASCII_TO_UPPER = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_ASCII_TO_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)(\.\d+)?([-+][^\n\r]*)?", re.ASCII)
_INT32_MAX = 2**31 - 1
_KNOWN_ROBOT_MODEL_NAMES = ("A", "M", "UB")
# (major, minor) of the robot versions that ship with leader_arm_ypr, whatever the robot model.
_YPR_ROBOT_VERSIONS = {(1, 3), (1, 4)}


def _parse_robot_model_version(version: str) -> tuple[int, int] | None:
    """(major, minor) of an ASCII-trimmed version string, or None when the SDK calls it malformed."""
    match = _VERSION_RE.fullmatch(version.strip(_ASCII_WHITESPACE).translate(_ASCII_TO_LOWER))
    if match is None:
        return None
    major, minor = _parse_int32(match.group(1)), _parse_int32(match.group(2))
    if major is None or minor is None:
        return None
    return major, minor


def _parse_int32(digits: str) -> int | None:
    """An ASCII digit run as std::from_chars into int reads it: leading zeros are fine, past INT32_MAX is None."""
    # int() refuses runs longer than sys.get_int_max_str_digits() (4300), which from_chars reads;
    # any run with more than 10 significant digits is past INT32_MAX anyway.
    significant = digits.lstrip("0") or "0"
    if len(significant) > len(str(_INT32_MAX)):
        return None
    value = int(significant)
    return value if value <= _INT32_MAX else None


def _resolve_without_sdk(robot_model_name: str, robot_model_version: str) -> LeaderArmModelSelection:
    name = robot_model_name.strip(_ASCII_WHITESPACE).translate(_ASCII_TO_UPPER)
    if name not in _KNOWN_ROBOT_MODEL_NAMES:
        return LeaderArmModelSelection(LEADER_ARM, f"auto: unknown robot model name '{robot_model_name}'", True)
    if not robot_model_version.strip(_ASCII_WHITESPACE):
        return LeaderArmModelSelection(LEADER_ARM, "auto: robot reports no model version", True)
    version = _parse_robot_model_version(robot_model_version)
    if version is None:
        return LeaderArmModelSelection(
            LEADER_ARM, f"auto: malformed robot model version '{robot_model_version}'", True
        )
    major, minor = version
    label = f"auto: {name} v{major}.{minor}"
    if (major, minor) in _YPR_ROBOT_VERSIONS:
        return LeaderArmModelSelection(LEADER_ARM_YPR, label)
    if (name, major, minor) == ("M", 1, 0):
        return LeaderArmModelSelection(LEADER_ARM, f"{label} may be an unversioned build", True)
    return LeaderArmModelSelection(LEADER_ARM, label)


def model_of_urdf(path: str, has_mimic: bool) -> LeaderArmModelSelection:
    """The model a URDF given by path is for: its folder name and its ``<mimic>`` joints.

    Only the YPR wrist has passive ``<mimic>`` joints, so either sign of YPR wins: the
    YPR defaults (no wrist offset, narrower barrier) and the old-SDK refusal are the safe
    side. A folder name that contradicts the URDF is a fallback (logged as a warning).
    """
    folder = Path(path).parent.name
    if folder not in LEADER_ARM_MODELS:
        if has_mimic:
            return LeaderArmModelSelection(LEADER_ARM_YPR, "URDF path: the URDF has <mimic> joints")
        return LeaderArmModelSelection(LEADER_ARM, "URDF path: no <mimic> joints")
    if (folder == LEADER_ARM_YPR) == has_mimic:
        return LeaderArmModelSelection(folder, f"URDF path: folder '{folder}'")
    content = "has <mimic> joints" if has_mimic else "has no <mimic> joints"
    return LeaderArmModelSelection(
        LEADER_ARM_YPR, f"URDF path: folder '{folder}' but the URDF {content}; taken as {LEADER_ARM_YPR}", True
    )


# --------------------------------------------------------------------------- #
# URDF lookup
# --------------------------------------------------------------------------- #
def find_leader_arm_urdf(model: str, models_dir: str | None = None) -> str:
    """``models/<model>/model.urdf``, first found of:

    ``models_dir`` -> the rby1-sdk package (``rby1_sdk.upc.leader_arm_model_path``)
    -> an rby1-sdk source checkout -> ``~/rby1-sdk/models``. Raises
    ``FileNotFoundError`` listing every path tried.
    """
    tried: list[str] = []

    def found(candidate: str | os.PathLike) -> bool:
        tried.append(str(candidate))
        return os.path.isfile(candidate)

    if models_dir:
        candidate = Path(models_dir).expanduser() / model / URDF_FILE_NAME
        if found(candidate):
            return str(candidate)

    upc = sdk_upc()
    model_path = getattr(upc, "leader_arm_model_path", None)
    if callable(model_path):
        try:
            return str(model_path(model))
        except FileNotFoundError as exc:
            tried.append(f"rby1_sdk.upc.leader_arm_model_path({model!r}): {exc}")

    for root in _sdk_checkout_roots():
        candidate = root / "models" / model / URDF_FILE_NAME
        if found(candidate):
            return str(candidate)

    candidate = Path(HOME_SDK_MODELS_DIR).expanduser() / model / URDF_FILE_NAME
    if found(candidate):
        return str(candidate)

    raise FileNotFoundError(
        f"Could not find the {model} URDF (models/{model}/{URDF_FILE_NAME}). Looked in: "
        f"{'; '.join(tried)}. Install an rby1-sdk that ships it, pass "
        "--teleop.leader_arm_models_dir=<rby1-sdk checkout>/models or "
        "--teleop.leader_arm_model_path=<path>."
    )


def _sdk_checkout_roots() -> list[Path]:
    """rby1-sdk source checkouts the imported package lives in (editable installs).

    Only a directory with ``pyproject.toml`` and ``models/leader_arm`` counts: a bare
    ``<package>/../models`` would also match an unrelated ``site-packages/models``.
    """
    try:
        package_root = Path(str(importlib.resources.files("rby1_sdk")))
    except (ImportError, TypeError):
        return []
    return [
        root
        for root in (package_root.parent, package_root.parent.parent)  # rby1_sdk/ or python/rby1_sdk/
        if (root / "pyproject.toml").is_file() and (root / "models" / LEADER_ARM).is_dir()
    ]


# --------------------------------------------------------------------------- #
# URDF joint limits
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LeaderArmUrdf:
    """The 14 actuated joints of a leader arm URDF in leader order (right J0..J6, left J7..J13)."""

    path: str
    joint_names: tuple[str, ...]
    lower: np.ndarray  # rad
    upper: np.ndarray  # rad
    has_mimic: bool


_JOINT_INDEX_RE = re.compile(r"^J(\d+)_")
_MOVING_JOINT_TYPES = ("revolute", "continuous", "prismatic")


def read_leader_arm_urdf(path: str) -> LeaderArmUrdf:
    """Parse the actuated joints (``J<index>_...``, no ``<mimic>``) and their ``<limit>``."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"Could not read the leader arm URDF '{path}': {exc}") from exc

    names: list[str | None] = [None] * _LEADER_DOF
    lower = np.full(_LEADER_DOF, -math.inf)
    upper = np.full(_LEADER_DOF, math.inf)
    has_mimic = False
    for joint in root.iter("joint"):
        if joint.get("type") not in _MOVING_JOINT_TYPES:
            continue
        if joint.find("mimic") is not None:
            has_mimic = True  # passive: follows an actuated joint, no limit of its own to check
            continue
        name = joint.get("name", "")
        match = _JOINT_INDEX_RE.match(name)
        if match is None or not 0 <= int(match.group(1)) < _LEADER_DOF:
            continue
        index = int(match.group(1))
        names[index] = name
        limit = joint.find("limit")
        if joint.get("type") != "continuous" and limit is not None:
            lower[index] = float(limit.get("lower", -math.inf))
            upper[index] = float(limit.get("upper", math.inf))

    missing = [f"J{i}" for i, name in enumerate(names) if name is None]
    if missing:
        raise ValueError(
            f"The leader arm URDF '{path}' has no actuated joint(s) {missing}; a leader arm URDF "
            "names its 14 actuated joints J0_..J13_ (right J0-J6, left J7-J13)."
        )
    return LeaderArmUrdf(path, tuple(names), lower, upper, has_mimic)  # type: ignore[arg-type]


def check_init_pose_in_urdf(
    urdf: LeaderArmUrdf,
    model: str,
    right_init_q_deg: list[float],
    left_init_q_deg: list[float],
    version: str,
) -> None:
    """Refuse an init pose the leader arm cannot reach (it would drive a joint into its stop).

    Runs before the 12V rail is switched on, so nothing moves on failure.
    """
    init = np.deg2rad(np.concatenate([right_init_q_deg, left_init_q_deg]))
    tolerance = 1e-6
    outside = np.flatnonzero((init < urdf.lower - tolerance) | (init > urdf.upper + tolerance))
    if outside.size == 0:
        return
    joints = "; ".join(
        f"{urdf.joint_names[i]} = {np.rad2deg(init[i]):.1f} deg, limit "
        f"[{np.rad2deg(urdf.lower[i]):.1f}, {np.rad2deg(urdf.upper[i]):.1f}] deg"
        for i in outside
    )
    raise ValueError(
        f"The leader arm init pose for teleop.version '{version}' is outside the {model} URDF "
        f"joint limits ({urdf.path}): {joints}. Set --teleop.version to the robot's version "
        "(e.g. --teleop.version=1.3 for a v1.3/v1.4 robot with the YPR wrist leader arm), or "
        "pass --teleop.right_init_q_deg / --teleop.left_init_q_deg, or choose the attached "
        "leader arm with --teleop.leader_arm_model."
    )


# --------------------------------------------------------------------------- #
# Model-dependent defaults
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LeaderArmModelDefaults:
    """Config defaults that depend on the leader arm hardware (degrees, leader frame)."""

    # Mechanical zero offset on the last joint of each arm: leader 0 -> robot +offset.
    right_wrist_offset_deg: float
    left_wrist_offset_deg: float
    # Barrier bounds, 14 values: right arm_0..6 then left arm_0..6.
    min_q_deg: tuple[float, ...]
    max_q_deg: tuple[float, ...]


# Table-driven (open/closed): a new leader arm is one new row, not new branches in the teleoperator.
LEADER_ARM_MODEL_DEFAULTS: dict[str, LeaderArmModelDefaults] = {
    # arm_6 bounds are the v1.2 robot limit (+-170 deg) minus the wrist offset, so the leader
    # covers the robot's full range; the servos report multi-turn positions, so past +-180 is valid.
    LEADER_ARM: LeaderArmModelDefaults(
        right_wrist_offset_deg=90.0,
        left_wrist_offset_deg=-90.0,
        min_q_deg=(-180, -60, -15, -150, -180, -90, -260,
                   -180, 35, -105, -150, -180, -90, -80),
        max_q_deg=(180, -35, 105, 1, 180, 110, 80,
                   180, 60, 15, 1, 180, 110, 260),
    ),
    # The YPR wrist has no zero offset, and its URDF limits wrist pitch (J5/J12) to +-50 deg and
    # the last joint (J6/J13) to +-85 deg; the other joints are the same hardware as leader_arm.
    LEADER_ARM_YPR: LeaderArmModelDefaults(
        right_wrist_offset_deg=0.0,
        left_wrist_offset_deg=0.0,
        min_q_deg=(-180, -60, -15, -150, -180, -50, -85,
                   -180, 35, -105, -150, -180, -50, -85),
        max_q_deg=(180, -35, 105, 1, 180, 50, 85,
                   180, 60, 15, 1, 180, 50, 85),
    ),
}


@dataclass(frozen=True)
class LeaderArmSettings:
    """The teleoperator settings once the leader arm model is known (degrees, leader frame)."""

    model: str
    right_wrist_offset_deg: float
    left_wrist_offset_deg: float
    right_init_q_deg: tuple[float, ...]
    left_init_q_deg: tuple[float, ...]
    min_q_deg: tuple[float, ...]
    max_q_deg: tuple[float, ...]


def leader_arm_settings(
    model: str,
    version: str,
    *,
    right_wrist_offset_deg: float | None = None,
    left_wrist_offset_deg: float | None = None,
    right_init_q_deg: list[float] | None = None,
    left_init_q_deg: list[float] | None = None,
    min_q_deg: list[float] | None = None,
    max_q_deg: list[float] | None = None,
) -> LeaderArmSettings:
    """Fill every ``None`` with the default of ``model``; a given value always wins.

    The default init pose is the robot's ready pose for ``version`` with the wrist offset
    subtracted, so the robot lands exactly on its ready pose.
    """
    defaults = LEADER_ARM_MODEL_DEFAULTS[model]
    right_offset = defaults.right_wrist_offset_deg if right_wrist_offset_deg is None else right_wrist_offset_deg
    left_offset = defaults.left_wrist_offset_deg if left_wrist_offset_deg is None else left_wrist_offset_deg
    default_right, default_left = leader_init_pose_for_version(version, right_offset, left_offset)
    return LeaderArmSettings(
        model=model,
        right_wrist_offset_deg=float(right_offset),
        left_wrist_offset_deg=float(left_offset),
        right_init_q_deg=tuple(float(v) for v in (default_right if right_init_q_deg is None else right_init_q_deg)),
        left_init_q_deg=tuple(float(v) for v in (default_left if left_init_q_deg is None else left_init_q_deg)),
        min_q_deg=tuple(float(v) for v in (defaults.min_q_deg if min_q_deg is None else min_q_deg)),
        max_q_deg=tuple(float(v) for v in (defaults.max_q_deg if max_q_deg is None else max_q_deg)),
    )
