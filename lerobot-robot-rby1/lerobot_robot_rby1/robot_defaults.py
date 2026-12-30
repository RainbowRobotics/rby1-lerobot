"""Option defaults of the robot this computer drives.

What differs from robot to robot (cameras, ready pose, gains) is kept out of the
code, in ``~/.config/rby1_lerobot/robot.yaml`` (or the file ``RBY1_ROBOT_CONFIG``
names)::

    robot:                      # defaults of --robot.<option>, for every command
      ready_head_deg: [0, 49]
      cameras:
        front: {type: intelrealsense, serial_number_or_name: "...", fps: 30, width: 640, height: 480}
    legacy_client:              # on top of it, for the old policy-client commands only
      joint_impedance_right_arm_stiffness: [150, 150, 150, 150, 150, 150, 40]

An option given on the command line always wins, and a robot type derived from ``rby1`` keeps
its own value of an option that it redefines. Without the file nothing changes.
"""

from __future__ import annotations

import dataclasses
import os
import typing
from pathlib import Path
from typing import Any

import draccus
import yaml

DEFAULT_PATH = Path("~/.config/rby1_lerobot/robot.yaml")
SECTIONS = ("robot", "legacy_client")
# A value for both arms replaces per-arm values that rank below it.
_PER_ARM = {
    "joint_impedance_arm_stiffness": (
        "joint_impedance_right_arm_stiffness",
        "joint_impedance_left_arm_stiffness",
    ),
}

# Section and built-in values of the command that is running (see set_command_defaults).
_command: tuple[str, dict[str, Any]] | None = None


def set_command_defaults(section: str, values: dict[str, Any]) -> None:
    """For this process, put ``values`` and then the file's ``section`` on top of its ``robot`` section."""
    global _command
    _command = (section, values)


def config_path() -> Path:
    return Path(os.environ.get("RBY1_ROBOT_CONFIG") or DEFAULT_PATH).expanduser()


def _read_file() -> dict[str, dict[str, Any]]:
    path = config_path()
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not all(isinstance(v, dict | None) for v in data.values()):
        raise ValueError(f"{path} must hold the sections {', '.join(SECTIONS)} with 'option: value' lines.")
    if unknown := set(data) - set(SECTIONS):
        raise ValueError(f"{path} has unknown sections {sorted(unknown)}; expected {', '.join(SECTIONS)}.")
    return {section: values or {} for section, values in data.items()}


def _layers() -> list[tuple[str, dict[str, Any]]]:
    """``(source, {option: value})``, lowest priority first."""
    data, path = _read_file(), config_path()
    layers = [(f"{path} [robot]", data.get("robot", {}))]
    if _command is not None:
        section, values = _command
        layers += [(f"built-in {section} values", values), (f"{path} [{section}]", data.get(section, {}))]
    return [(source, values) for source, values in layers if values]


def defaults_for(config_cls: type, given: set[str]) -> dict[str, Any]:
    """Values for the options of ``config_cls`` that were not ``given``."""
    hints = typing.get_type_hints(config_cls)
    options = {f.name for f in dataclasses.fields(config_cls) if "renamed_to" not in f.metadata}
    merged: dict[str, Any] = {}

    def drop_per_arm(names: Any) -> None:
        for name in names:
            for arm in _PER_ARM.get(name, ()):
                merged.pop(arm, None)

    for source, values in _layers():
        if unknown := set(values) - options:
            raise ValueError(f"{source}: no such robot options: {', '.join(sorted(unknown))}")
        drop_per_arm(values)
        for name, value in values.items():
            try:
                merged[name] = draccus.decode(hints[name], value)
            except Exception as exc:
                raise ValueError(f"{source}: cannot read {name}: {exc}") from exc
    drop_per_arm(given)
    return {name: value for name, value in merged.items() if name not in given}


def describe() -> list[str]:
    """One line per source of defaults, for the log."""
    return [f"{source}: {', '.join(values)}" for source, values in _layers()]
