"""Wrist force/torque readings in the observation (``use_ft_sensor``)."""

from __future__ import annotations

import pytest

from lerobot_robot_rby1 import Rby1, Rby1Config

AXES = ("fx", "fy", "fz", "tx", "ty", "tz")
# What the fake robot reports.
RIGHT = dict(zip((f"right_ft.{a}" for a in AXES), (1.0, 2.0, 3.0, 0.1, 0.2, 0.3)))
LEFT = dict(zip((f"left_ft.{a}" for a in AXES), (-1.0, -2.0, -3.0, -0.1, -0.2, -0.3)))


class _RenamedKeys(Rby1):
    """The SpaceMouse plugin's ``rby1_ft`` overrides this property with its own names."""

    @property
    def _ft_sensor_ft(self) -> dict[str, type]:
        return {f"{side}_ft.{q}_{a}": float for side in ("right", "left") for q in ("force", "torque") for a in "xyz"}


@pytest.mark.parametrize(
    ("robot_class", "options", "expected"),
    [
        (Rby1, {}, RIGHT | LEFT),
        (Rby1, {"use_left_arm": False}, RIGHT),
        (Rby1, {"use_right_arm": False}, LEFT),
        (Rby1, {"use_ft_sensor": False}, {}),
        (
            _RenamedKeys,
            {},
            dict(
                zip(
                    (f"{s}_ft.{q}_{a}" for s in ("right", "left") for q in ("force", "torque") for a in "xyz"),
                    (RIGHT | LEFT).values(),
                )
            ),
        ),
    ],
    ids=["both", "right_only", "left_only", "off", "renamed_keys"],
)
def test_observation_has_the_raw_readings(robot_class, options, expected) -> None:
    config = {"use_ft_sensor": True, "use_gripper": False, "move_to_ready_on_connect": False} | options
    robot = robot_class(Rby1Config(address="stub.invalid:1", model="a", version="1.2", **config))
    robot.connect()
    try:
        obs = robot.get_observation()
    finally:
        robot.disconnect()

    assert {key: value for key, value in obs.items() if "_ft." in key} == expected
    assert list(obs) == list(robot.observation_features)
