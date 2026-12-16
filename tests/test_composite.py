"""LeRobot's composite teleop drives the RB-Y1 base (keyboard / gamepad base mapping).

``--teleop.type=composite --teleop.base.type=keyboard|gamepad`` maps the device
input to ``x.vel`` / ``y.vel`` (m/s) and ``theta.vel`` (deg/s), then
``HoldUncommandedJointsProcessorStep`` fills every ``.pos`` key no device
commands. The pipeline here has the steps ``make_default_teleop_action_processor``
builds for a composite teleop (building the real one needs keyboard / gamepad
hardware).
"""

from __future__ import annotations

import math

import pytest
from lerobot.processor import (
    GamepadToBaseActionProcessorStep,
    HoldUncommandedJointsProcessorStep,
    KeyboardToBaseActionProcessorStep,
    RobotProcessorPipeline,
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot_robot_rby1 import Rby1, Rby1Config


@pytest.fixture(scope="module")
def base_robot():
    robot = Rby1(Rby1Config(address="stub.invalid:1", model="m", version="1.2", use_mobile_base=True,
                            move_to_ready_on_connect=False))
    robot.connect()
    yield robot
    robot.disconnect()


def _pipeline(robot, mapping) -> RobotProcessorPipeline:
    hold = HoldUncommandedJointsProcessorStep(tuple(k for k in robot.action_features if k.endswith(".pos")))
    return RobotProcessorPipeline(
        steps=[mapping, hold],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )


def _sdk_yaw_rate(robot) -> float:
    cbc = robot._robot.last_stream_command.get("set_command")[0]
    return cbc.get("set_mobility_command")[0].get("set_velocity")[1]


def test_gamepad_base_turns_at_its_angular_speed(base_robot) -> None:
    mapping = GamepadToBaseActionProcessorStep()  # 0.3 m/s, 40 deg/s
    obs = base_robot.get_observation()
    action = _pipeline(base_robot, mapping)(({"delta_x": 0.0, "delta_y": 0.0, "delta_z": 1.0}, obs))

    assert set(action) == set(base_robot.action_features)
    assert all(action[k] == obs[k] for k in base_robot.action_features if k.endswith(".pos"))
    sent = base_robot.send_action(action)
    assert _sdk_yaw_rate(base_robot) == pytest.approx(math.radians(mapping.angular_speed))
    assert sent["theta.vel"] == pytest.approx(mapping.angular_speed)


def test_keyboard_base_turns_at_its_preset_speeds(base_robot) -> None:
    mapping = KeyboardToBaseActionProcessorStep()  # 30 / 60 / 90 deg/s
    pipeline = _pipeline(base_robot, mapping)
    keys = mapping.key_bindings
    obs = base_robot.get_observation()

    base_robot.send_action(pipeline(({keys["rotate_left"]: None}, obs)))
    assert _sdk_yaw_rate(base_robot) == pytest.approx(math.radians(mapping.angular_speeds[0]))

    # The fastest preset (90 deg/s) is above the default 1.4 rad/s limit.
    for _ in mapping.angular_speeds:
        pipeline(({keys["speed_up"]: None}, obs))
        pipeline(({}, obs))
    sent = base_robot.send_action(pipeline(({keys["rotate_right"]: None}, obs)))
    limit = base_robot._config.mobile_base_max_angular_velocity
    assert _sdk_yaw_rate(base_robot) == pytest.approx(-limit)
    assert sent["theta.vel"] == pytest.approx(-math.degrees(limit))

    base_robot.send_action(pipeline(({}, obs)))
    assert _sdk_yaw_rate(base_robot) == 0.0
