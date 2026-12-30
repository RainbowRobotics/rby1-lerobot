"""Option and key names of earlier plugins that must keep working."""

from __future__ import annotations

from dataclasses import dataclass

import draccus
import pytest
from lerobot.robots.config import RobotConfig

from lerobot_robot_rby1 import Rby1Config
from lerobot_robot_rby1 import profile as rprofile


@dataclass
class _Cli:
    robot: RobotConfig


@pytest.mark.parametrize(
    ("option", "field", "value"),
    [
        ("--robot.use_impedance=true", "use_joint_impedance", True),
        ("--robot.torso_impedance=true", "joint_impedance_torso_hold", True),
        ("--robot.startup_ramp_duration=2.0", "joint_startup_ramp_duration", 2.0),
        ("--robot.startup_min_time=1.5", "joint_startup_min_time", 1.5),
    ],
)
def test_old_option_sets_the_current_field(option, field, value, caplog) -> None:
    robot = draccus.parse(_Cli, args=["--robot.type=rby1", option]).robot
    old = option.removeprefix("--robot.").split("=")[0]
    assert getattr(robot, field) == value
    assert getattr(robot, old) is None
    assert f"--robot.{old} is now --robot.{field}" in caplog.text


def test_old_option_can_switch_a_default_off() -> None:
    assert Rby1Config(use_joint_impedance=True, use_impedance=False).use_joint_impedance is False


def test_profile_has_only_current_names() -> None:
    config = rprofile.to_jsonable(Rby1Config(torso_impedance=True))
    assert config["joint_impedance_torso_hold"] is True
    assert not {"use_impedance", "torso_impedance", "startup_ramp_duration", "startup_min_time"} & set(config)


def test_send_action_accepts_bare_joint_names(connected_robot) -> None:
    """Datasets and logs recorded before the .pos suffix use right_arm_0, right_gripper_0, ..."""
    obs = connected_robot.get_observation()
    action = {key: float(obs[key]) for key in connected_robot.action_features}
    action |= {"right_arm_0.pos": 0.1, "left_arm_3.pos": -1.0, "right_gripper_0.pos": 0.25}
    bare = {key.removesuffix(".pos"): value for key, value in action.items()}

    assert connected_robot.send_action(bare) == connected_robot.send_action(action)


def test_pos_name_wins_over_the_bare_one(connected_robot) -> None:
    obs = connected_robot.get_observation()
    action = {key: float(obs[key]) for key in connected_robot.action_features}
    action |= {"right_arm_0.pos": 0.1, "right_arm_0": 0.2}
    assert connected_robot.send_action(action)["right_arm_0.pos"] == pytest.approx(0.1)
