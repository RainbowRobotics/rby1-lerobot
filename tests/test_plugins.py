"""Plugin discovery and CLI-style config parsing against the installed lerobot."""

from __future__ import annotations

import pytest

from dataclasses import dataclass

import draccus
import lerobot.cameras.opencv  # noqa: F401  (registers "opencv"; the lerobot CLIs import it too)
import lerobot.cameras.realsense  # noqa: F401
from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig


def test_plugins_are_registered() -> None:
    assert "rby1" in RobotConfig.get_known_choices()
    assert {"rby1_leader_arm", "rby1_vr"} <= set(TeleoperatorConfig.get_known_choices())


@dataclass
class _Cli:
    robot: RobotConfig
    teleop: TeleoperatorConfig


def _parse(*args: str) -> _Cli:
    return draccus.parse(config_class=_Cli, args=list(args))


def test_parse_readme_teleoperate_args() -> None:
    cfg = _parse(
        "--robot.type=rby1",
        "--robot.address=192.168.30.1:50051",
        '--robot.cameras={"front": {"type": "intelrealsense", "serial_number_or_name": "XXXXXXXXX",'
        ' "fps": 30, "width": 640, "height": 480},'
        ' "right": {"type": "opencv", "index_or_path": 0, "fps": 30, "width": 640, "height": 480}}',
        "--teleop.type=rby1_leader_arm",
    )
    assert cfg.robot.type == "rby1"
    assert cfg.robot.address == "192.168.30.1:50051"
    assert cfg.robot.cameras["front"].type == "intelrealsense"
    assert cfg.robot.cameras["front"].width == 640
    assert cfg.robot.cameras["right"].type == "opencv"
    assert cfg.teleop.type == "rby1_leader_arm"


def test_parse_vr_teleop_ee_mode() -> None:
    cfg = _parse("--robot.type=rby1", "--robot.action_mode=ee", "--teleop.type=rby1_vr")
    assert cfg.robot.action_mode == "ee"
    assert cfg.teleop.type == "rby1_vr"


def test_unsupported_options_are_rejected() -> None:
    import pytest
    from lerobot_robot_rby1 import Rby1Config
    from lerobot_teleoperator_rby1 import Rby1LeaderArmConfig

    with pytest.raises(ValueError, match="ub"):
        Rby1Config(model="ub")
    with pytest.raises(ValueError, match="torso_target_deg"):
        Rby1LeaderArmConfig(use_torso=True, torso_target_deg=[0.0] * 5)


def test_leader_arm_outputs_fixed_torso_target() -> None:
    """With use_torso the leader arm emits every key the robot's joint action needs."""
    import numpy as np
    from lerobot_robot_rby1 import Rby1, Rby1Config
    from lerobot_robot_rby1.constants import READY_TORSO
    from lerobot_teleoperator_rby1 import Rby1LeaderArm, Rby1LeaderArmConfig

    robot = Rby1(Rby1Config(address="stub.invalid:1", use_torso=True))
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(use_torso=True))
    assert list(leader.action_features) == list(robot.action_features)
    assert list(leader.action_features)[:6] == [f"torso_{i}.pos" for i in range(6)]

    leader._setup = leader._prepare_leader_arm(leader._config, None)  # what connect() decides
    leader._is_connected = True  # get_action only reads the shared state
    action = leader.get_action()
    assert list(action) == list(robot.action_features)
    assert [action[f"torso_{i}.pos"] for i in range(6)] == pytest.approx(list(READY_TORSO))

    custom = Rby1LeaderArm(Rby1LeaderArmConfig(use_torso=True, torso_target_deg=[0, 10, -20, 30, 0, 0]))
    custom._setup = custom._prepare_leader_arm(custom._config, None)
    custom._is_connected = True
    assert custom.get_action()["torso_3.pos"] == pytest.approx(np.deg2rad(30.0))
    # Without use_torso nothing changes.
    assert "torso_0.pos" not in Rby1LeaderArm(Rby1LeaderArmConfig()).action_features
