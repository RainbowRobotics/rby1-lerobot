"""The SpaceMouse package pinned in components.toml works with this plugin (skipped when not installed)."""

from __future__ import annotations

import dataclasses

import pytest

package = pytest.importorskip("lerobot_teleoperator_spacemouse4rby1")

from lerobot_teleoperator_spacemouse4rby1.config_spacemouse4rby1 import SpaceMouse4Rby1Config  # noqa: E402
from lerobot_teleoperator_spacemouse4rby1.rby1_ft import Rby1FT, Rby1FTConfig  # noqa: E402
from lerobot_teleoperator_spacemouse4rby1.spacemouse4rby1 import SpaceMouse4Rby1  # noqa: E402

SHARED = ("use_gripper", "use_joint_impedance", "joint_impedance_arm_stiffness", "joint_impedance_arm_torque_limit",
          "joint_impedance_damping_ratio")


def test_follower_and_teleoperator_agree(tmp_path, monkeypatch) -> None:
    """Its teleoperator bounds the hand target by the follower's gains, also when robot.yaml sets others."""
    path = tmp_path / "robot.yaml"
    path.write_text("robot: {joint_impedance_arm_stiffness: [500, 500, 500, 500, 500, 500, 500], ready_head_deg: [0, 30]}")
    monkeypatch.setenv("RBY1_ROBOT_CONFIG", str(path))
    follower, teleop = Rby1FTConfig(), SpaceMouse4Rby1Config(robot_model="a")
    assert {n: getattr(follower, n) for n in SHARED} == {n: getattr(teleop, n) for n in SHARED}
    assert follower.ready_head_deg == [0.0, 30.0]


def test_its_actions_move_the_follower() -> None:
    config = Rby1FTConfig(address="stub.invalid:1", model="a", version="1.2", use_ft_sensor=False)
    robot = Rby1FT(dataclasses.replace(config, cameras={}))
    names = SpaceMouse4Rby1(SpaceMouse4Rby1Config(robot_model="a")).action_features
    assert set(names) == set(robot.action_features)
    robot.connect()
    try:
        observation = robot.get_observation()
        sent = robot.send_action({name: float(observation[name]) for name in names})
        assert set(sent) == set(names)
    finally:
        robot.disconnect()
