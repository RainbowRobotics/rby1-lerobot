"""Mobile-base safety: short hold, clamped velocities, stream re-creation."""

from __future__ import annotations

import math
import time

import pytest
from lerobot_robot_rby1 import Rby1, Rby1Config


@pytest.fixture(scope="module")
def base_robot():
    robot = Rby1(Rby1Config(address="stub.invalid:1", model="a", version="1.2", use_mobile_base=True))
    robot.connect()
    yield robot
    robot.disconnect()


def _action(robot, **base) -> dict[str, float]:
    obs = robot.get_observation()
    action = {k: float(obs[k]) for k in robot.action_features if k in obs}
    action.update({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0, **base})
    return action


def test_base_command_uses_short_hold_time(base_robot) -> None:
    import rby1_sdk as rby

    builder = base_robot._mobility_command(rby, {"x.vel": 0.1}, 0.07)
    header = builder.get("set_command_header")[0]
    assert header.get("set_control_hold_time") == (base_robot._config.mobile_base_hold_time,)


def _sdk_velocity(robot) -> tuple[list[float], float]:
    """(linear, angular) of the last SE2 velocity command the fake SDK received."""
    cbc = robot._robot.last_stream_command.get("set_command")[0]
    linear, angular = cbc.get("set_mobility_command")[0].get("set_velocity")
    return list(linear), angular


def test_base_velocity_is_clamped(base_robot) -> None:
    sent = base_robot.send_action(_action(base_robot, **{"x.vel": 3.0, "y.vel": 4.0, "theta.vel": -900.0}))
    cfg = base_robot._config
    assert (sent["x.vel"] ** 2 + sent["y.vel"] ** 2) ** 0.5 == pytest.approx(cfg.mobile_base_max_linear_velocity)
    assert sent["x.vel"] / sent["y.vel"] == pytest.approx(3.0 / 4.0)
    # The limit is rad/s (the SDK's unit); the returned action is deg/s like the input.
    assert sent["theta.vel"] == pytest.approx(-math.degrees(cfg.mobile_base_max_angular_velocity))
    assert _sdk_velocity(base_robot)[1] == pytest.approx(-cfg.mobile_base_max_angular_velocity)


def test_theta_vel_is_deg_per_s_counter_clockwise(base_robot) -> None:
    """LeRobot mobile-base convention: theta.vel in deg/s, counter-clockwise positive."""
    sent = base_robot.send_action(_action(base_robot, **{"theta.vel": 10.0}))
    assert sent["theta.vel"] == pytest.approx(10.0)
    assert _sdk_velocity(base_robot)[1] == pytest.approx(math.radians(10.0))  # +z (CCW) in rad/s
    base_robot.send_action(_action(base_robot))
    assert _sdk_velocity(base_robot) == ([0.0, 0.0], 0.0)


def _config(**kw) -> Rby1Config:
    return Rby1Config(address="stub.invalid:1", model="a", version="1.2", use_mobile_base=True, **kw)


def test_theta_vel_in_rad_per_s() -> None:
    """theta_vel_unit="rad/s": the action, the clamp and what is recorded are all in rad/s."""
    robot = Rby1(_config(theta_vel_unit="rad/s", move_to_ready_on_connect=False, use_gripper=False))
    robot.connect()
    try:
        sent = robot.send_action(_action(robot, **{"theta.vel": 0.5}))
        assert sent["theta.vel"] == pytest.approx(0.5)
        assert _sdk_velocity(robot)[1] == pytest.approx(0.5)
        limit = robot._config.mobile_base_max_angular_velocity
        sent = robot.send_action(_action(robot, **{"theta.vel": 10.0}))
        assert sent["theta.vel"] == pytest.approx(limit)
        assert _sdk_velocity(robot)[1] == pytest.approx(limit)
    finally:
        robot.disconnect()

    with pytest.raises(ValueError, match="theta_vel_unit"):
        _config(theta_vel_unit="deg")


def _vr_yaw_action() -> tuple[float, float]:
    """(theta.vel of the rby1_vr action, the yaw rate in rad/s it stands for)."""
    from lerobot_teleoperator_rby1 import Rby1VR, Rby1VRConfig

    teleop = Rby1VR(Rby1VRConfig(use_torso=False, use_right_arm=False, use_left_arm=False,
                                 use_gripper=False, use_mobile_base=True))
    teleop._mobile_base._angular = 0.7  # the integrator's steady state for a full stick (rad/s)
    action = teleop._build_action({})
    assert set(action) == {"x.vel", "y.vel", "theta.vel"}
    return action["theta.vel"], teleop._mobile_base.velocity[1]


def _wholebody_yaw_action() -> tuple[float, float]:
    import numpy as np
    from lerobot_teleoperator_rby1 import Rby1VRWholebody, Rby1VRWholebodyConfig
    from lerobot_teleoperator_rby1.wb_retarget import Targets

    pose = np.eye(4)
    targets = Targets(T_t5=pose, T_hand={"right": pose, "left": pose},
                      q_ns={"right": np.zeros(7), "left": np.zeros(7)}, head=np.zeros(2),
                      base_v=np.zeros(2), base_w=0.7, closed={"right": False, "left": False}, info={})
    teleop = Rby1VRWholebody(Rby1VRWholebodyConfig())
    return teleop._build_action(targets)["theta.vel"], targets.base_w


@pytest.mark.parametrize("yaw_action", [_vr_yaw_action, _wholebody_yaw_action], ids=["rby1_vr", "rby1_vr_wholebody"])
def test_vr_teleops_send_the_unit_the_robot_takes(yaw_action, tmp_path, monkeypatch) -> None:
    theta, angular = yaw_action()  # no robot in this process, no robot.yaml
    assert theta == pytest.approx(math.degrees(angular))

    # A robot of its own process (e.g. a remote robot): the unit comes from robot.yaml.
    robot_yaml = tmp_path / "robot.yaml"
    robot_yaml.write_text("robot:\n  theta_vel_unit: rad/s\n")
    monkeypatch.setenv("RBY1_ROBOT_CONFIG", str(robot_yaml))
    theta, angular = yaw_action()
    assert theta == pytest.approx(angular)

    # The robot of this process decides, whatever the file says.
    Rby1(_config(theta_vel_unit="deg/s"))
    theta, angular = yaw_action()
    assert theta == pytest.approx(math.degrees(angular))
    Rby1(_config(theta_vel_unit="rad/s"))
    theta, angular = yaw_action()
    assert theta == pytest.approx(angular)


def test_stream_is_recreated_after_a_stall(base_robot) -> None:
    base_robot.send_action(_action(base_robot, **{"x.vel": 0.1}))
    old_stream = base_robot._stream
    time.sleep(base_robot._config.mobile_base_hold_time + 0.2)  # the base command finishes
    base_robot.send_action(_action(base_robot))
    assert base_robot._stream is not old_stream
