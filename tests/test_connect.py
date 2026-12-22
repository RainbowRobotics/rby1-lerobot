"""connect()/disconnect() robustness against the fake SDK."""

from __future__ import annotations

import numpy as np
import pytest
import rby1_sdk as rby
from lerobot_robot_rby1 import Rby1, Rby1Config
from lerobot_robot_rby1 import gripper as gripper_mod


def _calls_since(n: int) -> list[str]:
    return [c[0] for c in rby.CALL_LOG[n:]]


def _robot(**kw) -> Rby1:
    return Rby1(Rby1Config(address="stub.invalid:1", model="a", version="1.2", **kw))


def test_failed_gripper_ping_rolls_back(monkeypatch) -> None:
    monkeypatch.setattr(rby.DynamixelBus, "ping", lambda self, dev_id: False)
    monkeypatch.setattr(gripper_mod, "GRIPPER_PING_TIMEOUT_S", 0.3)
    robot = _robot()
    n = len(rby.CALL_LOG)
    with pytest.raises(RuntimeError, match="ping"):
        robot.connect()
    calls = _calls_since(n)
    assert "disable_control_manager" in calls
    assert ("set_tool_flange_output_voltage", ("right", 0), {}) in rby.CALL_LOG[n:]
    assert not robot.is_connected
    assert robot._robot is None


def test_gripper_ping_is_retried(monkeypatch) -> None:
    attempts = {"n": 0}

    def flaky_ping(self, dev_id):
        attempts["n"] += 1
        return attempts["n"] > 3  # boots after a few tries

    monkeypatch.setattr(rby.DynamixelBus, "ping", flaky_ping)
    robot = _robot(move_to_ready_on_connect=False)
    robot.connect()
    robot.disconnect()
    assert attempts["n"] > 3


def test_disconnect_cancels_stream_before_disabling(monkeypatch) -> None:
    robot = _robot(move_to_ready_on_connect=False, use_gripper=False)
    robot.connect()
    order: list[str] = []
    monkeypatch.setattr(robot._stream, "cancel", lambda: order.append("cancel"))
    real_disable = robot._robot.disable_control_manager
    monkeypatch.setattr(
        robot._robot, "disable_control_manager", lambda: (order.append("disable"), real_disable())[1]
    )
    robot.disconnect()
    assert order == ["cancel", "disable"]


@pytest.mark.parametrize("action_mode", ["joint", "ee"])
def test_disconnect_leaves_the_control_manager_idle(action_mode) -> None:
    """The cancelled stream's command ends a moment after the cancel, and the core
    refuses to disable until then (the fake does the same): disconnect waits."""
    robot = _robot(move_to_ready_on_connect=False, use_gripper=False, action_mode=action_mode)
    robot.connect()
    fake = robot._robot
    obs = robot.get_observation()
    robot.send_action({key: float(obs[key]) for key in robot.action_features})
    assert fake.get_control_manager_state().control_state == rby.ControlManagerState.ControlState.Executing
    robot.disconnect()
    assert fake.get_control_manager_state().state == rby.ControlManagerState.State.Idle


def test_disconnect_does_not_cancel_controls() -> None:
    """Only connect() takes over another client's command; disconnect just waits for its own stream."""
    robot = _robot(move_to_ready_on_connect=False, use_gripper=False)
    robot.connect()
    obs = robot.get_observation()
    robot.send_action({key: float(obs[key]) for key in robot.action_features})
    n = len(rby.CALL_LOG)
    robot.disconnect()
    assert "cancel_control" not in _calls_since(n)


def test_ready_pose_failure_fails_connect(monkeypatch) -> None:
    monkeypatch.setattr(rby.FakeRobot, "wait_for_control_ready", lambda self, timeout_ms: False)
    robot = _robot(use_gripper=False)
    with pytest.raises(RuntimeError, match="move_to_ready_pose"):
        robot.connect()
    assert not robot.is_connected


def test_gripper_read_failure_keeps_last_position(monkeypatch) -> None:
    robot = _robot(move_to_ready_on_connect=False)
    robot.connect()
    try:
        good = robot._gripper.get_positions()
        monkeypatch.setattr(rby.DynamixelBus, "group_fast_sync_read_encoder", lambda self, ids: None)
        np.testing.assert_array_equal(robot._gripper.get_positions(), good)
    finally:
        robot.disconnect()


def test_gripper_max_open_limits_the_open_position() -> None:
    """max_open=0.5: "open" is half the homed range (the fake homes to 0.0 .. 1.2 rad)."""
    robot = _robot(move_to_ready_on_connect=False, gripper_max_open=0.5, cameras={})
    robot.connect()
    try:
        bus = robot._gripper._bus
        assert np.allclose(robot._gripper._open_rad, 0.6) and np.allclose(robot._gripper._close_rad, 1.2)
        assert np.allclose(list(bus._enc.values()), 0.6)  # moved off the mechanical limit after homing
        obs = robot.get_observation()
        assert obs["right_gripper_0.pos"] == 1.0  # dataset convention: 1.0 = open
        action = {k: float(v) for k, v in obs.items() if k in robot.action_features}
        action["left_gripper_0.pos"] = 0.0
        robot.send_action(action)
        assert np.isclose(bus._enc[1], 1.2) and np.isclose(bus._enc[0], 0.6)
    finally:
        robot.disconnect()

    with pytest.raises(ValueError):
        _robot(gripper_max_open=0.0)


def test_power_on_with_the_control_manager_left_enabled(monkeypatch) -> None:
    """A power change while the control manager is enabled raises a MajorFault: disable it first."""
    monkeypatch.setenv("RBY1_FAKE_CM_ENABLED", "1")
    rby.CALL_LOG.clear()
    robot = _robot(move_to_ready_on_connect=False, use_gripper=False, cameras={})
    robot.connect()
    robot.disconnect()
    calls = [name for name, *_ in rby.CALL_LOG]
    assert calls.index("disable_control_manager") < calls.index("power_on")

    monkeypatch.setattr(rby.FakeRobot, "disable_control_manager", lambda self: False)
    rby.CALL_LOG.clear()
    robot = _robot(move_to_ready_on_connect=False, use_gripper=False, cameras={})
    with pytest.raises(RuntimeError, match="before power on"):
        robot.connect()
    assert "power_on" not in [name for name, *_ in rby.CALL_LOG]


@pytest.mark.parametrize("enabled_only", [False, True])
def test_ready_pose_of_a_disabled_arm(enabled_only) -> None:
    """ready_pose_enabled_arms_only leaves the disabled arm where it is; the default moves both."""
    robot = _robot(use_right_arm=False, use_right_gripper=False, move_to_ready_on_connect=False, cameras={},
                   ready_pose_enabled_arms_only=enabled_only)
    robot.connect()
    try:
        model = robot._model
        robot._robot._q[model.right_arm_idx] = 0.3
        robot._robot._q[model.left_arm_idx] = 0.3
        robot.move_to_ready_pose()
        q = robot._robot._q
        assert np.allclose(q[model.torso_idx], robot._ready_body[:6])
        assert np.allclose(q[model.left_arm_idx], robot._ready_body[13:])
        assert np.allclose(q[model.right_arm_idx], 0.3 if enabled_only else robot._ready_body[6:13])
    finally:
        robot.disconnect()
