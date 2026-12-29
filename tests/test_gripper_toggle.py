"""Per-side grippers: a side is used only if its arm and use_<side>_gripper are on.

A side not in use is never touched, so its motor may be absent. The fake bus
drops one Dynamixel (it never answers a ping and is missing from every encoder
read); the robot must still connect, observe and act, and the teleoperators
must emit exactly the robot's action features.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import rby1_sdk as rby
from lerobot_robot_rby1 import Rby1, Rby1Config, Rby1Gripper
from lerobot_robot_rby1 import profile as rprofile
from lerobot_teleoperator_rby1 import (
    Rby1LeaderArm,
    Rby1LeaderArmConfig,
    Rby1VR,
    Rby1VRConfig,
)

ADDRESS = "stub.invalid:1"
RIGHT_ID, LEFT_ID = 0, 1
# Flags are always passed explicitly: the tests must not depend on the defaults.
BOTH = {"use_right_gripper": True, "use_left_gripper": True}
NO_LEFT = {"use_right_gripper": True, "use_left_gripper": False}
NO_RIGHT = {"use_right_gripper": False, "use_left_gripper": True}


def _motor_absent(monkeypatch, absent_id: int) -> list[int]:
    """Fake bus without one motor; returns the list of every ID the plugin addresses."""
    touched: list[int] = []
    real_read = rby.DynamixelBus.group_fast_sync_read_encoder

    def ping(self, dev_id):
        touched.append(dev_id)
        return dev_id != absent_id

    def read(self, ids):
        touched.extend(ids)
        return [(i, enc) for i, enc in real_read(self, ids) if i != absent_id]

    def recorder(name):
        real = getattr(rby.DynamixelBus, name)

        def wrapped(self, pairs):
            touched.extend(dev_id for dev_id, _ in pairs)
            return real(self, pairs)

        return wrapped

    monkeypatch.setattr(rby.DynamixelBus, "ping", ping)
    monkeypatch.setattr(rby.DynamixelBus, "group_fast_sync_read_encoder", read)
    for name in (
        "group_sync_write_torque_enable",
        "group_sync_write_operating_mode",
        "group_sync_write_send_torque",
        "group_sync_write_send_position",
    ):
        monkeypatch.setattr(rby.DynamixelBus, name, recorder(name))
    return touched


@pytest.fixture
def left_motor_absent(monkeypatch):
    return _motor_absent(monkeypatch, LEFT_ID)


@pytest.fixture
def right_motor_absent(monkeypatch):
    return _motor_absent(monkeypatch, RIGHT_ID)


def _robot(**kw) -> Rby1:
    base = {"address": ADDRESS, "model": "a", "version": "1.2", "cameras": {},
            "move_to_ready_on_connect": False}
    return Rby1(Rby1Config(**{**base, **kw}))


def _flange_calls(n: int) -> list[tuple]:
    return [c[1] for c in rby.CALL_LOG[n:] if c[0] == "set_tool_flange_output_voltage"]


def test_disabled_left_gripper_is_never_touched(left_motor_absent) -> None:
    robot = _robot(**NO_LEFT)
    n = len(rby.CALL_LOG)
    robot.connect()
    try:
        assert "left_gripper_0.pos" not in robot.action_features
        assert "left_gripper_0.pos" not in robot.observation_features
        assert "right_gripper_0.pos" in robot.action_features

        obs = robot.get_observation()
        assert set(robot.observation_features) <= set(obs)
        assert "left_gripper_0.pos" not in obs

        action = {key: float(obs[key]) for key in robot.action_features}
        action["right_gripper_0.pos"] = 0.25
        sent = robot.send_action(action)
        assert set(sent) == set(robot.action_features)
        assert robot.get_observation()["right_gripper_0.pos"] == pytest.approx(0.25)
    finally:
        robot.disconnect()

    assert LEFT_ID not in left_motor_absent
    assert 0 in left_motor_absent  # the right gripper was homed and driven
    flange = _flange_calls(n)
    assert ("right", 12) in flange and ("right", 0) in flange
    assert all(side != "left" for side, _ in flange)


def test_arm_off_leaves_its_gripper_alone(right_motor_absent) -> None:
    """use_right_arm=false alone: the right gripper may be missing (switches at their defaults)."""
    robot = _robot(use_right_arm=False)
    n = len(rby.CALL_LOG)
    robot.connect()
    try:
        assert not any(key.startswith("right_") for key in robot.action_features)
        assert "left_gripper_0.pos" in robot.action_features
        obs = robot.get_observation()
        action = {key: float(obs[key]) for key in robot.action_features}
        action["left_gripper_0.pos"] = 0.25
        sent = robot.send_action(action)
        assert set(sent) == set(robot.action_features)
        assert robot.get_observation()["left_gripper_0.pos"] == pytest.approx(0.25)
    finally:
        robot.disconnect()
    assert RIGHT_ID not in right_motor_absent
    assert LEFT_ID in right_motor_absent
    flange = _flange_calls(n)
    assert ("left", 12) in flange and ("left", 0) in flange
    assert all(side != "right" for side, _ in flange)


def test_left_arm_only_matches_the_unlv_datasets() -> None:
    """Datasets recorded on a left-arm-only robot (flower_unlv_*: 8-D state and action)."""
    names = [f"left_arm_{i}.pos" for i in range(7)] + ["left_gripper_0.pos"]
    robot = _robot(use_right_arm=False, cameras={})
    assert list(robot.action_features) == names
    assert [k for k in robot.observation_features if not k.startswith("observation.images")] == names


def test_absent_left_gripper_fails_connect_when_enabled(left_motor_absent, monkeypatch) -> None:
    from lerobot_robot_rby1 import gripper as gripper_mod

    monkeypatch.setattr(gripper_mod, "GRIPPER_PING_TIMEOUT_S", 0.3)
    with pytest.raises(RuntimeError, match="motor 1"):
        _robot(**BOTH).connect()


def test_both_sides_disabled_skips_the_gripper(left_motor_absent) -> None:
    robot = _robot(use_left_gripper=False, use_right_gripper=False)
    n = len(rby.CALL_LOG)
    robot.connect()
    try:
        assert robot._gripper is None
        assert not any("gripper" in key for key in robot.action_features)
        robot.send_action({k: float(v) for k, v in robot.get_observation().items()
                           if k in robot.action_features})
    finally:
        robot.disconnect()
    assert left_motor_absent == []
    assert _flange_calls(n) == []


def test_gripper_driver_with_one_side(left_motor_absent) -> None:
    gripper = Rby1Gripper(("right",))
    gripper.connect()
    gripper.set_positions(np.array([0.5, 1.0]))
    pos = gripper.get_positions()
    gripper.disconnect()
    assert pos[0] == pytest.approx(0.5) and pos[1] == 0.0
    assert LEFT_ID not in left_motor_absent
    with pytest.raises(ValueError):
        Rby1Gripper(("middle",))


ARM_SIDES = [
    BOTH, NO_LEFT, NO_RIGHT,
    {**BOTH, "use_right_arm": False},
    {**NO_LEFT, "use_left_arm": False},
    {**BOTH, "use_gripper": False},
]


@pytest.mark.parametrize("sides", ARM_SIDES)
def test_leader_arm_matches_the_robot(sides: dict) -> None:
    robot = _robot(**sides)
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**sides))
    assert list(leader.action_features) == list(robot.action_features)
    leader._setup = leader._prepare_leader_arm(leader._config, None)  # what connect() decides
    leader._is_connected = True  # get_action only reads the shared state
    assert list(leader.get_action()) == list(robot.action_features)


@pytest.mark.parametrize("sides", ARM_SIDES)
def test_vr_matches_the_robot(sides: dict) -> None:
    robot = _robot(action_mode="ee", use_torso=True, use_mobile_base=True, **sides)
    vr = Rby1VR(Rby1VRConfig(**sides))
    assert list(vr.action_features) == list(robot.action_features)


def test_profile_without_the_flags_means_both_grippers(tmp_path) -> None:
    """Profiles from before the flags existed load as 'both grippers on'."""
    old = rprofile.build_profile(Rby1Config(address=ADDRESS, cameras={}, **BOTH))
    del old["robot_config"]["use_right_gripper"], old["robot_config"]["use_left_gripper"]
    path = tmp_path / rprofile.PROFILE_FILENAME
    path.write_text(json.dumps(old))
    loaded = rprofile.load_profile(path)
    assert loaded["robot_config"]["use_left_gripper"] is True
    assert loaded["robot_config"]["use_right_gripper"] is True
    assert rprofile.diff_profiles(loaded, rprofile.build_profile(Rby1Config(address=ADDRESS, cameras={}, **BOTH))) == []

    # The flags change the features: a mismatch is an error.
    current = rprofile.build_profile(Rby1Config(address=ADDRESS, cameras={}, **NO_LEFT))
    diffs = rprofile.diff_profiles(loaded, current)
    assert [(d.key, d.severity) for d in diffs] == [("robot_config.use_left_gripper", rprofile.ERROR)]


def test_one_thread_at_a_time_on_the_gripper_line(monkeypatch) -> None:
    """A client reads the positions in one thread while its control loop sends targets."""
    import threading
    import time

    gripper = Rby1Gripper()
    gripper.connect()
    busy, clashes = threading.Lock(), []

    def exclusive(call):
        def wrapped(*args):
            if not busy.acquire(blocking=False):
                clashes.append(call.__name__)
                return call(*args)
            try:
                time.sleep(0.001)
                return call(*args)
            finally:
                busy.release()
        return wrapped

    for name in ("group_fast_sync_read_encoder", "group_sync_write_send_position"):
        monkeypatch.setattr(gripper._bus, name, exclusive(getattr(gripper._bus, name)))
    reader = threading.Thread(target=lambda: [gripper.get_positions() for _ in range(50)])
    reader.start()
    for _ in range(50):
        gripper.set_positions(np.zeros(2))
    reader.join()
    assert clashes == []

    gripper.disconnect()
    gripper.set_positions(np.zeros(2))  # after the disconnect: ignored
    np.testing.assert_array_equal(gripper.get_positions(), np.zeros(2))
