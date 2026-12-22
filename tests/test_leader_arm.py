"""Leader arm: the output is clipped to the joint limits read from the robot."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import rby1_sdk as rby
from lerobot_teleoperator_rby1 import Rby1LeaderArm, Rby1LeaderArmConfig

ADDRESS = "stub.invalid:1"
MODELS_DIR = Path(__file__).parent / "fakes" / "models"
LEADER_ARM_URDF = str(MODELS_DIR / "leader_arm" / "model.urdf")
YPR_URDF = str(MODELS_DIR / "leader_arm_ypr" / "model.urdf")
# Without the leader arm model selection (see the model tests below for that).
BASE = {"robot_address": ADDRESS, "init_duration": 0.1, "startup_wait_time": 0.1, "connect_timeout_sec": 0.2}
FAST = {**BASE, "leader_arm_model_path": LEADER_ARM_URDF}


def _with_limits(**kw) -> Rby1LeaderArm:
    """A leader arm holding the robot's limits, without the leader-arm device."""
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**{**FAST, **kw}))
    leader._limits = leader._read_robot_limits(leader._config)
    leader._setup = leader._prepare_leader_arm(leader._config, leader._limits)
    leader._is_connected = True  # get_action only reads the shared state
    return leader


def test_connect_reads_the_limits_and_clips_the_output() -> None:
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST))
    leader.connect()
    try:
        assert leader._limits.right_arm[1][3] == rby.JOINT_Q_LIMITS["right_arm_3"][1]
        leader._leader_arm.stop_control()  # the control loop no longer writes the state
        leader._right_q = np.full(7, 9.0)
        leader._left_q = np.full(7, -9.0)
        action = leader.get_action()
    finally:
        leader.disconnect()
    assert [action[f"right_arm_{i}.pos"] for i in range(7)] == [rby.JOINT_Q_LIMITS[f"right_arm_{i}"][1] for i in range(7)]
    assert [action[f"left_arm_{i}.pos"] for i in range(7)] == [rby.JOINT_Q_LIMITS[f"left_arm_{i}"][0] for i in range(7)]
    assert leader._limits is None


def test_output_follows_the_connected_robot(monkeypatch) -> None:
    """M v1.3 has a narrower wrist than the older robots."""
    monkeypatch.setenv("RBY1_FAKE_MODEL", "M")
    monkeypatch.setenv("RBY1_FAKE_VERSION", "v1.3")
    monkeypatch.setitem(rby.JOINT_Q_LIMITS, "right_arm_5", (-0.872664626, 0.872664626))
    leader = _with_limits(version="1.3")
    leader._right_q = np.array([0.0, -0.5, 0.0, -1.0, 0.0, 1.5, 0.0])
    action = leader.get_action()
    assert action["right_arm_5.pos"] == 0.872664626
    assert action["right_arm_3.pos"] == -1.0


def test_unreachable_robot_fails_connect(monkeypatch) -> None:
    monkeypatch.setenv("RBY1_FAKE_CONNECT_FAIL", "1")
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST))
    n = len(rby.CALL_LOG)
    with pytest.raises(RuntimeError, match="require_robot_joint_limits=false"):
        leader.connect()
    assert not leader.is_connected
    # Stopped before the leader-arm device was opened.
    assert "upc.initialize_device" not in [call[0] for call in rby.CALL_LOG[n:]]


def test_without_a_robot_the_output_is_not_clipped(monkeypatch, caplog) -> None:
    monkeypatch.setenv("RBY1_FAKE_CONNECT_FAIL", "1")
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST, require_robot_joint_limits=False))
    with caplog.at_level(logging.WARNING):
        leader.connect()
    try:
        assert "NOT clipped" in caplog.text
        assert leader._limits is None
        leader._leader_arm.stop_control()  # the control loop no longer writes the state
        leader._right_q = np.full(7, 9.0)
        action = leader.get_action()
        assert action["right_arm_0.pos"] == 9.0
    finally:
        leader.disconnect()


def test_torso_target_is_checked_against_the_robot() -> None:
    # 85 deg on torso_2: accepted as a config value, outside the robot's 80 deg limit.
    cfg = Rby1LeaderArmConfig(**FAST, use_torso=True, torso_target_deg=[0.0, 0.0, 85.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"torso_target_deg\[2\] = 85.0 .*\[-140.0, 80.0\]"):
        Rby1LeaderArm(cfg).connect()
    assert _with_limits(use_torso=True)._limits is not None  # the default target is inside


def test_version_mismatch_is_a_warning(monkeypatch, caplog) -> None:
    monkeypatch.setenv("RBY1_FAKE_MODEL", "M")
    monkeypatch.setenv("RBY1_FAKE_VERSION", "v1.3")
    with caplog.at_level(logging.WARNING):
        _with_limits(version="1.2")
    assert "reports version '1.3' but teleop.version is '1.2'" in caplog.text


def test_connect_works_on_model_m(monkeypatch) -> None:
    """The 12V check must use a handle of the robot's model, not Model A."""
    monkeypatch.setenv("RBY1_FAKE_MODEL", "M")
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST))
    n = len(rby.CALL_LOG)
    leader.connect()
    leader.disconnect()
    assert "power_on" in [call[0] for call in rby.CALL_LOG[n:]]


@pytest.mark.parametrize("max_open", [1.0, 0.5])
def test_gripper_max_open_scales_the_trigger(max_open) -> None:
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST, gripper_max_open=max_open))
    leader.connect()
    try:
        leader._leader_arm.stop_control()  # the triggers below stay
        for trigger, value in ((0.0, 0.0), (500.0, 0.5), (1000.0, 1.0), (1200.0, 1.0)):
            leader._right_trigger = leader._left_trigger = trigger
            action = leader.get_action()
            assert action["right_gripper_0.pos"] == action["left_gripper_0.pos"] == value * max_open
    finally:
        leader.disconnect()


def test_gripper_max_open_range() -> None:
    with pytest.raises(ValueError, match="gripper_max_open"):
        Rby1LeaderArmConfig(**FAST, gripper_max_open=0.0)


def test_button_press_does_not_step_the_output() -> None:
    """The arm was pushed 1 rad off its hold target; pressing the button
    brings the output there at resync_speed, then the output follows the arm."""
    import time
    from types import SimpleNamespace
    from threading import Lock
    from lerobot_teleoperator_rby1.leader_arm_controller import LeaderArmControlLoop

    teleop = SimpleNamespace(_lock=Lock(), _right_q=None, _left_q=None, _init_done=False,
                             _right_trigger=0.0, _left_trigger=0.0)
    speed = 2.0  # rad/s
    loop = LeaderArmControlLoop(
        teleop=teleop, rby=rby, right_init_q=np.zeros(7), left_init_q=np.zeros(7),
        min_q=np.full(14, -3.0), max_q=np.full(14, 3.0), torque_limit=np.ones(14),
        viscous_gain=np.zeros(14), barrier=0.0, gravity_scale=1.0, init_duration=0.0,
        resync_speed=speed,
    )
    q = np.zeros(14)
    q[3] = 1.0  # right arm, pushed while the button is released

    def tick(button: int) -> np.ndarray:
        state = rby.upc.LeaderArm.State(q)
        state.button_right.button = button
        loop(state)
        return teleop._right_q.copy()

    assert tick(0)[3] == 0.0  # hold mode: the output is the hold target
    outputs, t0 = [tick(0)], time.time()
    while outputs[-1][3] < 1.0:
        assert time.time() - t0 < 2.0
        time.sleep(0.005)
        outputs.append(tick(1))
    elapsed = time.time() - t0
    steps = np.diff([o[3] for o in outputs])
    assert len(outputs) > 20 and steps.max() < 0.1  # no step
    assert 0.4 < elapsed < 1.0  # 1 rad at 2 rad/s
    q[3] = 1.3  # caught up: the output follows the arm directly
    assert tick(1)[3] == 1.3
    assert tick(0)[3] == 1.3 and not loop.right_state.resync


def test_return_moves_the_arm_to_the_zero_position_without_a_step() -> None:
    """After request_return the arm goes from where it is to the zero position,
    the buttons are ignored and the teleoperator output stays where it was."""
    import time
    from types import SimpleNamespace
    from threading import Lock
    from lerobot_teleoperator_rby1.leader_arm_controller import LeaderArmControlLoop

    teleop = SimpleNamespace(_lock=Lock(), _right_q=None, _left_q=None, _init_done=False,
                             _right_trigger=0.0, _left_trigger=0.0)
    speed = 2.0  # rad/s
    init = np.full(7, 0.2)
    loop = LeaderArmControlLoop(
        teleop=teleop, rby=rby, right_init_q=init, left_init_q=init,
        min_q=np.full(14, -3.0), max_q=np.full(14, 3.0), torque_limit=np.ones(14),
        viscous_gain=np.zeros(14), barrier=0.0, gravity_scale=1.0, init_duration=0.0,
        resync_speed=1.0, return_speed=speed,
    )
    q = np.full(14, 0.2)
    q[3] = 0.8  # right arm, moved with the button pressed

    def tick(button: int):
        state = rby.upc.LeaderArm.State(q)
        state.button_right.button = button
        return loop(state)

    tick(1)
    tick(1)
    assert teleop._right_q[3] == 0.8
    loop.request_return()
    targets, times = [], []
    while not loop.return_done.is_set():
        assert len(targets) < 1000
        cmd = tick(1)  # still pressed: ignored
        assert (cmd.target_operating_mode == rby.DynamixelBus.CurrentBasedPositionControlMode).all()
        targets.append(cmd.target_position.copy())
        times.append(time.time())
        q[:] = cmd.target_position  # the arm follows its target
        time.sleep(0.005)
    targets = np.array(targets)
    assert abs(targets[0][3] - 0.8) < 0.01  # starts where the arm is
    np.testing.assert_allclose(targets[-1], 0.0)
    assert np.all(np.diff(targets[:, 3]) <= 1e-12)  # monotonic
    rate = np.abs(np.diff(targets[:, 3]) / np.diff(times))
    assert rate.max() < 1.3 * speed  # peak speed (timing jitter allowed)
    assert 0.6 < loop.return_duration < 0.65  # pi/2 * 0.8 rad / 2 rad/s
    assert teleop._right_q[3] == 0.8  # output frozen: the robot does not follow


def test_disconnect_returns_to_the_zero_position_then_stops(caplog) -> None:
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST, return_speed_deg_s=300.0))
    leader.connect()
    arm, loop = leader._leader_arm, leader._control_loop
    assert np.abs(arm._q).max() > 0.5  # at the init pose
    with caplog.at_level(logging.INFO):
        leader.disconnect()
    assert loop.return_done.is_set() and "returning to its zero position" in caplog.text
    np.testing.assert_allclose(arm._q, 0.0, atol=1e-9)
    assert arm._stop.is_set() and not leader.is_connected


def test_disconnect_without_return_stops_where_the_arm_is() -> None:
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST, return_to_zero_on_disconnect=False))
    leader.connect()
    arm, loop = leader._leader_arm, leader._control_loop
    leader.disconnect()
    assert arm._stop.is_set() and not loop.return_requested.is_set()


def test_disconnect_stops_when_the_control_loop_is_dead(caplog) -> None:
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST))
    leader.connect()
    leader._leader_arm.stop_control()
    with caplog.at_level(logging.WARNING):
        leader.disconnect()
    assert "control loop is not running" in caplog.text and not leader.is_connected


# ── Barrier limits (where the leader arm pushes back) ───────────────────────
def _robot_limits(arm_lo_deg: list[float], arm_hi_deg: list[float]):
    from lerobot_robot_rby1.joint_limits import RobotJointLimits

    lo, hi = np.deg2rad(arm_lo_deg), np.deg2rad(arm_hi_deg)
    torso = (np.full(6, -3.0), np.full(6, 3.0))
    return RobotJointLimits(model="a", version="1.2", torso=torso, right_arm=(lo, hi), left_arm=(lo, hi))


WIDE_LO, WIDE_HI = [-360.0] * 6, [360.0] * 6  # arm_0..5 wider than the leader's own bounds


def test_barrier_is_the_robot_limit_minus_the_wrist_offset() -> None:
    """arm_6: robot +-170 deg, offsets R +90 / L -90 -> the leader covers the full robot range."""
    cfg = Rby1LeaderArmConfig(**FAST).settings_for("leader_arm")
    min_q, max_q = Rby1LeaderArm._barrier_limits(cfg, _robot_limits(WIDE_LO + [-170.0], WIDE_HI + [170.0]))
    assert np.rad2deg([min_q[6], max_q[6]]) == pytest.approx([-260.0, 80.0])
    assert np.rad2deg([min_q[13], max_q[13]]) == pytest.approx([-80.0, 260.0])
    # arm_0..5 have no offset: the leader's own bounds stay where they are narrower.
    assert np.rad2deg(min_q[:6]) == pytest.approx(cfg.min_q_deg[:6])
    assert np.rad2deg(max_q[7:13]) == pytest.approx(cfg.max_q_deg[7:13])


def test_barrier_follows_a_narrower_robot() -> None:
    cfg = Rby1LeaderArmConfig(**FAST).settings_for("leader_arm")
    lo, hi = WIDE_LO + [-90.0], WIDE_HI + [90.0]
    lo[3], hi[3] = -100.0, -20.0  # an arm_3 range inside the leader's (-150, 1)
    min_q, max_q = Rby1LeaderArm._barrier_limits(cfg, _robot_limits(lo, hi))
    assert np.rad2deg([min_q[6], max_q[6]]) == pytest.approx([-180.0, 0.0])
    assert np.rad2deg([min_q[13], max_q[13]]) == pytest.approx([0.0, 180.0])
    assert np.rad2deg([min_q[3], max_q[3]]) == pytest.approx([-100.0, -20.0])


def test_barrier_without_robot_limits_is_the_config() -> None:
    cfg = Rby1LeaderArmConfig(**FAST).settings_for("leader_arm")
    min_q, max_q = Rby1LeaderArm._barrier_limits(cfg, None)
    assert np.rad2deg(min_q) == pytest.approx(cfg.min_q_deg)
    assert np.rad2deg(max_q) == pytest.approx(cfg.max_q_deg)


def test_barrier_without_overlap_fails() -> None:
    cfg = Rby1LeaderArmConfig(**FAST).settings_for("leader_arm")
    with pytest.raises(ValueError, match=r"\[6, 13\]"):
        Rby1LeaderArm._barrier_limits(cfg, _robot_limits(WIDE_LO + [175.0], WIDE_HI + [179.0]))


def test_connect_gives_the_control_loop_the_barrier() -> None:
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**FAST))
    leader.connect()
    try:
        expected = Rby1LeaderArm._barrier_limits(leader._setup.settings, leader._limits)
        np.testing.assert_allclose(leader._control_loop.min_q, expected[0])
        np.testing.assert_allclose(leader._control_loop.max_q, expected[1])
        assert not np.allclose(expected[1], np.deg2rad(leader._setup.settings.max_q_deg))  # the robot narrowed it
    finally:
        leader.disconnect()


# ── Leader arm model: which URDF, wrist offset and init pose ─────────────────
import json  # noqa: E402
import shutil  # noqa: E402

from lerobot_teleoperator_rby1 import leader_arm_model as lam  # noqa: E402
from lerobot_teleoperator_rby1.constants import leader_init_pose_for_version  # noqa: E402

LEGACY_MIN_Q = [-180, -60, -15, -150, -180, -90, -260, -180, 35, -105, -150, -180, -90, -80]
LEGACY_MAX_Q = [180, -35, 105, 1, 180, 110, 80, 180, 60, 15, 1, 180, 110, 260]


@pytest.fixture(autouse=True)
def _no_urdf_env(monkeypatch, tmp_path) -> None:
    """No $RBY1_LEADER_ARM_MODEL and no ~/rby1-sdk checkout leak in from the machine."""
    monkeypatch.delenv("RBY1_LEADER_ARM_MODEL", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


@pytest.fixture
def old_sdk(monkeypatch) -> None:
    """An rby1-sdk released before the leader arm model selection (and the leader_arm_ypr model)."""
    for name in ("select_leader_arm_model", "resolve_leader_arm_model", "leader_arm_model_path"):
        monkeypatch.delattr(rby.upc, name)


def _robot(monkeypatch, model: str, version: str) -> None:
    monkeypatch.setenv("RBY1_FAKE_MODEL", model)
    monkeypatch.setenv("RBY1_FAKE_VERSION", version)


def _prepare(**kw):
    """What connect() decides before the 12V rail, for the fake robot."""
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**{**BASE, **kw}))
    return leader._prepare_leader_arm(leader._config, leader._read_robot_limits(leader._config))


def _calls_since(n: int) -> list[str]:
    return [call[0] for call in rby.CALL_LOG[n:]]


@pytest.mark.parametrize(
    ("robot", "version", "expected"),
    [
        ("A", "v1.2", "leader_arm"),
        ("A", "v1.3", "leader_arm_ypr"),  # the version decides, not the model
        ("UB", "v1.4", "leader_arm_ypr"),
        ("M", "v1.2", "leader_arm"),
        ("M", "v1.3", "leader_arm_ypr"),
        ("M", "v1.4", "leader_arm_ypr"),  # the robot plugin reads it as 1.2; the raw string decides
    ],
)
def test_auto_follows_the_robot_model_and_version(monkeypatch, robot, version, expected) -> None:
    _robot(monkeypatch, robot, version)
    setup = _prepare(version="1.3")
    assert (setup.selection.model, setup.selection.fallback) == (expected, False)
    assert setup.selection.reason == f"auto: {robot} {version}"
    assert setup.urdf.path == str(MODELS_DIR / expected / "model.urdf")


@pytest.mark.parametrize(
    ("name", "version", "reason"),
    [
        ("M", "v1.0", "may be an unversioned build"),
        ("M", "", "no model version"),
        ("M", "vv1.3", "malformed"),
        ("X", "v1.3", "unknown robot model name"),
    ],
)
def test_auto_falls_back_to_leader_arm(name, version, reason) -> None:
    selection = lam.select_leader_arm_model("auto", name, version)
    assert (selection.model, selection.fallback) == ("leader_arm", True)
    assert reason in selection.reason


def test_auto_on_m_v1_0_warns(monkeypatch, caplog) -> None:
    _robot(monkeypatch, "M", "v1.0")
    with caplog.at_level(logging.WARNING):
        setup = _prepare()
    assert setup.selection.model == "leader_arm"
    assert "Leader arm model: leader_arm (auto: M v1.0 may be an unversioned build)" in caplog.text


def test_auto_without_robot_info_is_leader_arm_with_a_warning(monkeypatch, caplog) -> None:
    monkeypatch.setenv("RBY1_FAKE_CONNECT_FAIL", "1")
    with caplog.at_level(logging.WARNING):
        setup = _prepare(require_robot_joint_limits=False)
    assert (setup.selection.model, setup.selection.fallback) == ("leader_arm", True)
    assert "Leader arm model: leader_arm (auto: no robot info)" in caplog.text


def test_explicit_model_wins_over_auto_on_any_robot(monkeypatch) -> None:
    _robot(monkeypatch, "M", "v1.3")
    setup = _prepare(version="1.3", leader_arm_model="leader_arm")
    assert (setup.selection.model, setup.selection.reason) == ("leader_arm", "explicit")
    # Model A never ships with the YPR wrist leader arm, but asking for it is not refused.
    _robot(monkeypatch, "A", "v1.2")
    setup = _prepare(version="1.3", leader_arm_model="LEADER_ARM_YPR")
    assert (setup.selection.model, setup.selection.reason) == ("leader_arm_ypr", "explicit")
    assert setup.urdf.path == YPR_URDF


def test_urdf_priority_path_then_env_then_model(monkeypatch, tmp_path) -> None:
    _robot(monkeypatch, "M", "v1.3")
    monkeypatch.setenv("RBY1_LEADER_ARM_MODEL", LEADER_ARM_URDF)
    # 1. leader_arm_model_path wins over the environment variable and over auto.
    setup = _prepare(version="1.3", leader_arm_model_path=YPR_URDF)
    assert (setup.urdf.path, setup.selection.model) == (YPR_URDF, "leader_arm_ypr")
    # 2. the environment variable wins over auto (M v1.3 would be leader_arm_ypr).
    setup = _prepare(version="1.3")
    assert (setup.urdf.path, setup.selection.model) == (LEADER_ARM_URDF, "leader_arm")
    assert setup.selection.reason == "URDF path: folder 'leader_arm'"
    monkeypatch.delenv("RBY1_LEADER_ARM_MODEL")
    # 3. leader_arm_models_dir is searched first.
    shutil.copytree(MODELS_DIR / "leader_arm_ypr", tmp_path / "models" / "leader_arm_ypr")
    setup = _prepare(version="1.3", leader_arm_models_dir=str(tmp_path / "models"))
    assert setup.urdf.path == str(tmp_path / "models" / "leader_arm_ypr" / "model.urdf")


def test_urdf_path_model_comes_from_the_urdf_or_the_config(tmp_path) -> None:
    custom = tmp_path / "my_leader.urdf"
    shutil.copy(YPR_URDF, custom)
    setup = _prepare(version="1.3", leader_arm_model_path=str(custom))
    assert (setup.selection.model, setup.selection.reason) == ("leader_arm_ypr", "URDF path: the URDF has <mimic> joints")
    assert setup.settings.right_wrist_offset_deg == 0.0
    shutil.copy(LEADER_ARM_URDF, custom)
    assert _prepare(leader_arm_model_path=str(custom)).selection.model == "leader_arm"
    setup = _prepare(version="1.3", leader_arm_model_path=str(custom), leader_arm_model="leader_arm_ypr")
    assert (setup.selection.model, setup.selection.reason) == ("leader_arm_ypr", "explicit")


def test_missing_urdf_path_fails_before_12v() -> None:
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**BASE, leader_arm_model_path="/nonexistent/model.urdf"))
    n = len(rby.CALL_LOG)
    with pytest.raises(FileNotFoundError, match="/nonexistent/model.urdf"):
        leader.connect()
    assert "power_on" not in _calls_since(n) and not leader.is_connected


@pytest.mark.parametrize(("robot", "version"), [("M", "v1.3"), ("M", "v1.4"), ("A", "v1.3")])
def test_old_sdk_auto_refuses_a_ypr_robot_before_12v(monkeypatch, old_sdk, robot, version) -> None:
    """Falling back to leader_arm would drive J6_Wrist_Yaw2_R / J13_Wrist_Yaw2_L (+-90 deg) past the YPR +-85 deg stop."""
    _robot(monkeypatch, robot, version)
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**BASE, version="1.3", leader_arm_models_dir=str(MODELS_DIR)))
    n = len(rby.CALL_LOG)
    with pytest.raises(ValueError) as err:
        leader.connect()
    message = str(err.value)
    assert f"The robot ({robot} {version}) ships with the YPR wrist leader arm (leader_arm_ypr)" in message
    assert "installed rby1-sdk is older than that model" in message and "Upgrade rby1-sdk" in message
    assert "--teleop.leader_arm_model=leader_arm." in message
    assert not {"power_on", "upc.initialize_device", "upc.LeaderArm"} & set(_calls_since(n))
    assert not leader.is_connected


def test_old_sdk_explicit_leader_arm_on_a_ypr_robot_connects(monkeypatch, caplog, old_sdk) -> None:
    """The refusal names the way out: the user says the original leader arm is attached."""
    _robot(monkeypatch, "M", "v1.3")
    leader = Rby1LeaderArm(
        Rby1LeaderArmConfig(**BASE, leader_arm_model="leader_arm", leader_arm_models_dir=str(MODELS_DIR))
    )
    n = len(rby.CALL_LOG)
    leader.connect()
    try:
        assert (leader._setup.selection.model, leader._setup.selection.reason) == ("leader_arm", "explicit")
        assert leader._setup.urdf.path == LEADER_ARM_URDF
    finally:
        leader.disconnect()
    assert "upc.initialize_device" in _calls_since(n)
    # An explicit URDF path keeps working too, with the existing warning.
    monkeypatch.setenv("RBY1_LEADER_ARM_MODEL", LEADER_ARM_URDF)
    with caplog.at_level(logging.WARNING):
        setup = _prepare(version="1.3")
    assert setup.selection.model == "leader_arm"
    assert "ships with leader_arm_ypr, but the leader arm URDF" in caplog.text


@pytest.mark.parametrize(("robot", "version"), [("A", "v1.2"), ("UB", "v1.0"), ("M", "v1.2")])
def test_old_sdk_auto_on_a_robot_without_ypr_is_unchanged(monkeypatch, caplog, old_sdk, robot, version) -> None:
    _robot(monkeypatch, robot, version)
    with caplog.at_level(logging.WARNING):
        setup = _prepare(leader_arm_models_dir=str(MODELS_DIR))
    assert (setup.selection.model, setup.selection.fallback) == ("leader_arm", False)
    assert setup.urdf.path == str(MODELS_DIR / "leader_arm" / "model.urdf")
    assert "Leader arm model" not in caplog.text


@pytest.mark.parametrize(
    "how", [{"leader_arm_model": "leader_arm_ypr"}, {"leader_arm_model_path": YPR_URDF}]
)
def test_old_sdk_with_ypr_fails_before_12v(monkeypatch, old_sdk, how) -> None:
    _robot(monkeypatch, "M", "v1.3")
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**BASE, version="1.3", leader_arm_models_dir=str(MODELS_DIR), **how))
    n = len(rby.CALL_LOG)
    with pytest.raises(ValueError, match=r"leader_arm_ypr needs an rby1-sdk that ships the leader_arm_ypr model \(rby1_sdk\.upc\.select_leader_arm_model\)"):
        leader.connect()
    assert not {"power_on", "upc.initialize_device"} & set(_calls_since(n))


def test_urdf_search_order_and_source_checkout_rule(monkeypatch, tmp_path, old_sdk) -> None:
    """Without the SDK lookup: a source checkout counts only with pyproject.toml and models/leader_arm."""
    checkout = tmp_path / "rby1-sdk"
    (checkout / "python" / "rby1_sdk").mkdir(parents=True)
    shutil.copytree(MODELS_DIR, checkout / "models")
    monkeypatch.setattr(lam.importlib.resources, "files", lambda _: checkout / "python" / "rby1_sdk")
    with pytest.raises(FileNotFoundError) as err:
        lam.find_leader_arm_urdf("leader_arm_ypr")
    assert "rby1-sdk/models/leader_arm_ypr/model.urdf" in str(err.value)  # ~/rby1-sdk was tried
    assert str(checkout / "models") not in str(err.value)  # no pyproject.toml: not a checkout
    (checkout / "pyproject.toml").write_text("")
    assert lam.find_leader_arm_urdf("leader_arm_ypr") == str(checkout / "models" / "leader_arm_ypr" / "model.urdf")
    # models_dir comes first, and a models_dir without the model falls through to the next place.
    assert lam.find_leader_arm_urdf("leader_arm", str(MODELS_DIR)) == str(MODELS_DIR / "leader_arm" / "model.urdf")
    assert lam.find_leader_arm_urdf("leader_arm", str(tmp_path)) == str(checkout / "models" / "leader_arm" / "model.urdf")


def test_ypr_with_the_v1_2_init_pose_fails_before_12v(monkeypatch) -> None:
    """teleop.version defaults to 1.2, whose wrist pitch (-65 deg) is past the YPR stop (+-50 deg)."""
    _robot(monkeypatch, "M", "v1.3")
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**BASE))
    n = len(rby.CALL_LOG)
    with pytest.raises(ValueError) as err:
        leader.connect()
    message = str(err.value)
    assert "J5_Wrist_Pitch_R = -65.0 deg, limit [-50.0, 50.0] deg" in message
    assert "J12_Wrist_Pitch_L = -65.0 deg" in message and "--teleop.version=1.3" in message
    assert not {"power_on", "upc.initialize_device", "upc.LeaderArm"} & set(_calls_since(n))


def test_ypr_with_the_original_wrist_offset_fails() -> None:
    with pytest.raises(ValueError, match=r"J6_Wrist_Yaw2_R = -90.0 deg, limit \[-85.0, 85.0\]"):
        _prepare(version="1.3", leader_arm_model="leader_arm_ypr", right_wrist_offset_deg=90.0, left_wrist_offset_deg=-90.0)


def test_leader_arm_model_is_decided_before_12v(monkeypatch) -> None:
    _robot(monkeypatch, "M", "v1.3")
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**BASE, version="1.3"))
    n = len(rby.CALL_LOG)
    leader.connect()
    leader.disconnect()
    calls = _calls_since(n)
    assert calls.index("upc.resolve_leader_arm_model") < calls.index("power_on") < calls.index("upc.initialize_device")
    assert leader._setup is None  # cleared at disconnect


def _connected_output(**kw):
    """The action for a leader arm at all zeros, the control loop and the setup of a connect()."""
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**{**BASE, "return_to_zero_on_disconnect": False, **kw}))
    leader.connect()
    try:
        leader._leader_arm.stop_control()  # the control loop no longer writes the state
        leader._right_q = np.zeros(7)
        leader._left_q = np.zeros(7)
        return leader.get_action(), leader._control_loop, leader._setup
    finally:
        leader.disconnect()


def test_ypr_has_no_wrist_offset(monkeypatch) -> None:
    _robot(monkeypatch, "M", "v1.3")
    action, loop, setup = _connected_output(version="1.3")
    assert setup.selection.model == "leader_arm_ypr"
    assert action["right_arm_6.pos"] == 0.0 and action["left_arm_6.pos"] == 0.0
    # Its init pose is the robot's v1.3 ready pose unchanged, and the barrier is the YPR wrist range.
    np.testing.assert_allclose(loop.right_init_q, np.deg2rad([15, -65, -15, -115, 0, 0, 0]))
    np.testing.assert_allclose(loop.left_init_q, np.deg2rad([15, 65, 15, -115, 0, 0, 0]))
    assert np.rad2deg(loop.min_q[[5, 6, 12, 13]]) == pytest.approx([-50, -85, -50, -85])
    assert np.rad2deg(loop.max_q[[5, 6, 12, 13]]) == pytest.approx([50, 85, 50, 85])


def test_explicit_wrist_offset_wins_for_ypr(monkeypatch) -> None:
    _robot(monkeypatch, "M", "v1.3")
    action, loop, setup = _connected_output(version="1.3", right_wrist_offset_deg=10.0, left_wrist_offset_deg=-20.0)
    assert setup.selection.model == "leader_arm_ypr"
    assert action["right_arm_6.pos"] == pytest.approx(np.deg2rad(10.0))
    assert action["left_arm_6.pos"] == pytest.approx(np.deg2rad(-20.0))
    assert np.rad2deg(loop.right_init_q[6]) == pytest.approx(-10.0)
    assert np.rad2deg(loop.left_init_q[6]) == pytest.approx(20.0)


def test_leader_arm_defaults_are_unchanged() -> None:
    """Nothing new set, original leader arm: the same values as before the model selection."""
    action, loop, setup = _connected_output()
    assert setup.selection.model == "leader_arm"
    assert action["right_arm_6.pos"] == np.deg2rad(90.0) and action["left_arm_6.pos"] == np.deg2rad(-90.0)
    right, left = leader_init_pose_for_version("1.2", 90.0, -90.0)
    np.testing.assert_array_equal(loop.right_init_q, np.deg2rad(right))
    np.testing.assert_array_equal(loop.left_init_q, np.deg2rad(left))
    settings = setup.settings
    assert list(settings.min_q_deg) == LEGACY_MIN_Q and list(settings.max_q_deg) == LEGACY_MAX_Q
    assert (settings.right_wrist_offset_deg, settings.left_wrist_offset_deg) == (90.0, -90.0)


def test_profile_records_the_resolved_leader_arm(monkeypatch, tmp_path) -> None:
    _robot(monkeypatch, "M", "v1.3")
    profile = tmp_path / "profile.json"
    _connected_output(version="1.3", profile_out=str(profile))
    teleop = json.loads(profile.read_text())["teleop"]
    assert teleop["config"]["leader_arm_model"] == "auto"
    assert teleop["config"]["right_wrist_offset_deg"] is None
    resolved = teleop["leader_arm"]
    assert resolved["selection"] == {"model": "leader_arm_ypr", "reason": "auto: M v1.3", "fallback": False}
    assert resolved["urdf_path"] == YPR_URDF
    assert resolved["settings"]["right_wrist_offset_deg"] == 0.0


def test_config_checks_the_leader_arm_model() -> None:
    with pytest.raises(ValueError, match="leader_arm_model must be one of"):
        Rby1LeaderArmConfig(leader_arm_model="leader_arm_v2")
    cfg = Rby1LeaderArmConfig(leader_arm_model=" Auto ", leader_arm_models_dir=" ")
    assert (cfg.leader_arm_model, cfg.leader_arm_models_dir) == ("auto", None)
    with pytest.raises(ValueError, match="min_q_deg must have length 14"):
        Rby1LeaderArmConfig(min_q_deg=[0.0] * 7)


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("A", "v1.2"), ("UB", "v1.0"), ("M", "v1.0"), ("M", "V1.3.0"), ("M", " v1.4-rc1 "),
        ("A", "v1.3"), ("a", "V1.4"), ("UB", "v1.3"), ("UB", "v1.5"),
        ("m", "1.3"), ("M", ""), ("M", "vv1.3"), ("X", "v1.3"), ("X", ""), ("X", "vv1.3"),
    ],
)
def test_old_sdk_mirror_matches_the_sdk_resolver(name, version) -> None:
    """The plugin's copy of the resolver (old rby1-sdk) gives the SDK's model, reason and fallback."""
    sdk = rby.upc.resolve_leader_arm_model(name, version)
    mirror = lam._resolve_without_sdk(name, version)
    assert (mirror.model, mirror.reason, mirror.fallback) == (sdk.model, sdk.reason, sdk.fallback)


_LONG_ZERO_PADDED_V13 = "v" + "0" * 5000 + "1.3"
_LONG_NINES_V3 = "v" + "9" * 5000 + ".3"


# What the C++ resolver (src/upc/leader_arm_model.cpp, "C" locale) returns: only ASCII whitespace is
# trimmed, only ASCII digits are digits, "." stops at \r, and numbers must fit in an int.
@pytest.mark.parametrize(
    ("name", "version", "expected"),
    [
        ("M\xa0", "v1.3", ("leader_arm", "auto: unknown robot model name 'M\xa0'", True)),
        ("\u3000M", "v1.3", ("leader_arm", "auto: unknown robot model name '\u3000M'", True)),
        ("M", "v1.3\xa0", ("leader_arm", "auto: malformed robot model version 'v1.3\xa0'", True)),
        ("M", "\xa0", ("leader_arm", "auto: malformed robot model version '\xa0'", True)),
        ("M", "v\u0661.\u0663", ("leader_arm", "auto: malformed robot model version 'v\u0661.\u0663'", True)),
        ("M", "v\uff11.\uff13", ("leader_arm", "auto: malformed robot model version 'v\uff11.\uff13'", True)),
        ("M", "v99999999999.3", ("leader_arm", "auto: malformed robot model version 'v99999999999.3'", True)),
        ("A", "v99999999999.0", ("leader_arm", "auto: malformed robot model version 'v99999999999.0'", True)),
        ("M", "v1.2147483648", ("leader_arm", "auto: malformed robot model version 'v1.2147483648'", True)),
        ("M", "v1.3-a\rb", ("leader_arm", "auto: malformed robot model version 'v1.3-a\rb'", True)),
        ("M", "v2147483647.3", ("leader_arm", "auto: M v2147483647.3", False)),
        ("\f m\r", "\tV1.4\v", ("leader_arm_ypr", "auto: M v1.4", False)),
        # Digit runs past int()'s 4300-digit limit: from_chars skips leading zeros, and a run that
        # long without them is past INT32_MAX.
        ("M", _LONG_ZERO_PADDED_V13, ("leader_arm_ypr", "auto: M v1.3", False)),
        ("M", _LONG_NINES_V3, ("leader_arm", f"auto: malformed robot model version '{_LONG_NINES_V3}'", True)),
    ],
)
def test_resolver_copies_are_ascii_only_like_the_sdk(name, version, expected) -> None:
    for resolve in (lam._resolve_without_sdk, rby.upc.resolve_leader_arm_model):
        selection = resolve(name, version)
        assert (selection.model, selection.reason, selection.fallback) == expected, resolve


@pytest.mark.parametrize(("version", "reason"), [("v1.0", "may be an unversioned build"), ("", "no model version")])
def test_old_sdk_auto_warns_where_the_sdk_falls_back(monkeypatch, caplog, old_sdk, version, reason) -> None:
    """An M without a usable version may carry the YPR arm: warned about with an old SDK too."""
    _robot(monkeypatch, "M", version)
    with caplog.at_level(logging.WARNING):
        setup = _prepare(leader_arm_models_dir=str(MODELS_DIR))
    assert (setup.selection.model, setup.selection.fallback) == ("leader_arm", True)
    assert reason in caplog.text


def test_unknown_model_from_the_sdk_fails_with_an_upgrade_hint(monkeypatch) -> None:
    _robot(monkeypatch, "M", "v1.3")
    monkeypatch.setattr(
        rby.upc, "resolve_leader_arm_model", lambda *_: rby.upc.LeaderArmModelSelection("leader_arm_v2", "auto: M v1.3", False)
    )
    leader = Rby1LeaderArm(Rby1LeaderArmConfig(**BASE, version="1.3"))
    n = len(rby.CALL_LOG)
    with pytest.raises(ValueError, match="'leader_arm_v2'.*Upgrade lerobot-teleoperator-rby1"):
        leader.connect()
    assert "power_on" not in _calls_since(n)


def test_legacy_leader_arm_path_on_a_ypr_robot_warns(monkeypatch, caplog) -> None:
    """The old README set $RBY1_LEADER_ARM_MODEL to leader_arm for everyone."""
    _robot(monkeypatch, "M", "v1.3")
    monkeypatch.setenv("RBY1_LEADER_ARM_MODEL", LEADER_ARM_URDF)
    with caplog.at_level(logging.WARNING):
        setup = _prepare(version="1.3")
    assert setup.selection.model == "leader_arm"  # a path is still an explicit choice
    assert "ships with leader_arm_ypr, but the leader arm URDF" in caplog.text
    # Saying which arm is attached silences it.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _prepare(version="1.3", leader_arm_model="leader_arm")
    assert "ships with leader_arm_ypr" not in caplog.text
    # Model A is not restricted: a YPR path there is no warning.
    _robot(monkeypatch, "A", "v1.2")
    monkeypatch.setenv("RBY1_LEADER_ARM_MODEL", YPR_URDF)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        setup = _prepare(version="1.3")
    assert setup.selection.model == "leader_arm_ypr"
    assert "ships with" not in caplog.text and "Leader arm model" not in caplog.text


def test_urdf_content_overrides_a_contradicting_folder(tmp_path, caplog) -> None:
    folder = tmp_path / "leader_arm"
    folder.mkdir()
    shutil.copy(YPR_URDF, folder / "model.urdf")
    with caplog.at_level(logging.WARNING):
        setup = _prepare(version="1.3", leader_arm_model_path=str(folder / "model.urdf"))
    assert (setup.selection.model, setup.selection.fallback) == ("leader_arm_ypr", True)
    assert "folder 'leader_arm' but the URDF has <mimic> joints" in caplog.text
    assert setup.settings.right_wrist_offset_deg == 0.0


def test_explicit_model_that_contradicts_the_urdf_path_warns(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        setup = _prepare(version="1.3", leader_arm_model="leader_arm_ypr", leader_arm_model_path=LEADER_ARM_URDF)
    assert setup.selection.model == "leader_arm_ypr"
    assert "--teleop.leader_arm_model is leader_arm_ypr, but the URDF" in caplog.text


def test_old_sdk_refuses_a_mimic_urdf_whatever_the_model(monkeypatch, old_sdk, tmp_path) -> None:
    """A URDF with <mimic> joints is the YPR wrist whatever its folder is named, so the old SDK refuses it too."""
    folder = tmp_path / "leader_arm"
    folder.mkdir()
    shutil.copy(YPR_URDF, folder / "model.urdf")
    for how in ({"leader_arm_model": "leader_arm", "leader_arm_model_path": YPR_URDF},
                {"leader_arm_model_path": str(folder / "model.urdf")}):
        leader = Rby1LeaderArm(Rby1LeaderArmConfig(**BASE, version="1.3", **how))
        n = len(rby.CALL_LOG)
        with pytest.raises(ValueError, match="leader_arm_ypr needs an rby1-sdk that ships the leader_arm_ypr model"):
            leader.connect()
        assert "power_on" not in _calls_since(n)
