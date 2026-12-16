"""send_action contract used by upstream rollout's position hold."""

from __future__ import annotations

import math

import pytest
import rby1_sdk as rby


def _current_action(robot) -> dict[str, float]:
    obs = robot.get_observation()
    return {key: float(obs[key]) for key in robot.action_features}


def test_returns_every_actuator_target(connected_robot) -> None:
    sent = connected_robot.send_action(_current_action(connected_robot))
    assert set(sent) == set(connected_robot.action_features)
    assert all(math.isfinite(v) for v in sent.values())


def test_returns_clipped_arm_targets(connected_robot) -> None:
    action = _current_action(connected_robot)
    action["right_arm_0.pos"] = 99.0
    sent = connected_robot.send_action(action)
    assert sent["right_arm_0.pos"] == rby.JOINT_Q_LIMITS["right_arm_0"][1]


def test_clips_to_the_limits_the_robot_reports(monkeypatch) -> None:
    """The limits are read at connect, so another robot's (M v1.3 wrist) are followed."""
    from lerobot_robot_rby1 import Rby1, Rby1Config

    wrist = {"right_arm_5": (-0.872664626, 0.872664626), "right_arm_6": (-1.5707963268, 1.5707963268)}
    for name, limits in wrist.items():
        monkeypatch.setitem(rby.JOINT_Q_LIMITS, name, limits)
    robot = Rby1(Rby1Config(address="stub.invalid:1", model="m", version="1.3", use_gripper=False,
                            move_to_ready_on_connect=False))
    robot.connect()
    try:
        action = _current_action(robot)
        action["right_arm_5.pos"] = 1.5  # inside the v1.2 limit (110 deg), outside v1.3 (50 deg)
        action["right_arm_6.pos"] = -2.0
        sent = robot.send_action(action)
        assert sent["right_arm_5.pos"] == wrist["right_arm_5"][1]
        assert sent["right_arm_6.pos"] == wrist["right_arm_6"][0]
        arm = _body(robot).get("set_right_arm_command")[0]
        assert list(arm.get("set_position")[0])[5:] == [wrist["right_arm_5"][1], wrist["right_arm_6"][0]]
    finally:
        robot.disconnect()


def test_missing_gripper_key_holds_position(connected_robot) -> None:
    action = _current_action(connected_robot)
    action["left_gripper_0.pos"] = 0.25
    connected_robot.send_action(action)
    held = connected_robot.get_observation()["left_gripper_0.pos"]

    del action["left_gripper_0.pos"]
    sent = connected_robot.send_action(action)
    assert sent["left_gripper_0.pos"] == held
    assert connected_robot.get_observation()["left_gripper_0.pos"] == held


# ── Joint mode with the torso (use_torso=True) ──────────────────────────────
@pytest.fixture(scope="module")
def torso_robot():
    from lerobot_robot_rby1 import Rby1, Rby1Config

    robot = Rby1(
        Rby1Config(address="stub.invalid:1", model="a", version="1.2", use_torso=True,
                   use_gripper=False, move_to_ready_on_connect=False)
    )
    robot.connect()
    yield robot
    robot.disconnect()


def _body(robot):
    return robot._robot.last_stream_command.get("set_command")[0].get("set_body_command")[0]


def test_joint_mode_commands_the_torso(torso_robot) -> None:
    assert list(torso_robot.action_features)[:6] == [f"torso_{i}.pos" for i in range(6)]
    action = _current_action(torso_robot)
    action["torso_3.pos"] = 0.3
    action["torso_1.pos"] = 99.0  # clipped to the robot's limit
    action["torso_2.pos"] = math.radians(85.0)  # the URDF limit is 80 deg
    sent = torso_robot.send_action(action)
    assert set(sent) == set(torso_robot.action_features)
    assert sent["torso_3.pos"] == pytest.approx(0.3)
    assert sent["torso_1.pos"] == rby.JOINT_Q_LIMITS["torso_1"][1]
    assert sent["torso_2.pos"] == pytest.approx(math.radians(80.0))

    torso = _body(torso_robot).get("set_torso_command")[0]
    assert type(torso).__name__ == "JointPositionCommandBuilder"
    assert list(torso.get("set_position")[0]) == pytest.approx([sent[f"torso_{i}.pos"] for i in range(6)])
    # The torso follows the startup ramp like the arms.
    arm = _body(torso_robot).get("set_right_arm_command")[0]
    assert torso.get("set_minimum_time") == arm.get("set_minimum_time")
    assert torso_robot.get_observation()["torso_3.pos"] == pytest.approx(0.3)


def test_hold_resends_the_torso_target(torso_robot) -> None:
    action = _current_action(torso_robot)
    action["torso_3.pos"] = 0.25
    torso_robot.send_action(action)
    n = torso_robot._robot.n_stream_commands
    torso_robot.hold()
    assert torso_robot._robot.n_stream_commands == n + 1
    assert _body(torso_robot).get("set_torso_command")[0].get("set_position")[0][3] == pytest.approx(0.25)


def test_joint_impedance_uses_the_torso_gains() -> None:
    import numpy as np
    from lerobot_robot_rby1 import Rby1Config
    from lerobot_robot_rby1 import command_builders as cb

    cfg = Rby1Config(
        address="stub.invalid:1", use_torso=True, use_joint_impedance=True,
        joint_impedance_torso_stiffness=[300.0] * 6, joint_impedance_torso_torque_limit=[200.0] * 6,
    )
    model = rby.FakeRobot("stub.invalid:1", "a").model()
    action = {key: 0.0 for key in _zeros(cfg) if "gripper" not in key}
    limits = np.ones(len(model.robot_joint_names))
    body, has_command, sent = cb.build_body_command(rby, cfg, action, model, -limits, limits, limits, limits, 0.07)
    assert has_command
    assert sent == action
    torso = body.get("set_torso_command")[0]
    assert type(torso).__name__ == "JointImpedanceControlCommandBuilder"
    assert torso.get("set_stiffness") == ([300.0] * 6,)
    assert torso.get("set_torque_limit") == ([200.0] * 6,)
    arm = body.get("set_left_arm_command")[0]
    assert arm.get("set_stiffness") == ([1075.0, 990.0, 580.0, 265.0, 190.0, 205.0, 148.0],)


def _zeros(cfg) -> dict[str, float]:
    from lerobot_robot_rby1 import Rby1

    return {key: 0.0 for key in Rby1(cfg).action_features}


# ── lerobot-record stores what send_action returns (record_sent_action) ─────
_LAYOUTS = [
    pytest.param({"action_mode": "joint"}, id="joint"),
    pytest.param({"action_mode": "joint", "use_torso": True, "use_mobile_base": True}, id="joint-torso-base"),
    pytest.param({"action_mode": "joint", "use_gripper": False, "use_left_arm": False}, id="joint-right-only"),
    pytest.param({"action_mode": "ee"}, id="ee"),
    pytest.param({"action_mode": "ee", "use_torso": True, "use_mobile_base": True}, id="ee-torso-base"),
]


def _connect(**kw):
    from lerobot_robot_rby1 import Rby1, Rby1Config

    robot = Rby1(Rby1Config(address="stub.invalid:1", model="a", version="1.2",
                            move_to_ready_on_connect=False, **kw))
    robot.connect()
    return robot


def _full_action(robot, **override) -> dict[str, float]:
    obs = robot.get_observation()
    action = {key: float(obs.get(key, 0.0)) for key in robot.action_features}
    action.update(override)
    return action


def test_records_sent_commands() -> None:
    from lerobot_robot_rby1 import Rby1

    assert Rby1.record_sent_action is True


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_returns_every_action_key(layout) -> None:
    """Upstream contract for record_sent_action: the return value has every action key."""
    robot = _connect(**layout)
    try:
        sent = robot.send_action(_full_action(robot))
        assert set(sent) == set(robot.action_features)
        assert all(math.isfinite(v) for v in sent.values())
    finally:
        robot.disconnect()


def test_returns_the_gripper_target_it_applied(connected_robot) -> None:
    sent = connected_robot.send_action(
        _full_action(connected_robot, **{"right_gripper_0.pos": 1.3, "left_gripper_0.pos": -0.2})
    )
    assert (sent["right_gripper_0.pos"], sent["left_gripper_0.pos"]) == (1.0, 0.0)


def test_record_loop_stores_the_clamped_command() -> None:
    """lerobot-record's loop writes the clamped command, not the teleop action, to the dataset."""
    from unittest import mock

    from lerobot.processor import make_default_processors
    from lerobot.scripts.lerobot_record import record_loop
    from lerobot.teleoperators import Teleoperator
    from lerobot.utils.feature_utils import hw_to_dataset_features

    robot = _connect(use_mobile_base=True)
    try:
        teleop_action = _full_action(robot, **{"right_arm_0.pos": 99.0, "right_gripper_0.pos": 1.3,
                                                "x.vel": 3.0, "y.vel": 4.0})
        teleop = mock.MagicMock(spec=Teleoperator)
        teleop.get_action.return_value = teleop_action
        frames: list[dict] = []
        dataset = mock.MagicMock(fps=30, features=hw_to_dataset_features(robot.action_features, "action"))
        dataset.features.update(hw_to_dataset_features(
            {k: v for k, v in robot.observation_features.items() if v is float}, "observation"))
        dataset.add_frame.side_effect = frames.append
        teleop_proc, robot_proc, obs_proc = make_default_processors()

        record_loop(robot, {"exit_early": False}, fps=30, teleop_action_processor=teleop_proc,
                    robot_action_processor=robot_proc, robot_observation_processor=obs_proc,
                    dataset=dataset, teleop=teleop, control_time_s=0.01, single_task="t")

        names = dataset.features["action"]["names"]
        recorded = dict(zip(names, frames[0]["action"], strict=True))
        cfg = robot._config
        assert recorded["right_arm_0.pos"] == pytest.approx(rby.JOINT_Q_LIMITS["right_arm_0"][1])
        assert recorded["right_gripper_0.pos"] == 1.0
        assert math.hypot(recorded["x.vel"], recorded["y.vel"]) == pytest.approx(cfg.mobile_base_max_linear_velocity)
    finally:
        robot.disconnect()
