"""lerobot_client_zmq on the fake robot: a whole-body policy, and the ready pose of key 's'."""

from __future__ import annotations

import shlex
import sys
import threading
import time
from pathlib import Path

import draccus
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fakes" / "lerobot-camera-fakecam"))

from lerobot_client_zmq.config import RobotClientConfig  # noqa: E402
from lerobot_client_zmq.rollout import ZMQRollout  # noqa: E402
from test_legacy_commands import WHOLEBODY_ROLLOUT  # noqa: E402
from test_zmq_rollout import FakeServer  # noqa: E402

META = Path(__file__).parents[1] / "lerobot-client-zmq" / "examples" / "bobbin_info.json"
# What the robot this command comes from has as its own settings (cameras: its shapes).
ROBOT_YAML = """
robot:
  model: m
  version: "1.3"
  gripper_max_open: 0.5
  move_to_ready_on_connect: false
  theta_vel_unit: rad/s
  cameras:
    front: {type: fake, width: 640, height: 480}
    right: {type: fake, width: 480, height: 640}
    left: {type: fake, width: 480, height: 640}
"""


def _wait(condition, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


@pytest.fixture()
def running(tmp_path, monkeypatch):
    """The command of the robot's shell history, running against a server that keeps the pose and turns the base."""
    import lerobot_camera_fakecam  # noqa: F401 - registers the "fake" camera type
    import rby1_sdk as rby
    from lerobot_robot_rby1 import Rby1, Rby1Config

    robot_yaml = tmp_path / "robot.yaml"
    robot_yaml.write_text(ROBOT_YAML)
    monkeypatch.setenv("RBY1_ROBOT_CONFIG", str(robot_yaml))
    server = FakeServer()
    options = shlex.split(WHOLEBODY_ROLLOUT)[3:]
    options = [o for o in options if not o.startswith(("--meta_path", "--server_address"))]
    cfg = draccus.parse(RobotClientConfig, args=[
        *options, f"--meta_path={META}", f"--server_address={server.endpoint}", "--robot.address=stub.invalid:1",
    ])

    # The chunk: the pose of the fake robot at rest, 0.5 rad/s of base yaw.
    probe = Rby1(Rby1Config(address="stub.invalid:1", action_mode="wholebody", use_torso=True, use_head=True,
                            use_mobile_base=True, cameras={}))
    probe.connect()
    obs = probe.get_observation()
    obs.update(probe._ee_poses(probe._robot.get_state()))
    names = list(probe.action_features)
    probe.disconnect()
    pose = [obs.get(name, obs.get(name.replace(".null", ".pos"), 0.0)) for name in names]
    pose[names.index("theta.vel")] = 0.5
    server.actions = np.tile(pose, (40, 1))
    server.start()

    rollout = ZMQRollout(cfg)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            rollout.run()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    yield rollout, server, rby
    rollout.shutdown_event.set()
    thread.join(timeout=20)
    server.stop()
    assert not thread.is_alive() and not errors, errors


def _yaw_rate(robot) -> float:
    command = robot._robot.last_stream_command.get("set_command")[0]
    return command.get("set_mobility_command")[0].get("set_velocity")[1]


def test_wholebody_command_runs_the_robot(running) -> None:
    rollout, server, _ = running
    _wait(lambda: len(server.observations()) >= 3)
    observation = server.observations()[-1]
    assert observation["observation/state"].shape == (24,)
    assert observation["observation/front_image"].shape == (480, 640, 3)
    assert observation["observation/left_image"].shape == (640, 480, 3)

    command = rollout.robot._robot.last_stream_command.get("set_command")[0]
    body = command.get("set_body_command")[0]
    assert type(body).__name__ == "CartesianImpedanceControlCommandBuilder"
    assert _yaw_rate(rollout.robot) == pytest.approx(0.5)  # rad/s, as in the policy's dataset


def test_pause_moves_to_the_ready_pose_and_resume_goes_on(running, monkeypatch) -> None:
    rollout, server, rby = running
    keys: list[str] = []

    def poll() -> None:  # the terminal's part of _poll_keyboard
        while keys:
            {"s": rollout._pause_and_ready, "f": rollout._resume_from_pause}[keys.pop(0)]()

    monkeypatch.setattr(rollout, "_poll_keyboard", poll)
    _wait(lambda: len(server.observations()) >= 2)
    keys.append("s")
    _wait(lambda: rollout._ready_succeeded)
    asked = len(server.observations())
    streamed = rollout.robot._robot.n_stream_commands
    time.sleep(0.3)
    assert rollout.robot._robot.n_stream_commands == streamed  # paused: the ready pose is held, nothing is sent
    keys.append("f")
    _wait(lambda: rollout.robot._robot.n_stream_commands > streamed + 5)
    assert len(server.observations()) > asked
    assert _yaw_rate(rollout.robot) == pytest.approx(0.5)


def test_the_command_rate_holds_with_slow_cameras_and_a_slow_server(running, monkeypatch) -> None:
    """Neither the read of an observation nor the answer of the server may hold back the control loop."""
    rollout, server, _ = running
    _wait(lambda: rollout.robot is not None and rollout._has_sent_action)
    robot = rollout.robot
    read, send = robot.get_observation, robot.send_action
    readers, sent = set(), []

    def slow_read():
        readers.add(threading.current_thread().name)
        time.sleep(0.1)  # three control steps
        return read()

    def timed_send(action):
        sent.append(time.perf_counter())
        return send(action)

    monkeypatch.setattr(robot, "get_observation", slow_read)
    monkeypatch.setattr(robot, "send_action", timed_send)
    server.delay = 0.3
    time.sleep(3.0)
    steps = np.diff(sent)
    assert readers == {"zmq-inference"}
    assert np.mean(steps) == pytest.approx(1 / 30, rel=0.05)
    assert np.percentile(steps, 95) < 0.05


def test_the_next_observation_is_read_as_soon_as_an_answer_has_come(running, monkeypatch) -> None:
    """A chunk that is due during a request is asked for again right after it, as before the split."""
    rollout, server, _ = running
    server.delay = 0.1  # 3 of 40 steps: about 35 are left after an answer, more than the threshold (0.8: 32)
    _wait(lambda: len(server.observations()) >= 2)
    read, left = rollout.robot.get_observation, []

    def counted_read():
        left.append(rollout._action_queue_size())
        return read()

    monkeypatch.setattr(rollout.robot, "get_observation", counted_read)
    _wait(lambda: len(left) >= 6)
    assert max(left) > 32 and min(left) <= 32


def test_observations_are_read_right_after_a_step(running, monkeypatch) -> None:
    """The chunk starts at the last step sent: read between two steps, it would be off by up to one step."""
    rollout, server, _ = running
    server.delay = 0.115  # answers come half-way between two steps
    _wait(lambda: rollout.robot is not None and rollout._has_sent_action)
    read, send, sent, gaps = rollout.robot.get_observation, rollout.robot.send_action, [], []

    def timed_send(action):
        result = send(action)
        sent.append(time.perf_counter())
        return result

    def timed_read():
        if sent:
            gaps.append(time.perf_counter() - sent[-1])
        return read()

    monkeypatch.setattr(rollout.robot, "send_action", timed_send)
    monkeypatch.setattr(rollout.robot, "get_observation", timed_read)
    _wait(lambda: len(gaps) >= 20)
    assert np.percentile(gaps, 80) < 0.3 / 30, gaps
