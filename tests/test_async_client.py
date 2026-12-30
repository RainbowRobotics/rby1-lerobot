"""lerobot-async-rby1: the demo client against an in-process Pi0.5 ZMQ server and the fake SDK."""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest
import torch

from lerobot_async_inference import robot_client_demo as demo
from lerobot_async_inference.configs import RobotClientConfig
from lerobot_async_inference.helpers import TimedAction
from lerobot_async_inference.inspect_infer_record import _load_requests
from lerobot_async_inference.policy.pi05_zmq import PI05_STATE_KEYS
from lerobot_async_inference.robot_replay import ReplayConfig, load_actions, replay
from lerobot_camera_fakecam import FakeCameraConfig
from lerobot_robot_rby1 import Rby1Config


def _robot_config(**kwargs) -> Rby1Config:
    cameras = {name: FakeCameraConfig(width=64, height=48) for name in ("front", "right", "left")}
    return Rby1Config(address="stub.invalid:1", model="a", version="1.2", move_to_ready_on_connect=False,
                      joint_startup_ramp_duration=0.0, cameras=cameras, **kwargs)


def _wait(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def run_client(tmp_path, monkeypatch, start_policy_server):
    """Start a demo client on its own server; returns (client, server). Clients are stopped at teardown."""
    monkeypatch.chdir(tmp_path)  # logs/
    cleanup = []

    def start(**options):
        server = start_policy_server()
        client = demo.DemoPi05RobotClient(demo.DemoRobotClientConfig(
            robot=_robot_config(), server_address=f"127.0.0.1:{server.port}", task="pick", fps=60,
            debug_record_dir=str(tmp_path / "records"), **options,
        ))
        assert client.start()
        threads = [threading.Thread(target=client.receive_remote_actions, daemon=True),
                   threading.Thread(target=client.control_loop, daemon=True)]
        for thread in threads:
            thread.start()
        cleanup.append(client.stop)
        _wait(lambda: client.latest_action > 5)
        return client, server

    yield start
    for stop in reversed(cleanup):
        stop()


def _sessions(tmp_path):
    return sorted((tmp_path / "records").iterdir()) if (tmp_path / "records").exists() else []


def _events(session) -> list[str]:
    return [json.loads(line)["event"] for line in (session / "events.jsonl").read_text().splitlines()]


def test_recording_instruction_switch_and_latency(run_client, tmp_path) -> None:
    client, server = run_client(
        task_mirrored="pick mirrored", debug_record=True, debug_record_note="run01", extra_latency_ms=50,
    )
    assert server.requests[0]["prompt"] == "pick"
    client.select_task("b")
    _wait(lambda: server.requests[-1]["prompt"] == "pick mirrored")
    client.select_task("a")
    _wait(lambda: server.requests[-1]["prompt"] == "pick")

    client.request_debug_record_toggle()  # 'r': off
    _wait(lambda: client.recorder is None and not client._record_toggle_thread.is_alive())
    client.request_debug_record_toggle()  # 'r': on again, in a new session folder
    _wait(lambda: client.recorder is not None and not client._record_toggle_thread.is_alive())

    first, second = _sessions(tmp_path)
    meta = json.loads((first / "meta.json").read_text())
    assert meta["note"] == "run01"
    assert meta["action_names"] == PI05_STATE_KEYS
    assert _events(first).count("task_switch") == 2
    requests = _load_requests(first / "requests")
    accepted = requests["status"] == "accepted"
    assert accepted.any()
    assert (requests["request_ms"][accepted] >= 50).all()
    assert requests["raw"][int(np.argmax(accepted))].shape == (20, 16)
    assert list((first / "images" / "front").glob("*.jpg"))


def test_mirrored_instruction_needs_the_option(run_client) -> None:
    client, _ = run_client()
    client.select_task("b")
    assert client.active_task == "pick"


def test_wrist_turn_is_added_once(run_client, monkeypatch) -> None:
    """'w' turns the left wrist by the asked angle and the policy then holds the new one."""
    client, _ = run_client(wrist_nudge_deg=30.0, wrist_nudge_s=0.2, wrist_nudge_settle_s=0.5)
    sent = []
    send_action = client.robot.send_action
    monkeypatch.setattr(client.robot, "send_action", lambda a: sent.append(a["left_arm_6.pos"]) or send_action(a))
    _wait(lambda: len(sent) > 5)
    before = sent[-1]

    client.request_wrist_nudge()
    _wait(lambda: client._wrist_groups and client._wrist_groups[-1]["done"] is not None)
    count = len(sent)
    _wait(lambda: len(sent) > count + 60)  # several chunks later
    assert np.degrees(sent[-1] - before) == pytest.approx(-30.0, abs=0.5)
    assert min(sent) >= before - np.deg2rad(30.5)

    client.pause_and_ready()
    assert not client._wrist_groups


def test_pause_stops_sending_until_resume(run_client, monkeypatch) -> None:
    client, server = run_client()
    monkeypatch.setattr(client.robot, "move_to_ready_pose", lambda **kwargs: None)
    client.pause_and_ready()
    assert client.last_action is None  # the next chunk starts from the ready pose, not from the old target
    _wait(lambda: not client.ready_pose_in_progress)
    step, requests = client.latest_action, len(server.requests)
    time.sleep(0.3)
    assert (client.latest_action, len(server.requests)) == (step, requests)
    client.resume_from_pause()
    _wait(lambda: client.latest_action > step + 5)


def test_actions_go_on_while_the_cameras_are_read(run_client, monkeypatch) -> None:
    """A read that waits (for a camera frame) does not slow the actions down."""
    client, _ = run_client()
    reading, frame = threading.Event(), threading.Event()
    get_observation = client.robot.get_observation

    def waiting_read():
        reading.set()
        frame.wait(5.0)
        return get_observation()

    monkeypatch.setattr(client.robot, "get_observation", waiting_read)
    assert reading.wait(5.0)
    step = client.latest_action
    _wait(lambda: client.latest_action >= step + 5, timeout=2.0)
    frame.set()


def test_the_next_observation_is_read_as_soon_as_an_answer_has_come(run_client, monkeypatch) -> None:
    """A chunk that is due during a request is asked for again right after it."""
    client, _ = run_client(extra_latency_ms=100)
    read, left = client.robot.get_observation, []

    def counted_read():
        left.append(client.action_queue.qsize() / client.action_chunk_size)
        return read()

    monkeypatch.setattr(client.robot, "get_observation", counted_read)
    _wait(lambda: len(left) >= 6, timeout=10.0)
    threshold = client.config.chunk_size_threshold
    assert min(left) <= threshold < max(left)


def test_observations_are_read_right_after_a_step(run_client, monkeypatch) -> None:
    """The chunk starts at the last step sent: read between two steps, it would be off by up to one step."""
    client, _ = run_client(extra_latency_ms=40)
    read, send, sent, gaps = client.robot.get_observation, client.robot.send_action, [], []

    def timed_send(action):
        result = send(action)
        sent.append(time.perf_counter())
        return result

    def timed_read():
        if sent:
            gaps.append(time.perf_counter() - sent[-1])
        return read()

    monkeypatch.setattr(client.robot, "send_action", timed_send)
    monkeypatch.setattr(client.robot, "get_observation", timed_read)
    _wait(lambda: len(gaps) >= 30, timeout=10.0)
    assert np.percentile(gaps, 80) < 0.3 / 60, gaps


def test_empty_queue_holds_then_goes_on_with_the_next_step(run_client, monkeypatch) -> None:
    client, _ = run_client()
    steps, targets = [], []
    send_action = client.robot.send_action

    def record(action):
        steps.append(client.latest_action)
        targets.append(action["right_arm_0.pos"])
        return send_action(action)

    monkeypatch.setattr(client.robot, "send_action", record)
    server_free = threading.Event()
    elsewhere = client.remote_client.get_action(client._build_remote_observation(client.robot.get_observation()))
    elsewhere = {"actions": elsewhere["actions"] + 0.5}

    def late_and_elsewhere(observation):
        server_free.wait(5.0)
        return elsewhere

    monkeypatch.setattr(client.remote_client, "get_action", late_and_elsewhere)
    _wait(lambda: not client.actions_available())
    time.sleep(0.1)
    held = len(steps)
    time.sleep(0.2)
    assert len(steps) == held  # nothing is sent: the robot keeps its last target
    server_free.set()
    _wait(lambda: len(steps) >= held + 15)  # further chunks arrive on the way
    monkeypatch.undo()
    assert np.diff(steps[: held + 15]).tolist() == [1] * (held + 14)
    # 0.5 rad away: ten steps to get there, not one.
    way = np.diff(targets[held - 1 : held + 15])
    assert way.max() < 0.06
    assert way.sum() == pytest.approx(0.5, abs=1e-3)


def _merge(*, queued, incoming, last_action, latest=9, blend=10, further=()):
    """Values left in the queue after chunks of (timestep, value) pairs are merged."""
    client = demo.DemoPi05RobotClient.__new__(demo.DemoPi05RobotClient)
    client.config = RobotClientConfig(robot=_robot_config(), restart_blend_steps=blend)
    client.action_queue_lock, client.latest_action_lock = threading.Lock(), threading.Lock()
    client.latest_action = latest
    client.last_action = None if last_action is None else torch.tensor([last_action])
    client.restart_from, client.restart_step = None, -1
    client.action_queue = demo.Queue()

    def timed(pairs):
        return [TimedAction(timestamp=0.0, timestep=t, action=torch.tensor([v])) for t, v in pairs]

    for action in timed(queued):
        client.action_queue.put(action)
    for chunk in (incoming, *further):
        client._aggregate_action_queues(timed(chunk), client.config.aggregate_fn)
    return {a.get_timestep(): pytest.approx(a.get_action().item(), abs=1e-6) for a in client.action_queue.queue}


def test_chunk_after_an_empty_queue_is_blended_in() -> None:
    ones = [(t, 1.0) for t in range(5, 25)]
    ramp = {9 + i: i / 11 for i in range(1, 11)} | {t: 1.0 for t in range(20, 25)}
    assert _merge(queued=[], incoming=ones, last_action=0.0) == ramp
    # A second chunk on the way: the ramp goes on, now to its values.
    twos = [(t, 2.0) for t in range(8, 25)]
    second = {10: 1 / 11, 11: 2 / 11} | {9 + i: 2 * i / 11 for i in range(3, 11)} | {t: 1.7 for t in range(20, 25)}
    assert _merge(queued=[], incoming=ones, further=[twos], last_action=0.0) == second
    # Only the two protected actions are left: from the later one.
    left = _merge(queued=[(10, 0.0), (11, 0.0)], incoming=ones, last_action=0.5)
    assert left == {10: 0.0, 11: 0.0} | {11 + i: i / 11 for i in range(1, 11)} | {t: 1.0 for t in range(22, 25)}
    # With actions to merge with, the aggregate function decides, as before (0.3 old + 0.7 new).
    merged = _merge(queued=[(t, 0.0) for t in range(10, 15)], incoming=ones, last_action=0.0)
    assert merged == {10: 0.0, 11: 0.0, 12: 0.7, 13: 0.7, 14: 0.7} | {t: 1.0 for t in range(15, 25)}
    # Nothing to come from (first chunk, or after a pause), or switched off.
    plain = {t: 1.0 for t in range(10, 25)}
    assert _merge(queued=[], incoming=ones, last_action=None) == plain
    assert _merge(queued=[], incoming=ones, last_action=0.0, blend=0) == plain


def test_robot_is_not_disconnected_during_a_read(run_client, monkeypatch) -> None:
    client, _ = run_client()
    order, reading = [], threading.Event()
    get_observation, disconnect = client.robot.get_observation, client.robot.disconnect

    def slow_read():
        reading.set()
        time.sleep(0.2)
        observation = get_observation()
        order.append("read")
        return observation

    monkeypatch.setattr(client.robot, "get_observation", slow_read)
    monkeypatch.setattr(client.robot, "disconnect", lambda: order.append("disconnect") or disconnect())
    assert reading.wait(5.0)
    demo.RobotClient.stop(client)
    assert order[-1] == "disconnect"
    assert "read" in order


def test_queue_sizes_are_kept_only_for_the_plot(run_client) -> None:
    client, _ = run_client(debug_visualize_queue_size=True)
    assert len(client.action_queue_size) > 5
    client, _ = run_client()
    assert client.action_queue_size == []


def test_old_backend_name_and_unused_options() -> None:
    config = RobotClientConfig(robot=_robot_config(), backend="pi05_thor", actions_per_chunk=40, policy_device="cuda")
    assert config.backend == "pi05_zmq"
    with pytest.raises(ValueError, match="backend"):
        RobotClientConfig(robot=_robot_config(), backend="grpc")
    with pytest.raises(ValueError, match="restart_blend_steps"):
        RobotClientConfig(robot=_robot_config(), restart_blend_steps=-1)
    with pytest.raises(ValueError, match="extra_latency_ms"):
        demo.DemoRobotClientConfig(robot=_robot_config(), extra_latency_ms=-1)


def test_replay_accepts_old_joint_names(tmp_path, monkeypatch) -> None:
    from lerobot_robot_rby1 import Rby1

    path = tmp_path / "actions.jsonl"
    steps = [{"action": {key.removesuffix(".pos"): 0.01 * i for key in PI05_STATE_KEYS}} for i in range(6)]
    path.write_text("".join(json.dumps(step) + "\n" for step in steps))
    assert len(load_actions(path, start_index=1, max_steps=3)) == 3

    sent = []
    send_action = Rby1.send_action
    monkeypatch.setattr(Rby1, "send_action", lambda self, a: sent.append(send_action(self, a)))
    replay.__wrapped__(ReplayConfig(robot=_robot_config(), actions_file=str(path), start_index=1, max_steps=3))
    assert [round(s["right_arm_0.pos"], 3) for s in sent] == [0.01, 0.02, 0.03]
