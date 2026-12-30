"""rby1-zmq-rollout: chunk bookkeeping and a whole-body rollout against a fake policy server."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zmq")
pytest.importorskip("msgpack")

sys.path.insert(0, str(Path(__file__).parent / "fakes" / "lerobot-camera-fakecam"))

from lerobot_robot_rby1 import zmq_rollout as zr  # noqa: E402

ADDRESS = "stub.invalid:1"
CHUNK = 20


# ── ChunkQueue ──────────────────────────────────────────────────────────────
def _chunk(n: int, offset: float = 0.0) -> np.ndarray:
    return (np.arange(n, dtype=np.float64) + offset)[:, None]


def _const(n: int, value: float) -> np.ndarray:
    return np.full((n, 1), value)


def _run(queue: zr.ChunkQueue, steps: range) -> list[float]:
    return [float(queue.pop(step)[0]) for step in steps]


def test_queue_asks_after_actions_per_chunk() -> None:
    queue = zr.ChunkQueue(actions_per_chunk=3, min_queue=0)
    assert queue.wants_chunk  # empty
    queue.update(_chunk(10), obs_step=0, step=0)
    for step in (0, 1):
        assert queue.pop(step)[0] == step
        assert not queue.wants_chunk
    queue.pop(2)
    assert queue.wants_chunk


def test_queue_asks_when_running_low() -> None:
    queue = zr.ChunkQueue(actions_per_chunk=100, min_queue=2)
    queue.update(_chunk(4), obs_step=0, step=0)
    queue.pop(0)
    assert len(queue) == 3 and not queue.wants_chunk
    queue.pop(1)
    assert len(queue) == 2 and queue.wants_chunk


def test_queue_skips_the_actions_that_are_already_past() -> None:
    queue = zr.ChunkQueue(actions_per_chunk=3, min_queue=0)
    queue.update(_chunk(10), obs_step=0, step=0)
    _run(queue, range(5))
    # Observation of step 3, answer at step 5: actions 0 and 1 are in the past.
    assert queue.update(_chunk(10, offset=100.0), obs_step=3, step=5) == 8
    assert queue.pop(5)[0] == 102.0
    assert not queue.wants_chunk  # the count restarts with the new chunk


def test_queue_asks_earlier_when_answers_are_slow() -> None:
    queue = zr.ChunkQueue(actions_per_chunk=100, min_queue=2)
    queue.update(_chunk(20), obs_step=0, step=6)  # the answer took 6 ticks: 14 left
    _run(queue, range(6, 11))
    assert len(queue) == 9 and not queue.wants_chunk
    queue.pop(11)
    assert len(queue) == 8 and queue.wants_chunk  # min_queue + 6


def test_queue_keeps_its_actions_when_the_chunk_is_too_late() -> None:
    queue = zr.ChunkQueue(actions_per_chunk=3, min_queue=0)
    queue.update(_chunk(10), obs_step=0, step=0)
    assert queue.update(_chunk(4, offset=100.0), obs_step=0, step=4) == 0
    assert queue.pop(4)[0] == 4.0


def test_queue_empty_pop() -> None:
    queue = zr.ChunkQueue(3, 0)
    assert queue.pop(0) is None
    queue.update(_chunk(2), obs_step=0, step=0)
    assert _run(queue, range(2)) == [0.0, 1.0]
    assert queue.pop(2) is None and len(queue) == 0


def test_queue_rejects_an_unknown_merge() -> None:
    with pytest.raises(ValueError, match="chunk_merge"):
        zr.ChunkQueue(3, 0, merge="average")


# ── Merging overlapping chunks ──────────────────────────────────────────────
def test_latest_switches_at_once() -> None:
    queue = zr.ChunkQueue(30, 0, merge="latest", blend_steps=3)
    queue.update(_const(20, 0.0), obs_step=0, step=0)
    _run(queue, range(4))
    queue.update(_const(20, 1.0), obs_step=2, step=4)
    assert _run(queue, range(4, 6)) == [1.0, 1.0]


def test_blend_fades_from_the_old_chunk_to_the_new_one() -> None:
    queue = zr.ChunkQueue(30, 0, merge="blend", blend_steps=3)
    queue.update(_const(20, 0.0), obs_step=0, step=0)
    assert _run(queue, range(4)) == [0.0] * 4
    queue.update(_const(20, 1.0), obs_step=2, step=4)
    assert _run(queue, range(4, 9)) == pytest.approx([0.25, 0.5, 0.75, 1.0, 1.0])
    assert len(queue._chunks) == 1  # the old chunk is gone once the new one is in


def test_blend_of_three_chunks_stays_between_them() -> None:
    queue = zr.ChunkQueue(30, 0, merge="blend", blend_steps=3)
    queue.update(_const(20, 0.0), obs_step=0, step=0)
    queue.update(_const(20, 1.0), obs_step=0, step=1)
    assert queue.pop(1)[0] == pytest.approx(0.25)
    queue.update(_const(20, 2.0), obs_step=0, step=2)
    # newest 1/4; the middle one 2/4 of the remaining 3/4; the oldest the rest.
    assert queue.pop(2)[0] == pytest.approx(0.25 * 2.0 + 0.75 * 0.5 * 1.0)
    assert _run(queue, range(3, 6))[-1] == pytest.approx(2.0)


def test_blend_uses_the_new_chunk_alone_when_the_old_one_ran_out() -> None:
    queue = zr.ChunkQueue(30, 0, merge="blend", blend_steps=5)
    queue.update(_const(3, 0.0), obs_step=0, step=0)
    queue.update(_const(20, 1.0), obs_step=2, step=2)
    assert queue.pop(2)[0] == pytest.approx(1 / 6)
    assert queue.pop(3)[0] == 1.0  # the old chunk ended at step 3


def test_blend_steps_zero_is_latest() -> None:
    queue = zr.ChunkQueue(30, 0, merge="blend", blend_steps=0)
    queue.update(_const(20, 0.0), obs_step=0, step=0)
    queue.update(_const(20, 1.0), obs_step=0, step=1)
    assert queue.pop(1)[0] == 1.0


def test_ensemble_weights_follow_the_coefficient() -> None:
    coeff = 0.5
    queue = zr.ChunkQueue(1, 0, merge="ensemble", blend_steps=0, ensemble_coeff=coeff)
    queue.update(_const(20, 0.0), obs_step=0, step=0)
    queue.update(_const(20, 1.0), obs_step=1, step=1)
    queue.update(_const(20, 2.0), obs_step=2, step=2)
    weights = np.exp(-coeff * np.arange(3))  # oldest first
    assert queue.pop(2)[0] == pytest.approx(weights @ [0.0, 1.0, 2.0] / weights.sum())


def test_ensemble_drops_a_chunk_that_ran_out() -> None:
    queue = zr.ChunkQueue(1, 0, merge="ensemble", blend_steps=0, ensemble_coeff=0.0)
    queue.update(_const(3, 0.0), obs_step=0, step=0)
    queue.update(_const(20, 1.0), obs_step=1, step=1)
    assert _run(queue, range(1, 5)) == pytest.approx([0.5, 0.5, 1.0, 1.0])


def test_ensemble_fades_chunks_in_and_out() -> None:
    queue = zr.ChunkQueue(1, 0, merge="ensemble", blend_steps=3, ensemble_coeff=0.0)
    queue.update(_const(60, 1.0), obs_step=-20, step=-20)  # at full weight, ends at step 40
    queue.update(_const(6, 0.0), obs_step=0, step=0)        # covers steps 0 .. 5
    # The short chunk weighs 1/4, 2/4, 3/4 coming in and 3/4, 2/4, 1/4 going out.
    short = np.array([0.25, 0.5, 0.75, 0.75, 0.5, 0.25, 0.0])
    assert _run(queue, range(7)) == pytest.approx(list(1.0 / (1.0 + short)))


def test_ensemble_single_fading_chunk_is_used_as_is() -> None:
    queue = zr.ChunkQueue(1, 0, merge="ensemble", blend_steps=5, ensemble_coeff=0.01)
    queue.update(_chunk(4), obs_step=0, step=0)
    assert _run(queue, range(4)) == [0.0, 1.0, 2.0, 3.0]


def test_rotation_vectors_are_blended_as_rotations() -> None:
    names = ["right_ee.x", "right_ee.wx", "right_ee.wy", "right_ee.wz", "head_0.pos"]
    groups = zr.rotvec_groups(names)
    assert groups == [[1, 2, 3]]
    # 170 deg and 190 deg (= -170 deg) about z: halfway is 180 deg, not 0.
    a = np.array([0.0, 0.0, 0.0, np.deg2rad(170.0), 1.0])
    b = np.array([1.0, 0.0, 0.0, np.deg2rad(-170.0), 3.0])
    out = zr.combine(np.stack([a, b]), np.array([0.5, 0.5]), groups)
    assert out[0] == pytest.approx(0.5) and out[4] == pytest.approx(2.0)
    assert np.linalg.norm(out[1:4]) == pytest.approx(np.pi, abs=1e-6)
    # A quarter of the way from a to b: 175 deg.
    out = zr.combine(np.stack([a, b]), np.array([0.75, 0.25]), groups)
    assert out[3] == pytest.approx(np.deg2rad(175.0), abs=1e-3)


def test_wholebody_rotation_groups() -> None:
    names = [f"{g}_ee.{s}" for g in ("torso", "right", "left") for s in ("x", "y", "z", "wx", "wy", "wz")]
    names += ["head_0.pos", "x.vel"]
    assert zr.rotvec_groups(names) == [[3, 4, 5], [9, 10, 11], [15, 16, 17]]


# ── Wire format ─────────────────────────────────────────────────────────────
def test_pack_roundtrip() -> None:
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    data = zr.unpack(zr.pack({"endpoint": "get_action", "data": {"observation": {"img": image, "task": "t"}}}))
    out = data["data"]["observation"]
    assert out["task"] == "t" and out["img"].dtype == np.uint8 and np.array_equal(out["img"], image)


def test_normalize_endpoint() -> None:
    assert zr.normalize_endpoint("10.0.0.2:5555") == "tcp://10.0.0.2:5555"
    assert zr.normalize_endpoint("ipc:///tmp/p") == "ipc:///tmp/p"


def test_check_chunk_rejects_wrong_dimension() -> None:
    with pytest.raises(zr.PolicyServerError, match="shape"):
        zr.check_chunk({"actions": np.zeros((5, 16), dtype=np.float32)}, 31)
    with pytest.raises(zr.PolicyServerError, match="non-finite"):
        zr.check_chunk({"actions": np.full((5, 31), np.nan, dtype=np.float32)}, 31)


# ── Fake policy server ──────────────────────────────────────────────────────
class FakeServer(threading.Thread):
    """REP server speaking the act_zmq_policy_server.py protocol."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        import zmq

        self._zmq = zmq
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REP)
        self._sock.setsockopt(zmq.RCVTIMEO, 50)
        self._sock.setsockopt(zmq.LINGER, 0)
        port = self._sock.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = f"127.0.0.1:{port}"
        self.actions: np.ndarray | None = None  # the chunk get_action returns
        self.error: str | None = None
        self.delay = 0.0
        self.silent = False  # receive but never answer
        self.requests: list[tuple[str, dict]] = []
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                request = zr.unpack(self._sock.recv())
            except self._zmq.Again:
                continue
            self.requests.append((request["endpoint"], request.get("data") or {}))
            if self.silent:
                # A REP socket must answer before the next recv: start over.
                self._sock.close()
                self._sock = self._ctx.socket(self._zmq.REP)
                self._sock.setsockopt(self._zmq.RCVTIMEO, 50)
                self._sock.setsockopt(self._zmq.LINGER, 0)
                self._sock.bind(f"tcp://{self.endpoint}")
                continue
            time.sleep(self.delay)
            if request["endpoint"] == "ping":
                response = True
            elif request["endpoint"] == "reset":
                response = {"ok": True}
            elif self.error:
                response = {"error": self.error}
            else:
                response = {"actions": self.actions.astype(np.float32)}
            self._sock.send(zr.pack(response))
        self._sock.close()
        self._ctx.term()

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=2)

    def observations(self) -> list[dict]:
        return [data["observation"] for endpoint, data in self.requests if endpoint == "get_action"]


@pytest.fixture()
def server():
    srv = FakeServer()
    srv.start()
    yield srv
    srv.stop()


@pytest.fixture()
def link(server):
    lnk = zr.PolicyLink(zr.normalize_endpoint(server.endpoint), timeout_ms=300)
    lnk.start()
    yield lnk
    lnk.close()


@pytest.fixture()
def wb_robot():
    import lerobot_camera_fakecam  # noqa: F401 - registers the "fake" camera type
    from lerobot_camera_fakecam import FakeCameraConfig
    from lerobot_robot_rby1 import Rby1, Rby1Config

    robot = Rby1(Rby1Config(
        address=ADDRESS, model="m", version="1.3", action_mode="wholebody", use_torso=True,
        use_head=True, use_mobile_base=True, move_to_ready_on_connect=False,
        cameras={"front": FakeCameraConfig(width=64, height=48),
                 "left": FakeCameraConfig(width=48, height=64)},
    ))
    robot.connect()
    yield robot
    robot.disconnect()


def _hold_chunk(robot, n: int = CHUNK) -> np.ndarray:
    """A chunk that keeps the measured pose; theta.vel carries the action index + 1."""
    obs = robot.get_observation()
    obs.update(robot._ee_poses(robot._robot.get_state()))
    action = {k: float(obs[k]) for k in robot.action_features if k in obs}
    for side in ("right", "left"):
        for i in range(3):
            action[f"{side}_arm_{i}.null"] = float(obs[f"{side}_arm_{i}.pos"])
    action.update({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
    names = list(robot.action_features)
    chunk = np.tile([action[k] for k in names], (n, 1))
    chunk[:, names.index("theta.vel")] = 0.001 * (np.arange(n) + 1)
    return chunk


def _cfg(server, **overrides) -> zr.ZmqRolloutConfig:
    base = dict(robot=None, server=server.endpoint, fps=30, duration_s=1.0, actions_per_chunk=5,
                min_queue=2, timeout_ms=300, confirm_start=False, log_interval_s=0.5)
    base.update(overrides)
    return zr.ZmqRolloutConfig(**base)


# ── PolicyLink ──────────────────────────────────────────────────────────────
def test_link_ping(link) -> None:
    assert link.call("ping") is True


def test_link_reports_server_errors(server, link) -> None:
    server.error = "State needs 24 values, got 22"
    with pytest.raises(zr.PolicyServerError, match="State needs 24"):
        link.call("get_action", {"observation": {}})


def test_link_recovers_after_a_timeout(server, link) -> None:
    server.silent = True
    with pytest.raises(TimeoutError):
        link.call("ping")
    server.silent = False
    assert link.call("ping") is True


# ── Rollout ─────────────────────────────────────────────────────────────────
def test_wholebody_layout(wb_robot) -> None:
    assert len(wb_robot.action_features) == 31
    assert len(zr.state_names(wb_robot)) == 24
    assert zr.camera_names(wb_robot) == ["front", "left"]


def test_rollout_sends_observations_and_executes_actions(server, link, wb_robot) -> None:
    server.actions = _hold_chunk(wb_robot)
    before = wb_robot._robot.n_stream_commands
    zr.run_rollout(wb_robot, link, _cfg(server))

    observations = server.observations()
    assert len(observations) >= 3  # the first chunk, then one about every 5 actions
    obs = observations[-1]
    assert obs["observation.state"].shape == (24,) and obs["observation.state"].dtype == np.float32
    assert obs["observation.images.front"].shape == (48, 64, 3)
    assert obs["observation.images.left"].shape == (64, 48, 3)
    assert obs["observation.images.front"].dtype == np.uint8
    assert server.requests[0][0] == "reset"

    sent = wb_robot._robot.n_stream_commands - before
    assert 20 <= sent <= 31  # ~30 ticks in 1 s
    # Chunks are replaced every ~5 actions, so the executed index stays small.
    assert 0.001 <= wb_robot._last_sent["theta.vel"] < 0.001 * 12


@pytest.mark.parametrize("merge", ["latest", "ensemble"])
def test_rollout_runs_with_every_chunk_merge(server, link, wb_robot, merge) -> None:
    server.actions = _hold_chunk(wb_robot)
    before = wb_robot._robot.n_stream_commands
    zr.run_rollout(wb_robot, link, _cfg(server, chunk_merge=merge, actions_per_chunk=1, duration_s=0.7))
    assert wb_robot._robot.n_stream_commands - before >= 14
    assert len(server.observations()) >= 5  # asks again as soon as the answer is in
    assert 0.001 <= wb_robot._last_sent["theta.vel"] < 0.001 * 12


def test_rollout_dry_run_sends_nothing(server, link, wb_robot) -> None:
    server.actions = _hold_chunk(wb_robot)
    before = wb_robot._robot.n_stream_commands
    zr.run_rollout(wb_robot, link, _cfg(server, dry_run=True, duration_s=0.4))
    assert wb_robot._robot.n_stream_commands == before
    assert server.observations()


def test_rollout_rejects_a_far_first_target(server, link, wb_robot) -> None:
    chunk = _hold_chunk(wb_robot)
    chunk[:, list(wb_robot.action_features).index("right_ee.x")] += 0.5
    server.actions = chunk
    before = wb_robot._robot.n_stream_commands
    with pytest.raises(zr.PolicyServerError, match="right_ee"):
        zr.run_rollout(wb_robot, link, _cfg(server))
    assert wb_robot._robot.n_stream_commands == before


def test_rollout_rejects_a_policy_with_another_action_layout(server, link, wb_robot) -> None:
    server.actions = np.zeros((CHUNK, 16))
    with pytest.raises(zr.PolicyServerError, match="shape"):
        zr.run_rollout(wb_robot, link, _cfg(server))


def test_rollout_holds_when_the_server_stops_answering(server, link, wb_robot) -> None:
    server.actions = _hold_chunk(wb_robot, n=8)
    stop_answering = threading.Timer(0.1, lambda: setattr(server, "silent", True))
    stop_answering.start()
    try:
        zr.run_rollout(wb_robot, link, _cfg(server, duration_s=1.2))
    finally:
        stop_answering.cancel()
    # The queue ran dry: the last command is a hold (base stopped), not a policy action.
    assert wb_robot._last_sent["theta.vel"] == 0.0
    assert wb_robot._last_sent["x.vel"] == 0.0
