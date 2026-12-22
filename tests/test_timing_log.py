"""Timing log (``timing_log_dir``) and ``rby1-timing-report``."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import rby1_sdk as rby
from lerobot_camera_fakecam import FakeCameraConfig
from lerobot_robot_rby1 import Rby1, Rby1Config, timing_log
from lerobot_robot_rby1.timing_log import _observation_dtype, _state_dtype, frame_time_ns, load_session
from lerobot_robot_rby1.timing_report import main, summarize

MS = 10**6


def _robot(**kw) -> Rby1:
    options = {"use_gripper": False, "move_to_ready_on_connect": False} | kw
    return Rby1(Rby1Config(address="stub.invalid:1", model="a", version="1.2", **options))


def _stamped(camera):
    """Give the fake camera the timestamp attributes of LeRobot's cameras."""
    camera.frame_lock, camera.latest_frame, camera.latest_timestamp = threading.Lock(), None, None

    def async_read(timeout_ms=200):
        camera.latest_frame, camera.latest_timestamp = camera.read(), time.perf_counter()
        return camera.latest_frame

    camera.async_read = async_read


def test_off_by_default() -> None:
    robot = _robot()
    n = len(rby.CALL_LOG)
    robot.connect()
    robot.get_observation()
    robot.disconnect()
    assert not {c[0] for c in rby.CALL_LOG[n:]} & {"sync_time", "start_state_update"}


def test_logs_states_and_observations(tmp_path) -> None:
    robot = _robot(timing_log_dir=str(tmp_path), cameras={"front": FakeCameraConfig(), "plain": FakeCameraConfig()})
    _stamped(robot.cameras["front"])  # "plain" has no timestamps, like a third-party camera
    n = len(rby.CALL_LOG)
    robot.connect()
    before = time.perf_counter_ns()
    seen = []
    for _ in range(5):
        seen.append(robot.get_observation())
        time.sleep(0.03)
    after = time.perf_counter_ns()
    robot.disconnect()
    calls = [c[0] for c in rby.CALL_LOG[n:]]
    assert calls.index("sync_time") < calls.index("start_state_update")
    assert calls.index("stop_state_update") < calls.index("disconnect")

    assert list(seen[0]) == list(robot.observation_features)  # nothing added
    (session,) = tmp_path.iterdir()
    meta, states, obs = load_session(session)
    assert meta["camera_names"] == ["front", "plain"]
    assert len(obs) == 5
    assert len(states) >= 5
    assert (np.diff(states["recv_ns"]) > 0).all()
    arm = meta["joint_names"].index("right_arm_0")
    assert obs["position"][:, arm].tolist() == [o["right_arm_0.pos"] for o in seen]
    assert ((before <= obs["camera_ns"][:, 0]) & (obs["camera_ns"][:, 0] <= after)).all()
    assert (obs["camera_ns"][:, 1] == 0).all()
    assert (obs["age_ns"] == MS).all()
    assert (np.abs(obs["utc_ns"] - obs["robot_utc_ns"]) < 50 * MS).all()  # local datetime -> UTC


def test_each_connect_writes_its_own_folder(tmp_path) -> None:
    robot = _robot(timing_log_dir=str(tmp_path))
    for _ in range(2):
        robot.connect()
        robot.disconnect()
    assert len(list(tmp_path.iterdir())) == 2


def test_failed_sync_fails_connect(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RBY1_FAKE_SYNC_FAIL", "1")
    robot = _robot(timing_log_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="sync_time"):
        robot.connect()
    assert robot._robot is None
    assert not list(tmp_path.iterdir())


def test_write_error_does_not_stop_the_robot(tmp_path, caplog) -> None:
    robot = _robot(timing_log_dir=str(tmp_path))
    robot.connect()
    robot._timing_log._files["observations"].close()
    robot.get_observation()
    robot.disconnect()
    assert "rows are missing" in caplog.text
    assert not robot.is_connected


def test_frame_time_only_for_the_frame_still_held() -> None:
    frame, newer = np.zeros(1), np.ones(1)
    camera = SimpleNamespace(frame_lock=threading.Lock(), latest_frame=frame, latest_timestamp=2.5)
    assert frame_time_ns(camera, frame) == 2_500_000_000
    camera.latest_frame = newer
    assert frame_time_ns(camera, frame) == 0
    # RealSense names its color frame differently.
    realsense = SimpleNamespace(frame_lock=threading.Lock(), latest_color_frame=frame, latest_timestamp=1.0)
    assert frame_time_ns(realsense, frame) == 1_000_000_000


@pytest.mark.parametrize("zone", ["Asia/Seoul", "UTC", "America/New_York"])
def test_sdk_timestamp_is_local_time(zone, monkeypatch) -> None:
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        utc = datetime(2026, 12, 22, 8, 0, 0, 123456, tzinfo=UTC)
        naive_local = utc.astimezone().replace(tzinfo=None)
        expected_us = (utc - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1)
        assert timing_log._utc_ns(naive_local) == expected_us * 1000
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.fixture
def known_session(tmp_path):
    """States measured every 10 ms and received 3 ms later; frames at 24 ms + k * 30 ms,
    each stored with the state measured 26 ms after it."""
    start = 10**12
    utc = 1_800_000_000 * 10**9
    states = np.zeros(200, dtype=_state_dtype(1))
    measured = start + np.arange(200) * 10 * MS
    states["recv_ns"] = measured + 3 * MS
    states["utc_ns"] = utc + states["recv_ns"]
    states["robot_utc_ns"] = utc + measured
    states["age_ns"] = 2 * MS
    states["age_ns"][0] = 12 * 3600 * 10**9
    obs = np.zeros(50, dtype=_observation_dtype(1, 2))
    frames = start + 24 * MS + np.arange(50) * 30 * MS
    obs["camera_ns"][:, 0] = frames
    obs["camera_ns"][:, 1] = frames + 7 * MS
    obs["camera_ns"][0, 1] = 0
    obs["recv_ns"] = frames + 29 * MS
    obs["utc_ns"] = utc + obs["recv_ns"]
    obs["robot_utc_ns"] = utc + frames + 26 * MS
    obs["start_ns"], obs["end_ns"] = obs["recv_ns"] - MS, obs["recv_ns"] + 4 * MS
    meta = {"format_version": 1, "joint_names": ["j"], "camera_names": ["a", "b"], "state_hz": 100.0}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    (tmp_path / "states.bin").write_bytes(states.tobytes() + b"cut off")
    (tmp_path / "observations.bin").write_bytes(obs.tobytes())
    return tmp_path


def test_report_recovers_known_offsets(known_session, capsys) -> None:
    s = summarize(known_session)
    assert s["states"] == 200
    assert s["state_delay"]["p95"] == pytest.approx(3)
    assert s["state_delay_drift"] == pytest.approx(0)
    assert (s["joint_age"]["max"], s["joint_age_missing"]) == (2, 1)
    assert s["cameras"]["a"]["recorded"]["p95"] == pytest.approx(26)
    assert s["cameras"]["a"]["nearest"]["max"] == pytest.approx(4)  # 24 ms -> state at 20 ms
    assert s["cameras"]["b"]["nearest"]["max"] == pytest.approx(1)  # 31 ms -> state at 30 ms
    assert s["cameras"]["b"]["unknown_frames"] == 1
    assert s["camera_spread"]["p50"] == pytest.approx(7)
    main([str(known_session)])
    assert "a: |state - frame|, nearest state" in capsys.readouterr().out
    main([str(known_session), "--json"])
    assert json.loads(capsys.readouterr().out) == s


def test_report_without_rows(tmp_path) -> None:
    robot = _robot(timing_log_dir=str(tmp_path), cameras={"front": FakeCameraConfig()})
    robot.connect()
    robot.disconnect()
    (session,) = tmp_path.iterdir()
    main([str(session)])
