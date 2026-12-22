"""Timing log: when each joint state and camera frame of a session was measured.

Enabled with ``--robot.timing_log_dir=<dir>``. Observations, actions and
datasets stay exactly as they are; every connect() writes its own folder::

    <dir>/<YYYYmmdd_HHMMSS>/
        meta.json          clocks, joint and camera names, row layouts
        states.bin         RobotState stream (100 Hz), independent of the control loop
        observations.bin   one row per get_observation() call

``rby1-timing-report <folder>`` summarises it; :func:`load_session` returns the
rows as numpy arrays.

Clocks: ``*_ns`` columns without "utc" are ``time.perf_counter_ns()`` of this
computer, the clock of LeRobot's ``latest_timestamp``. ``robot_utc_ns`` is
``RobotState.timestamp``, which rby1-sdk shifts to this computer's UTC after
``sync_time()``; ``utc_ns`` is this computer's UTC when that state was received.

``camera_ns`` is taken when LeRobot has read and converted the frame, NOT at
exposure: the camera's own delay is not visible in this log.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
STATE_HZ = 100.0
SYNC_ATTEMPTS = 3
FLUSH_INTERVAL_S = 0.2
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _state_dtype(n_joints: int) -> list[tuple]:
    return [
        ("recv_ns", "<i8"),
        ("utc_ns", "<i8"),
        ("robot_utc_ns", "<i8"),
        ("age_ns", "<i8", (n_joints,)),  # time_since_last_update of each joint
        ("position", "<f8", (n_joints,)),
    ]


def _observation_dtype(n_joints: int, n_cameras: int) -> list[tuple]:
    return [
        ("start_ns", "<i8"),  # get_observation() entered
        *_state_dtype(n_joints),  # the state it returned
        ("camera_ns", "<i8", (n_cameras,)),  # frames it returned; 0 = unknown
        ("end_ns", "<i8"),
    ]


def _utc_ns(stamp: datetime) -> int:
    """RobotState.timestamp (a naive local datetime from pybind11) as UTC ns."""
    return _duration_ns(stamp.astimezone(UTC) - _EPOCH)


def _duration_ns(value: timedelta) -> int:
    return value // timedelta(microseconds=1) * 1000


def frame_time_ns(camera: Any, frame: Any) -> int:
    """``latest_timestamp`` of ``frame``, or 0 if the camera has none for it.

    A newer frame can arrive between async_read() and this call, so the
    timestamp is used only while the camera still holds that very frame.
    """
    lock = getattr(camera, "frame_lock", None)
    if lock is None:
        return 0
    with lock:
        newest = getattr(camera, "latest_color_frame", None)
        if newest is None:
            newest = getattr(camera, "latest_frame", None)
        stamp = getattr(camera, "latest_timestamp", None)
    return round(stamp * 1e9) if stamp is not None and newest is frame else 0


class TimingLog:
    """Writes one session. The SDK and control threads only queue small rows."""

    def __init__(self, robot: Any, joint_names: list[str], camera_names: list[str], root: str | Path) -> None:
        self._robot = robot
        n = len(joint_names)
        self._dtypes = {
            "states": np.dtype(_state_dtype(n)),
            "observations": np.dtype(_observation_dtype(n, len(camera_names))),
        }
        self._meta = {
            "format_version": FORMAT_VERSION,
            "joint_names": list(joint_names),
            "camera_names": list(camera_names),
            "state_hz": STATE_HZ,
        }
        self._root = Path(root).expanduser()
        self.path: Path | None = None
        self._files: dict[str, Any] = {}
        self._queue: SimpleQueue[tuple[str, tuple]] = SimpleQueue()
        self._stop = threading.Event()
        self._writer: threading.Thread | None = None
        self._streaming = False
        self._n_states = 0
        self._warned = False

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Sync the clocks and start logging; raises if either is impossible."""
        # Before the state stream starts: a sync shifts the timestamps that follow it.
        if not any(self._robot.sync_time() for _ in range(SYNC_ATTEMPTS)):
            raise RuntimeError("timing_log_dir is set, but RB-Y1 sync_time() failed; no usable timestamps.")
        self._state_row(self._robot.get_state())  # an unsupported SDK fails here, not while recording
        self.path = self._new_folder()
        self._meta["start_ns"] = time.perf_counter_ns()
        self._meta["start_utc_ns"] = time.time_ns()
        (self.path / "meta.json").write_text(json.dumps(self._meta, indent=2) + "\n")
        self._files = {name: open(self.path / f"{name}.bin", "wb") for name in self._dtypes}  # noqa: SIM115
        self._writer = threading.Thread(target=self._write_loop, daemon=True, name="Rby1TimingLog")
        self._writer.start()
        self._robot.start_state_update(self._on_state, STATE_HZ)
        self._streaming = True
        logger.info(f"RB-Y1 timing log: {self.path}")

    def stop(self) -> None:
        """Idempotent. Flushes every queued row."""
        try:
            if self._streaming:
                self._streaming = False
                self._robot.stop_state_update()
                if self._n_states == 0:
                    # rby1-sdk ignores start_state_update() while another stream runs on the robot.
                    logger.error("RB-Y1 timing log: no state arrived; is another state stream in use?")
        finally:
            self._stop.set()
            if self._writer is not None:
                self._writer.join()
                self._writer = None
            for file in self._files.values():
                file.close()
            self._files = {}

    def _new_folder(self) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for suffix in ("", *(f"_{i}" for i in range(1, 100))):
            path = self._root / (stamp + suffix)
            try:
                path.mkdir(parents=True)
                return path
            except FileExistsError:
                continue
        raise FileExistsError(f"No free timing log folder for {self._root / stamp}")

    # ------------------------------------------------------------- hot path
    def read_state(self) -> tuple[Any, tuple]:
        """get_state() plus the row describing it."""
        state = self._robot.get_state()
        return state, self._state_row(state)

    def observation(self, start_ns: int, state_row: tuple, camera_ns: list[int]) -> None:
        self._queue.put(("observations", (start_ns, *state_row, camera_ns, time.perf_counter_ns())))

    @staticmethod
    def _state_row(state: Any) -> tuple:
        recv_ns, utc_ns = time.perf_counter_ns(), time.time_ns()
        return (
            recv_ns,
            utc_ns,
            _utc_ns(state.timestamp),
            [_duration_ns(joint.time_since_last_update) for joint in state.joint_states],
            np.array(state.position, dtype=np.float64),
        )

    def _on_state(self, state: Any) -> None:
        """SDK thread; the next state is read only after this returns. Must not raise."""
        try:
            self._queue.put(("states", self._state_row(state)))
            self._n_states += 1
        except Exception as exc:  # noqa: BLE001
            self._warn("state callback", exc)

    def _warn(self, step: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            logger.error(f"RB-Y1 timing log: {step} failed, rows are missing: {exc!r}")

    # --------------------------------------------------------------- writer
    def _write_loop(self) -> None:
        while True:
            stopping = self._stop.wait(FLUSH_INTERVAL_S)
            rows: dict[str, list[tuple]] = {name: [] for name in self._dtypes}
            try:
                while True:
                    name, row = self._queue.get_nowait()
                    rows[name].append(row)
            except Empty:
                pass
            for name, items in rows.items():
                if items:
                    try:
                        self._files[name].write(np.array(items, dtype=self._dtypes[name]).tobytes())
                        self._files[name].flush()
                    except Exception as exc:  # noqa: BLE001 - e.g. disk full; recording goes on
                        self._warn(f"writing {name}", exc)
            if stopping:
                return


def load_session(path: str | Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """``(meta, states, observations)``; a row cut off by a crash is dropped."""
    path = Path(path).expanduser()
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: timing log format {meta.get('format_version')}, expected {FORMAT_VERSION}.")
    n = len(meta["joint_names"])

    def read(name: str, dtype: list[tuple]) -> np.ndarray:
        data = (path / f"{name}.bin").read_bytes()
        row = np.dtype(dtype)
        return np.frombuffer(data, dtype=row, count=len(data) // row.itemsize)

    return meta, read("states", _state_dtype(n)), read("observations", _observation_dtype(n, len(meta["camera_names"])))
