"""Run a policy served over ZMQ on the RB-Y1 (``rby1-zmq-rollout``).

``lerobot-rollout`` keeps only ``.pos`` / ``.vel`` action keys, so it cannot
drive ``action_mode="ee"`` or ``"wholebody"``. This client talks to a chunk
policy server directly and feeds every action key to ``Rby1.send_action``.

Server protocol (openpi-style, e.g. ``act_zmq_policy_server.py``), msgpack over
a REQ/REP socket::

    request : {"endpoint": "ping" | "reset" | "get_action",
               "data": {"observation": {"observation.state": float32 (S,),
                                        "observation.images.<cam>": uint8 (H, W, 3),
                                        "task": str}}}
    response: {"actions": float32 (chunk, action_dim)}  |  {"error": str}

Numpy arrays travel as ``{"__ndarray_class__": True, "as_npy": <np.save bytes>}``.

The state vector is the robot's float observation features and the action
vector its action features, both in feature order -- the order ``lerobot-record``
stores them in. Start the robot with the same ``--robot.*`` options as the
recording.

Example::

    python -m lerobot_robot_rby1.zmq_rollout \\
        --robot.type=rby1 --robot.address=192.168.30.1:50051 \\
        --robot.action_mode=wholebody \\
        --robot.use_torso=true --robot.use_head=true --robot.use_mobile_base=true \\
        --server=192.168.0.10:5555
"""

# No "from __future__ import annotations": lerobot's parser.wrap reads the
# config class from the rollout() annotation and needs the class, not a string.

import io
import logging
import math
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from lerobot.configs import parser
from lerobot.robots import Robot, RobotConfig, make_robot_from_config
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)

STATE_KEY = "observation.state"
IMAGE_PREFIX = "observation.images."
_EE_GROUPS = ("torso_ee", "right_ee", "left_ee")


class PolicyServerError(RuntimeError):
    """The server answered with an error, or with something that cannot be executed."""


@dataclass
class ZmqRolloutConfig:
    robot: RobotConfig
    # Policy server, "host:port" or a full ZMQ endpoint ("tcp://host:port").
    server: str = "127.0.0.1:5555"
    # Control rate; must be the fps of the training dataset.
    fps: int = 30
    # Sent as "task" (ACT ignores it; language-conditioned policies use it).
    task: str = ""
    # Stop after this many seconds (None: run until Ctrl-C).
    duration_s: float | None = None
    # A new chunk is requested after this many actions of the current one were
    # executed. The current chunk keeps running until the new one arrives.
    actions_per_chunk: int = 30
    # ... or as soon as this few actions are left, plus the number of ticks
    # the last answer took, whichever comes first.
    min_queue: int = 5
    # How a new chunk joins the actions that are still to be executed:
    #   "latest"   - switch to the new chunk at once.
    #   "blend"    - cross-fade from the old chunk to the new one over blend_steps.
    #   "ensemble" - average every chunk that predicts the current tick (ACT's
    #                temporal ensembling); use a small actions_per_chunk so that
    #                several chunks overlap.
    chunk_merge: str = "blend"
    # Ticks a new chunk takes to reach its full weight ("blend", "ensemble").
    # In "ensemble" a chunk also fades out over its last blend_steps actions.
    blend_steps: int = 10
    # "ensemble": the k-th oldest chunk weighs exp(-coeff * k). Positive values
    # favour older predictions (ACT uses 0.01), negative ones newer predictions.
    ensemble_coeff: float = 0.01
    # A request without an answer for this long is dropped and sent again.
    timeout_ms: int = 5000
    # Abort before the first action when its torso / hand target is further
    # than this from the measured pose, in metres (0 disables the check).
    max_start_jump_m: float = 0.2
    # Wait for Enter between the checks and the first action.
    confirm_start: bool = True
    # Connect, read observations and query the server, but send no action.
    dry_run: bool = False
    # Seconds between status lines.
    log_interval_s: float = 2.0


# ── Wire format ─────────────────────────────────────────────────────────────
def pack(data: Any) -> bytes:
    import msgpack

    def encode(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            buf = io.BytesIO()
            np.save(buf, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        raise TypeError(f"Non-serializable type: {type(obj)}")

    return msgpack.packb(data, default=encode, use_bin_type=True)


def unpack(data: bytes) -> Any:
    import msgpack

    def decode(obj: Any) -> Any:
        if isinstance(obj, dict) and "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    return msgpack.unpackb(data, object_hook=decode, raw=False, strict_map_key=False)


def normalize_endpoint(server: str) -> str:
    return server if "://" in server else f"tcp://{server}"


# ── Server link ─────────────────────────────────────────────────────────────
class PolicyLink(threading.Thread):
    """One request at a time to the policy server, off the control loop.

    Serialising three camera images and waiting for the answer takes longer
    than a control tick, so both happen on this thread. The REQ socket lives
    here; after a timeout it is replaced, because a REQ socket that missed its
    reply cannot send again.
    """

    def __init__(self, endpoint: str, timeout_ms: int) -> None:
        super().__init__(name="rby1-policy-link", daemon=True)
        self._endpoint = endpoint
        self._timeout_ms = timeout_ms
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._done = threading.Event()
        self._job: tuple[Any, str, Any] | None = None
        self._result: tuple[Any, Any, float] | None = None
        self._busy = False
        self._closed = False

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def submit(self, tag: Any, endpoint: str, data: Any = None) -> bool:
        """Start a request; False when the previous one is still running."""
        with self._lock:
            if self._busy or self._closed:
                return False
            self._busy = True
            self._job = (tag, endpoint, data)
            self._done.clear()
        self._wake.set()
        return True

    def take(self) -> tuple[Any, Any, float] | None:
        """(tag, response or exception, seconds) of a finished request, once."""
        with self._lock:
            result, self._result = self._result, None
            return result

    def call(self, endpoint: str, data: Any = None) -> Any:
        """Blocking request; raises what went wrong."""
        if not self.submit(None, endpoint, data):
            raise RuntimeError("policy link is busy")
        self._done.wait()
        _, response, _ = self.take()
        if isinstance(response, Exception):
            raise response
        return response

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._wake.set()

    def run(self) -> None:
        import zmq

        ctx = zmq.Context()

        def connect() -> Any:
            sock = ctx.socket(zmq.REQ)
            sock.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
            sock.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(self._endpoint)
            return sock

        sock = connect()
        try:
            while True:
                self._wake.wait()
                self._wake.clear()
                with self._lock:
                    if self._closed:
                        return
                    job, self._job = self._job, None
                if job is None:
                    continue
                tag, endpoint, data = job
                start = time.perf_counter()
                try:
                    sock.send(pack({"endpoint": endpoint, "data": data}))
                    response: Any = unpack(sock.recv())
                    if isinstance(response, dict) and "error" in response:
                        response = PolicyServerError(f"policy server: {response['error']}")
                except zmq.Again:
                    sock.close()
                    sock = connect()
                    response = TimeoutError(
                        f"no answer from {self._endpoint} within {self._timeout_ms} ms ({endpoint})"
                    )
                except Exception as exc:  # noqa: BLE001 - reported to the caller
                    sock.close()
                    sock = connect()
                    response = exc
                with self._lock:
                    self._result = (tag, response, time.perf_counter() - start)
                    self._busy = False
                self._done.set()
        finally:
            sock.close()
            ctx.term()


# ── Action chunks ───────────────────────────────────────────────────────────
CHUNK_MERGES = ("latest", "blend", "ensemble")


def rotvec_groups(action_names: list[str]) -> list[list[int]]:
    """Index triples of the rotation vectors (``<name>.wx/.wy/.wz``) in an action."""
    groups: list[list[int]] = []
    for name in action_names:
        if not name.endswith(".wx"):
            continue
        keys = [f"{name[:-3]}.{axis}" for axis in ("wx", "wy", "wz")]
        if all(key in action_names for key in keys):
            groups.append([action_names.index(key) for key in keys])
    return groups


def combine(vectors: np.ndarray, weights: np.ndarray, rot_groups: list[list[int]]) -> np.ndarray:
    """Weighted mean of action vectors (rows of ``vectors``).

    Rotation vectors are averaged as rotations: their components wrap around at
    pi, so a component-wise mean of two nearby orientations can point anywhere.
    """
    keep = weights > 1e-9
    vectors, weights = vectors[keep], weights[keep]
    if len(vectors) == 1:
        return vectors[0]
    weights = weights / weights.sum()
    out = weights @ vectors
    if rot_groups:
        from scipy.spatial.transform import Rotation

        for idx in rot_groups:
            out[idx] = Rotation.from_rotvec(vectors[:, idx]).mean(weights=weights).as_rotvec()
    return out


@dataclass
class _Chunk:
    actions: np.ndarray
    obs_step: int  # tick of the observation; actions[0] belongs to it
    start: int     # tick the chunk arrived in (the first one it is used for)

    @property
    def end(self) -> int:
        return self.obs_step + len(self.actions)


class ChunkQueue:
    """The actions still to be executed, merged from the chunks received.

    Steps count control ticks. ``actions[0]`` of a chunk belongs to the tick its
    observation was read in, so a chunk that arrives ``n`` ticks later starts
    at ``actions[n]``: the first ``n`` are already in the past.

    ``merge`` decides what is executed while chunks overlap:

    * ``"latest"``: the newest chunk only.
    * ``"blend"``: a new chunk fades in over ``blend_steps`` ticks, the older
      one out.
    * ``"ensemble"``: the weighted mean of every chunk that covers the tick,
      the k-th oldest weighing ``exp(-ensemble_coeff * k)``. A chunk's weight
      also ramps up over its first ``blend_steps`` ticks and down over its last
      ones, so that a chunk joining or running out does not step the target.
    """

    def __init__(
        self,
        actions_per_chunk: int,
        min_queue: int,
        merge: str = "latest",
        blend_steps: int = 0,
        ensemble_coeff: float = 0.01,
        rot_groups: list[list[int]] | None = None,
    ) -> None:
        if merge not in CHUNK_MERGES:
            raise ValueError(f"chunk_merge must be one of {CHUNK_MERGES}, got {merge!r}")
        self._actions_per_chunk = max(1, actions_per_chunk)
        self._min_queue = max(0, min_queue)
        self._merge = merge
        self._blend_steps = max(0, blend_steps)
        self._ensemble_coeff = ensemble_coeff
        self._rot_groups = rot_groups or []
        self._chunks: list[_Chunk] = []  # oldest first
        self._step = 0  # next tick to execute
        self._executed = 0  # actions executed since the newest chunk arrived
        self._latency = 0  # ticks the last chunk took to arrive

    def __len__(self) -> int:
        """Ticks from now that are still covered by a chunk."""
        return max((chunk.end - self._step for chunk in self._chunks), default=0)

    @property
    def wants_chunk(self) -> bool:
        # Ask early enough that the answer is here before the queue runs dry:
        # the low-water mark grows by the time the last answer took.
        return (
            self._executed >= self._actions_per_chunk
            or len(self) <= self._min_queue + self._latency
        )

    def update(self, actions: np.ndarray, obs_step: int, step: int) -> int:
        """Take in ``actions`` (from the observation of ``obs_step``) at ``step``.

        Returns how many of them are still ahead; 0 means the whole chunk was
        already in the past and nothing changed.
        """
        self._step = step
        self._latency = max(0, step - obs_step)
        chunk = _Chunk(actions, obs_step, start=step)
        if chunk.end <= step:
            return 0
        if self._merge == "latest":
            self._chunks = []
        self._chunks.append(chunk)
        self._executed = 0
        return chunk.end - step

    def pop(self, step: int) -> np.ndarray | None:
        """The action of tick ``step``; None when no chunk covers it."""
        self._step = step + 1
        active = [chunk for chunk in self._chunks if chunk.end > step]
        if self._merge == "blend":
            # A chunk that has faded in completely replaces everything older.
            for i in range(len(active) - 1, 0, -1):
                if self._ramp(active[i], step) >= 1.0:
                    active = active[i:]
                    break
        self._chunks = active
        if not active:
            return None
        self._executed += 1
        vectors = np.stack([chunk.actions[step - chunk.obs_step] for chunk in active])
        return combine(vectors, self._weights(active, step), self._rot_groups)

    def _ramp(self, chunk: _Chunk, step: int) -> float:
        """Fade-in weight of a chunk, reaching 1 ``blend_steps`` ticks after it arrived."""
        return min(1.0, (step - chunk.start + 1) / (self._blend_steps + 1))

    def _weights(self, active: list[_Chunk], step: int) -> np.ndarray:
        if self._merge == "ensemble":
            weights = np.array([
                math.exp(-self._ensemble_coeff * k)
                * min(self._ramp(chunk, step), (chunk.end - step) / (self._blend_steps + 1))
                for k, chunk in enumerate(active)
            ])
            # Every chunk can be fading at once (e.g. the only one left runs out).
            return weights if weights.sum() > 1e-9 else np.ones(len(active))
        # Cross-fade, newest first: each chunk takes its ramp's share of what
        # the newer ones left over; the oldest takes the rest.
        weights = np.zeros(len(active))
        rest = 1.0
        for i in range(len(active) - 1, 0, -1):
            ramp = self._ramp(active[i], step)
            weights[i] = rest * ramp
            rest *= 1.0 - ramp
        weights[0] = rest
        return weights


# ── Robot <-> vectors ───────────────────────────────────────────────────────
def state_names(robot: Robot) -> list[str]:
    return [key for key, ft in robot.observation_features.items() if ft is float]


def camera_names(robot: Robot) -> list[str]:
    return [key for key, ft in robot.observation_features.items() if isinstance(ft, tuple)]


def build_observation(robot: Robot, obs: dict[str, Any], task: str) -> dict[str, Any]:
    """The robot observation in the layout the server (and the dataset) uses."""
    out: dict[str, Any] = {
        STATE_KEY: np.array([obs[key] for key in state_names(robot)], dtype=np.float32)
    }
    for cam in camera_names(robot):
        out[IMAGE_PREFIX + cam] = np.asarray(obs[cam])
    out["task"] = task
    return out


def check_chunk(response: Any, action_dim: int) -> np.ndarray:
    """The (chunk, action_dim) float array of a get_action response."""
    if not isinstance(response, dict) or "actions" not in response:
        raise PolicyServerError(f"get_action returned no 'actions': {response!r:.200}")
    actions = np.asarray(response["actions"], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != action_dim:
        raise PolicyServerError(
            f"the policy returned actions of shape {actions.shape}, but this robot config takes "
            f"{action_dim} values per action. Start the robot with the --robot.* options of the "
            "recording (action_mode, use_torso, use_head, use_gripper, use_mobile_base)."
        )
    if not np.isfinite(actions).all():
        raise PolicyServerError("the policy returned non-finite actions")
    return actions


def start_jumps(robot: Robot, action: dict[str, float]) -> dict[str, float]:
    """Distance (m) from the measured pose to the action's target, per EE group.

    Empty for action modes without Cartesian targets.
    """
    poses = getattr(robot, "_ee_poses", None)
    if poses is None or not all(f"{g}.x" in action for g in _EE_GROUPS):
        return {}
    measured = poses(robot._robot.get_state())
    jumps: dict[str, float] = {}
    for group in _EE_GROUPS:
        if f"{group}.x" not in measured:
            continue
        jumps[group] = math.dist(
            [measured[f"{group}.{axis}"] for axis in "xyz"],
            [action[f"{group}.{axis}"] for axis in "xyz"],
        )
    return jumps


# ── Rollout ─────────────────────────────────────────────────────────────────
def run_rollout(robot: Robot, link: PolicyLink, cfg: ZmqRolloutConfig) -> None:
    """Drive a connected robot from the policy server until the time is up or Ctrl-C."""
    action_names = list(robot.action_features)
    dt = 1.0 / cfg.fps

    # First chunk, read while the robot stands still: checks the whole path
    # (observation layout, image sizes, action dimension) before anything moves.
    link.call("reset")
    obs = robot.get_observation()
    actions = check_chunk(
        link.call("get_action", {"observation": build_observation(robot, obs, cfg.task)}),
        len(action_names),
    )
    first = dict(zip(action_names, (float(v) for v in actions[0])))
    logger.info(
        f"First chunk: {actions.shape[0]} actions x {actions.shape[1]} values "
        f"({actions.shape[0] * dt:.1f} s at {cfg.fps} fps)."
    )
    jumps = start_jumps(robot, first)
    if jumps:
        logger.info("First target vs measured pose: "
                    + ", ".join(f"{g} {d * 100:.1f} cm" for g, d in jumps.items()))
        far = {g: d for g, d in jumps.items() if d > cfg.max_start_jump_m}
        if cfg.max_start_jump_m > 0 and far:
            raise PolicyServerError(
                "the first action is too far from the robot's pose ("
                + ", ".join(f"{g} {d * 100:.0f} cm" for g, d in far.items())
                + f"; limit {cfg.max_start_jump_m * 100:.0f} cm). Start from the pose the "
                "episodes were recorded from, or raise --max_start_jump_m."
            )
    if cfg.dry_run:
        logger.info("Dry run: no action is sent to the robot.")
    if cfg.confirm_start and sys.stdin.isatty():
        input("Press Enter to start (Ctrl-C to abort) ... ")
        # The robot may have been waiting a while: start from a fresh observation.
        obs = robot.get_observation()
        actions = check_chunk(
            link.call("get_action", {"observation": build_observation(robot, obs, cfg.task)}),
            len(action_names),
        )

    queue = ChunkQueue(
        cfg.actions_per_chunk, cfg.min_queue, cfg.chunk_merge, cfg.blend_steps,
        cfg.ensemble_coeff, rotvec_groups(action_names),
    )
    queue.update(actions, obs_step=0, step=0)
    step = 0
    holds = late = 0
    latencies: list[float] = []
    starved_since: float | None = None
    start = last_log = time.perf_counter()
    logger.info(
        f"Rollout started (chunk_merge={cfg.chunk_merge}, blend_steps={cfg.blend_steps}). "
        "Ctrl-C stops it."
    )

    while cfg.duration_s is None or time.perf_counter() - start < cfg.duration_s:
        tick = time.perf_counter()
        obs = robot.get_observation()

        result = link.take()
        if result is not None:
            obs_step, response, seconds = result
            if isinstance(response, TimeoutError):
                logger.warning(f"{response}; asking again.")
            elif isinstance(response, Exception):
                raise response
            else:
                latencies.append(seconds)
                chunk = check_chunk(response, len(action_names))
                if queue.update(chunk, obs_step, step) == 0:
                    logger.warning(
                        f"A chunk of {len(chunk)} actions arrived {step - obs_step} ticks late "
                        "and was dropped."
                    )
        if queue.wants_chunk and not link.busy:
            link.submit(step, "get_action", {"observation": build_observation(robot, obs, cfg.task)})

        vector = queue.pop(step)
        if vector is None:
            # Nothing left to execute: keep the pose and stop the base.
            holds += 1
            if starved_since is None:
                starved_since = tick
                logger.warning("No action left: holding until the server answers.")
            if not cfg.dry_run:
                robot.hold()
        else:
            if starved_since is not None:
                logger.info(f"Actions are back after {tick - starved_since:.2f} s.")
                starved_since = None
            if not cfg.dry_run:
                robot.send_action(dict(zip(action_names, (float(v) for v in vector))))
        step += 1

        elapsed = time.perf_counter() - tick
        if elapsed > dt:
            late += 1
        if tick - last_log >= cfg.log_interval_s:
            latency = f"{1000 * float(np.mean(latencies)):.0f} ms" if latencies else "n/a"
            logger.info(
                f"t={tick - start:6.1f}s  queue={len(queue):3d}  inference={latency} "
                f"(x{len(latencies)})  holds={holds}  late_ticks={late}"
            )
            last_log, holds, late, latencies = tick, 0, 0, []
        precise_sleep(dt - elapsed)


@parser.wrap()
def rollout(cfg: ZmqRolloutConfig) -> None:
    init_logging()
    if cfg.chunk_merge not in CHUNK_MERGES:
        raise SystemExit(f"--chunk_merge must be one of {CHUNK_MERGES}, got {cfg.chunk_merge!r}")
    endpoint = normalize_endpoint(cfg.server)
    link = PolicyLink(endpoint, cfg.timeout_ms)
    link.start()
    robot = None
    try:
        # Reach the server before the robot is powered and moved.
        link.call("ping")
        logger.info(f"Policy server {endpoint} is up.")
        robot = make_robot_from_config(cfg.robot)
        robot.connect()
        run_rollout(robot, link, cfg)
    except KeyboardInterrupt:
        logger.info("Stopped by the user.")
    except (PolicyServerError, TimeoutError) as exc:
        logger.error(f"Rollout stopped: {exc}")
        raise SystemExit(1) from None
    finally:
        link.close()
        if robot is not None and robot.is_connected:
            robot.disconnect()


def main() -> None:
    register_third_party_plugins()
    rollout()


if __name__ == "__main__":
    main()
