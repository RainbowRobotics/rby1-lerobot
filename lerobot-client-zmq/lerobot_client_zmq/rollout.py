"""Asynchronous ZMQ rollout with explicit policy feature schema and s/f controls."""
import logging
import os
import select
import sys
import termios
import threading
import time
import tty
from collections import deque
from typing import Any

import torch
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.robots import make_robot_from_config
from lerobot.utils.action_interpolator import ActionInterpolator
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.import_utils import register_third_party_plugins

from .config import RobotClientConfig
from .feature_schema import FeatureSchema
from .helpers import (
    TimedAction,
    TimedObservation,
    nearest_rotation_vectors,
    rotation_vector_groups,
    visualize_action_queue_size,
)
from .log_writer import RunLogWriter
from .policy_adapter.base import BasePolicyAdapter
from .policy_adapter.groot_n16_adapter import GrootN16Adapter
from .policy_adapter.pi05_adapter import Pi05Adapter
from .zmq_client import ZMQClient, ping_server

logger = logging.getLogger(__name__)
POLICY_ADAPTERS: dict[str, type[BasePolicyAdapter]] = {
    "pi05": Pi05Adapter,
    "groot_n16": GrootN16Adapter,
}


class ZMQRollout:
    def __init__(self, cfg: RobotClientConfig) -> None:
        self.cfg = cfg
        adapter_cls = POLICY_ADAPTERS.get(cfg.policy_adapter_name)
        if adapter_cls is None:
            raise ValueError(f"Unknown backend {cfg.backend!r}; available: {list(POLICY_ADAPTERS)}")
        schema = FeatureSchema.from_meta(cfg.meta_path) if cfg.meta_path is not None else None
        if schema is not None:
            if cfg.policy_adapter_name != "pi05":
                raise ValueError("Metadata mode requires pi05")
            if schema.fps != cfg.fps:
                raise ValueError(f"Policy fps {cfg.fps} differs from dataset fps {schema.fps}")
            if set(dict(schema.camera_shapes)) != {"front", "left", "right"}:
                raise ValueError("Current pi05 protocol requires front, left and right dataset camera keys")
        self.adapter = adapter_cls(
            front_camera_key=cfg.front_camera_key,
            left_wrist_camera_key=cfg.left_wrist_camera_key,
            right_wrist_camera_key=cfg.right_wrist_camera_key,
            schema=schema,
        )
        self._rotation_groups = rotation_vector_groups(self.adapter.action_names)
        if cfg.return_to_initial_position and not self.adapter.supports_initial_return:
            raise ValueError("Initial-position return is not supported by this schema")
        logger.info("Policy schema: state=%d, action=%d, source=%s", self.adapter.state_dim,
                    self.adapter.action_dim, cfg.meta_path or "legacy 16D")
        self.robot = None
        self.writer: RunLogWriter | None = None
        self.shutdown_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.worker_error: BaseException | None = None
        self._robot_command_failed = False
        self._initial_position: dict[str, float] | None = None
        self._has_sent_action = False
        self._base_held = False
        self.action_queue: deque[TimedAction] = deque()
        self.action_lock = threading.RLock()
        self._generation = 0
        self._paused = False
        self._ready_succeeded = False
        self._terminal_fd: int | None = None
        self._terminal_attrs: list | None = None
        self.latest_action = -1
        self.action_chunk_size = -1
        # Set by the control loop while a chunk is due, cleared when the worker reads the observation for one.
        self.request_due = threading.Event()
        # Set by the control loop after every policy step (see _wait_until_request_due).
        self.step_done = threading.Event()
        # Held while the worker reads the robot; the ready pose, the return and the disconnect wait for it.
        self.robot_read_lock = threading.Lock()
        self.queue_size_history: list[int] = []
        self.interpolator = ActionInterpolator(multiplier=cfg.interpolation_multiplier)
        self._active_action: TimedAction | None = None
        self._interpolated_to: torch.Tensor | None = None  # the last action given to the interpolator

    def dispatch_allowed(self) -> bool:
        return not self.shutdown_event.is_set() and self.worker_error is None

    def _accept_generation(self, generation: int) -> bool:
        with self.action_lock:
            return self.dispatch_allowed() and not self._paused and generation == self._generation

    def _invalidate_policy(self, *, paused: bool) -> None:
        """Control thread only: discard all work belonging to the old generation."""
        with self.action_lock:
            self._generation += 1
            self._paused = paused
            self.action_queue.clear()
            self._active_action = None
            self.action_chunk_size = -1
            self.interpolator.reset()
            self.request_due.clear()

    def _pause_and_ready(self) -> None:
        """Move on the control thread, never concurrently with policy send_action or an observation."""
        if self._paused and self._ready_succeeded:
            return
        self._invalidate_policy(paused=True)
        self._ready_succeeded = False
        logger.info("Paused: discarded policy actions, observations and interpolation")
        try:
            self._hold_mobile_base()
            ready = getattr(self.robot, "move_to_ready_pose", None)
            if not callable(ready):
                raise RuntimeError("Robot does not expose move_to_ready_pose()")
            logger.info("Moving to robot ready pose")
            with self.robot_read_lock:
                result = ready()
            if result is False:
                raise RuntimeError("Robot reported ready-pose failure")
            self._ready_succeeded = True
            logger.info("Ready pose returned; paused. Press 'f' to resume")
        except Exception:
            logger.exception("Ready-pose transition failed; staying paused. Press 's' to retry")

    def _resume_from_pause(self) -> None:
        if not self._paused:
            return
        if not self._ready_succeeded:
            logger.warning("Resume blocked: ready-pose transition did not succeed")
            return
        self._invalidate_policy(paused=False)
        self._ready_succeeded = False
        logger.info("Resumed: requesting a fresh observation/action chunk")

    def _enable_keyboard(self) -> None:
        if not sys.stdin.isatty():
            logger.info("No interactive terminal; keyboard pause/resume disabled")
            return
        fd = sys.stdin.fileno()
        self._terminal_attrs = termios.tcgetattr(fd)
        self._terminal_fd = fd
        tty.setcbreak(fd)
        logger.info("Keyboard: 's'=pause/ready pose, 'f'=resume, Ctrl+C=stop")

    def _restore_keyboard(self) -> None:
        if self._terminal_fd is not None and self._terminal_attrs is not None:
            try:
                termios.tcsetattr(self._terminal_fd, termios.TCSADRAIN, self._terminal_attrs)
            except OSError:
                logger.exception("Could not restore terminal settings")
            finally:
                self._terminal_fd = None
                self._terminal_attrs = None

    def _poll_keyboard(self) -> None:
        fd = self._terminal_fd
        if fd is None or not select.select([fd], [], [], 0)[0]:
            return
        data = os.read(fd, 64)
        if not data:
            self._restore_keyboard()
            return
        for key in data.decode(errors="ignore").lower():
            if not self.dispatch_allowed():
                return
            if key == "s":
                self._pause_and_ready()
            elif key == "f":
                self._resume_from_pause()

    def _action_queue_size(self) -> int:
        with self.action_lock:
            return len(self.action_queue)

    def _observation_due(self) -> bool:
        with self.action_lock:
            return self.action_chunk_size <= 0 or (
                len(self.action_queue) / self.action_chunk_size <= self.cfg.chunk_size_threshold
            )

    def _merge_actions(self, incoming_actions: list[TimedAction]) -> None:
        """Preserve legacy overlap aggregation, but never discard initial steps 0..4."""
        with self.action_lock:
            existing = {a.timestep: a.action for a in self.action_queue}
            active_step = self._active_action.timestep if self._active_action is not None else -1
            last = max(self.latest_action, active_step)
            guard_until = last + self.cfg.guard_steps if last >= 0 else -1
            kept = [a for a in self.action_queue if last < a.timestep <= guard_until]
            merged = list(kept)
            protected = {a.timestep for a in kept}
            for action in incoming_actions:
                if action.timestep <= last or action.timestep in protected:
                    continue
                if action.timestep in existing:
                    old = existing[action.timestep]
                    new = nearest_rotation_vectors(action.action, old, self._rotation_groups)
                    action = TimedAction(timestamp=action.timestamp, timestep=action.timestep,
                                         action=self.cfg.aggregate_fn(old, new))
                merged.append(action)
            if not merged:
                merged = [a for a in self.action_queue if a.timestep > last]
            self.action_queue = deque(sorted(merged, key=lambda a: a.timestep))

    def _wait_until_request_due(self) -> bool:
        """Worker thread: True right after a policy step if a chunk is due, False after 0.1 s without a step.

        An observation is read at that moment only. Its chunk starts at the last step sent: read somewhere
        between two steps, it would be off by up to one step, and the hands jump when it is merged.
        """
        self.step_done.clear()
        return self.step_done.wait(timeout=0.1) and self.request_due.is_set()

    def _capture_observation(self) -> tuple[int, TimedObservation, dict[str, Any]] | None:
        """Read the robot and the cameras (worker thread); None when paused or stopping.

        This waits for the cameras' next frames, so it must never be called in the control loop.
        """
        with self.robot_read_lock:
            with self.action_lock:
                self.request_due.clear()
                generation = self._generation
                if not self._accept_generation(generation):
                    return None
                # Taken before the read: the control loop goes on during it.
                latest = self.latest_action
                size = len(self.action_queue)
            timestamp = time.time()
            raw = self.robot.get_observation()
        raw["task"] = self.cfg.task
        observation = TimedObservation(timestamp=timestamp, timestep=max(latest, 0),
                                       observation=raw, must_go=size == 0)
        assert self.writer is not None
        self.writer.observation(timestamp=observation.timestamp, timestep=observation.timestep,
                                latest_action=latest, queue_size=size, must_go=observation.must_go,
                                raw_observation=raw)
        return generation, observation, self.adapter.build_observation(raw)

    def _inference_worker(self) -> None:
        """Read an observation when a chunk is due, ask the policy server and merge its answer."""
        client = None
        try:
            client = ZMQClient(self.cfg.server_address, self.cfg.zmq_timeout_ms)
            while not self.shutdown_event.is_set():
                if not self._wait_until_request_due():
                    continue
                captured = self._capture_observation()
                if captured is None:
                    continue
                generation, observation, payload = captured
                if not self._accept_generation(generation):
                    continue
                started = time.perf_counter()
                try:
                    response = client.get_action(payload, cancelled=lambda: not self._accept_generation(generation))
                except Exception:
                    if self._accept_generation(generation):
                        raise
                    # Only the socket owner may close and recreate the REQ socket.
                    client.close()
                    client = None
                    if self.shutdown_event.is_set():
                        break
                    client = ZMQClient(self.cfg.server_address, self.cfg.zmq_timeout_ms)
                    continue
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if not self._accept_generation(generation):
                    continue
                assert self.writer is not None
                self.writer.raw_action(timestamp=time.time(), request_time_ms=elapsed_ms,
                                       observation_timestamp=observation.timestamp,
                                       observation_timestep=observation.timestep, action_response=response)
                actions = self.adapter.convert_actions(response, timestamp=observation.timestamp,
                                                       timestep=observation.timestep,
                                                       environment_dt=self.cfg.environment_dt,
                                                       client_device=self.cfg.client_device)
                if actions:
                    with self.action_lock:
                        if not self._accept_generation(generation):
                            continue
                        self._merge_actions(actions)
                        self.action_chunk_size = max(self.action_chunk_size, len(actions))
                    logger.debug("ZMQ: received %d actions for observation #%d (%.1fms)",
                                 len(actions), observation.timestep, elapsed_ms)
        except Exception as exc:
            self.worker_error = exc
            self.shutdown_event.set()
            logger.exception("Reading the observation or asking the policy server failed")
        finally:
            if client is not None:
                client.close()

    def _hold_mobile_base(self) -> None:
        """Stop a moving base on starvation/stop; called only by control thread."""
        if not self.adapter.mobile_action or not self._has_sent_action or self._base_held:
            return
        self.robot.hold()
        self._base_held = True
        logger.warning("Mobile base hold: no fresh policy action or rollout stopping")

    def _dispatch(self, timer: CycleTimer) -> bool:
        if self._paused or not self.dispatch_allowed():
            self.interpolator.reset()
            return False
        if self.interpolator.needs_new_action():
            with self.action_lock:
                self.queue_size_history.append(len(self.action_queue))
                self._active_action = self.action_queue.popleft() if self.action_queue else None
            if self._active_action is None:
                self._hold_mobile_base()
                timer.note_starved_tick()
                return False
            action = self._active_action.action.detach().cpu()
            if self.interpolator.enabled:
                if self._interpolated_to is not None:
                    action = nearest_rotation_vectors(action, self._interpolated_to, self._rotation_groups)
                self._interpolated_to = action
            self.interpolator.add(action)
        predicted = self.interpolator.get()
        if predicted is None or self._active_action is None:
            self._hold_mobile_base()
            timer.note_starved_tick()
            return False
        if not self.dispatch_allowed():
            self.interpolator.reset()
            return False
        command = self.adapter.to_robot_action(predicted)
        if not self.dispatch_allowed():
            self.interpolator.reset()
            return False
        try:
            self.robot.send_action(command)
        except Exception:
            self._robot_command_failed = True
            raise
        self._has_sent_action = True
        self._base_held = False
        assert self.writer is not None
        self.writer.final_action(timestamp=time.time(), policy_timestamp=self._active_action.timestamp,
                                 timestep=self._active_action.timestep, action=command,
                                 interpolated=not self.interpolator.emitted_policy_action)
        if self.interpolator.emitted_policy_action:
            with self.action_lock:
                self.latest_action = self._active_action.timestep
        return True

    def _return_to_initial(self) -> None:
        if self._initial_position is None or self._robot_command_failed:
            return
        from lerobot.utils.robot_utils import precise_sleep
        current = self.adapter.normalize_observation(self.robot.get_observation())
        start = {self.adapter._action_keys[name]: float(current[name]) for name in self.adapter.action_names}
        steps = 150
        logger.info("Returning to captured initial position (3s, 50Hz)")
        for step in range(1, steps + 1):
            fraction = step / steps
            command = {key: start[key]*(1-fraction)+target*fraction for key, target in self._initial_position.items()}
            self.robot.send_action(command)
            precise_sleep(1.0 / 50.0)

    def run(self) -> None:
        from lerobot.robots.utils import check_control_rate
        try:
            self.robot = make_robot_from_config(self.cfg.robot)
            if self.adapter.explicit_schema:
                self.adapter.validate_robot(self.robot)
                if not ping_server(self.cfg.server_address, self.cfg.zmq_timeout_ms):
                    raise ConnectionError(f"ZMQ ping failed: {self.cfg.server_address}")
            self.robot.connect()
            self.adapter.validate_robot(self.robot)
            check_control_rate(self.robot, self.cfg.fps, multiplier=self.cfg.interpolation_multiplier)
            if self.cfg.return_to_initial_position:
                state = self.adapter.normalize_observation(self.robot.get_observation())
                self._initial_position = {self.adapter._action_keys[name]: float(state[name]) for name in self.adapter.action_names}
            logger.info("Robot connected and ready")
            if not ping_server(self.cfg.server_address, self.cfg.zmq_timeout_ms):
                raise ConnectionError(f"ZMQ ping failed: {self.cfg.server_address}")
            logger.info("ZMQ ping OK: %s", self.cfg.server_address)
            self.writer = RunLogWriter(enabled=False)
            self.worker = threading.Thread(target=self._inference_worker, name="zmq-inference", daemon=True)
            self.worker.start()
            timer = CycleTimer(self.cfg.fps, self.cfg.interpolation_multiplier, records_data=False)
            logger.info("Control loop started: %g policy Hz, %g command Hz", self.cfg.fps,
                        self.cfg.fps*self.cfg.interpolation_multiplier)
            try:
                self._enable_keyboard()
                while self.dispatch_allowed():
                    self._poll_keyboard()
                    if self._paused:
                        self.shutdown_event.wait(0.02)
                        continue
                    if not self.dispatch_allowed():
                        break
                    new_cycle = self.interpolator.needs_new_action()
                    timer.tick(new_cycle=new_cycle)
                    with timer.section("action"):
                        self._dispatch(timer)
                    if self.dispatch_allowed() and new_cycle:
                        if self._observation_due():
                            self.request_due.set()
                        self.step_done.set()
                    if self.writer is not None:
                        self.writer.check()
                    timer.wait()
            finally:
                self._restore_keyboard()
                timer.log_run_summary()
            if self.worker_error is not None:
                raise RuntimeError("Reading the observation or asking the policy server failed") from self.worker_error
        finally:
            self.stop()

    def stop(self) -> None:
        self.shutdown_event.set()
        try:
            if self.robot is not None and self.robot.is_connected:
                try:
                    try:
                        self._hold_mobile_base()
                    except Exception:
                        logger.exception("Mobile hold failed; disconnecting robot")
                    if self.cfg.return_to_initial_position and not self._robot_command_failed:
                        with self.robot_read_lock:
                            self._return_to_initial()
                finally:
                    with self.robot_read_lock:
                        self.robot.disconnect()
                    logger.info("Robot disconnected")
        finally:
            if self.worker is not None:
                self.worker.join(timeout=1.0)
            if self.writer is not None:
                self.writer.close()
            if self.cfg.debug_visualize_queue_size:
                visualize_action_queue_size(self.queue_size_history)


@parser.wrap()
def rollout(cfg: RobotClientConfig) -> None:
    logger.setLevel(logging.INFO)
    logging.basicConfig(level=logging.INFO)
    try:
        ZMQRollout(cfg).run()
    except KeyboardInterrupt:
        logger.info("Stopped by user")


def main() -> None:
    register_third_party_plugins()
    rollout()


if __name__ == "__main__":
    main()
