# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi0.5 robot client with operator keys: 's' pauses and moves to the ready pose, 'f' resumes."""

import logging
import os
import select
import sys
import termios
import threading
import time
import tty
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pprint import pformat
from queue import Empty, Full, Queue
from typing import Any

import draccus
import numpy as np

from lerobot.utils.import_utils import register_third_party_plugins

from .configs import RobotClientConfig
from .helpers import RawObservation, TimedObservation, get_logger
from .policy.pi05_zmq import Pi05ZMQClient
from .robot_client import RobotClient

SUPPORTED_DEMO_BACKENDS = {"pi05_zmq"}
RECONNECT_DELAY_S = 1.0


@dataclass
class DemoRobotClientConfig(RobotClientConfig):
    backend: str = "pi05_zmq"
    zmq_timeout_ms: int = 90000
    # Gripper opening on 's' (1.0 = fully open).
    pause_gripper_open: float = 1.0
    # Duration (s) of the ready-pose motion on 's'; None = the robot's default.
    ready_pose_min_time: float | None = None
    # Hold the torso with joint impedance control (sets --robot.joint_impedance_torso_hold).
    torso_impedance: bool = False


def validate_demo_backend(backend: str) -> None:
    if backend not in SUPPORTED_DEMO_BACKENDS:
        raise ValueError(
            "robot_client_demo only supports remote Pi0.5 backends "
            f"{sorted(SUPPORTED_DEMO_BACKENDS)}, got {backend!r}"
        )


class DemoPi05RobotClient(RobotClient):
    prefix = "robot_client_demo"
    logger = get_logger(prefix)

    def __init__(self, config: RobotClientConfig):
        validate_demo_backend(config.backend)
        if getattr(config, "torso_impedance", False):
            if not hasattr(config.robot, "joint_impedance_torso_hold"):
                raise ValueError(
                    "--torso_impedance needs a robot config with joint_impedance_torso_hold (rby1)"
                )
            config = replace(config, robot=replace(config.robot, joint_impedance_torso_hold=True))
        super().__init__(config)
        self._init_demo_pause_state()

    def _init_demo_pause_state(self) -> None:
        self.pause_event = threading.Event()
        self.policy_control_lock = threading.Lock()
        self.pause_state_lock = threading.Lock()
        self.pause_generation = 0
        self.ready_pose_in_progress = False
        self.resume_requested = False
        self._ready_pose_thread: threading.Thread | None = None

        self._keyboard_stop_event = threading.Event()
        self._keyboard_thread: threading.Thread | None = None
        self._terminal_lock = threading.Lock()
        self._terminal_fd: int | None = None
        self._terminal_attrs: list[Any] | None = None
        self._request_generation: int | None = None
        self._receiver_done = threading.Event()
        self._receiver_done.set()

    def start(self) -> bool:
        self.shutdown_event.clear()
        self._receiver_done.clear()
        return True

    def _request_cancelled(self) -> bool:
        return self.shutdown_event.is_set() or (
            self._request_generation is not None
            and not self._can_accept_remote_response(self._request_generation)
        )

    def _wait_for_server(self) -> bool:
        attempt = 0
        while self.running:
            if self.remote_client.ping(timeout_ms=1000):
                self.logger.info("Connected to Pi05 server at %s", self.server_address)
                return True
            attempt += 1
            if attempt == 1 or attempt % 10 == 0:
                self.logger.warning(
                    "Waiting for Pi05 server at %s; retrying (attempt %s)", self.server_address, attempt
                )
            if self.shutdown_event.wait(RECONNECT_DELAY_S):
                break
        return False

    def _discard_failed_request(self, generation: int) -> None:
        with self.policy_control_lock:
            if not self._can_accept_remote_response(generation):
                return
            self._clear_action_queue()
            self._drain_remote_observation_queue()
            self.must_go.set()

    def _clear_action_queue(self) -> None:
        with self.action_queue_lock:
            self.action_queue = Queue()

    def _drain_remote_observation_queue(self) -> int:
        drained = 0
        while True:
            try:
                self.remote_observation_queue.get_nowait()
                drained += 1
            except Empty:
                return drained

    def _is_control_blocked(self) -> bool:
        with self.pause_state_lock:
            return self.pause_event.is_set() or self.ready_pose_in_progress

    def _current_pause_generation(self) -> int:
        with self.pause_state_lock:
            return self.pause_generation

    def _can_accept_remote_response(self, generation: int) -> bool:
        with self.pause_state_lock:
            return (
                not self.shutdown_event.is_set()
                and generation == self.pause_generation
                and not self.pause_event.is_set()
                and not self.ready_pose_in_progress
            )

    def pause_and_ready(self) -> None:
        """Pause policy control and start one best-effort ready-pose worker."""
        start_worker = False
        with self.policy_control_lock:
            with self.pause_state_lock:
                self.pause_event.set()
                self.pause_generation += 1
                self.resume_requested = False

                if not self.ready_pose_in_progress:
                    self.ready_pose_in_progress = True
                    start_worker = True

            self._clear_action_queue()
            drained = self._drain_remote_observation_queue()
            self.must_go.clear()

        self.logger.info(
            "Paused policy control; cleared queued actions and drained %s remote observations", drained
        )

        if start_worker:
            self._start_ready_pose_worker()
        else:
            self.logger.info("Ready-pose worker already running; pause request refreshed stale-action generation")

    def resume_from_pause(self) -> None:
        """Resume immediately, or defer resume until ready-pose motion returns."""
        with self.pause_state_lock:
            if self.ready_pose_in_progress:
                self.resume_requested = True
                self.logger.info("Resume requested; deferring until ready-pose motion completes")
                return

        self._resume_now()

    def _resume_now(self) -> None:
        with self.policy_control_lock:
            self._clear_action_queue()
            drained = self._drain_remote_observation_queue()

            with self.pause_state_lock:
                if self.ready_pose_in_progress:
                    self.resume_requested = True
                    self.logger.info("Resume deferred because ready-pose motion restarted")
                    return

                self.pause_generation += 1
                self.resume_requested = False
                self.must_go.set()
                self.pause_event.clear()
                generation = self.pause_generation

        self.logger.info(
            "Resumed policy control with generation %s after draining %s remote observations",
            generation,
            drained,
        )

    def _start_ready_pose_worker(self) -> None:
        thread = threading.Thread(
            target=self._ready_pose_worker,
            daemon=True,
            name="DemoReadyPoseWorker",
        )
        with self.pause_state_lock:
            self._ready_pose_thread = thread
        thread.start()

    def _ready_pose_worker(self) -> None:
        ready_succeeded = False
        try:
            self._open_grippers_for_pause()
            move_to_ready_pose = getattr(self.robot, "move_to_ready_pose", None)
            if callable(move_to_ready_pose):
                min_time = getattr(self.config, "ready_pose_min_time", None)
                if min_time is None:
                    self.logger.info("Moving robot to ready pose")
                    move_to_ready_pose()
                else:
                    self.logger.info("Moving robot to ready pose (minimum_time %.1f s)", float(min_time))
                    move_to_ready_pose(minimum_time=float(min_time))
                ready_succeeded = True
            else:
                self.logger.warning("Robot does not expose move_to_ready_pose(); staying paused")
        except Exception as exc:
            self.logger.exception("Ready-pose motion failed; staying paused until explicit resume: %s", exc)
        finally:
            self._complete_ready_pose_transition(ready_succeeded)

    def _open_grippers_for_pause(self) -> bool:
        """Best-effort RB-Y1 gripper open command for the pause/ready transition."""
        gripper = getattr(self.robot, "_gripper", None)
        if gripper is None:
            self.logger.info("Robot gripper handle is unavailable; skipping pause gripper-open command")
            return False

        set_positions = getattr(gripper, "set_positions", None)
        if not callable(set_positions):
            self.logger.warning("Robot gripper handle does not expose set_positions(); skipping gripper-open command")
            return False

        # set_positions() takes [right, left], 0.0 = open.
        open_value = float(np.clip(getattr(self.config, "pause_gripper_open", 1.0), 0.0, 1.0))
        try:
            set_positions(np.full(2, 1.0 - open_value, dtype=np.float64))
        except Exception as exc:
            self.logger.exception("Failed to open grippers for pause/ready transition: %s", exc)
            return False

        self.logger.info("Opened RB-Y1 grippers to %.2f (1.0 = fully open) for pause/ready transition", open_value)
        return True

    def _complete_ready_pose_transition(self, ready_succeeded: bool = True) -> None:
        with self.pause_state_lock:
            self.ready_pose_in_progress = False
            self._ready_pose_thread = None
            should_resume = self.resume_requested and ready_succeeded and not self.shutdown_event.is_set()
            if not should_resume:
                self.resume_requested = False

        if should_resume:
            self._resume_now()
        elif ready_succeeded:
            self.logger.info("Ready-pose motion complete; client remains paused")
        else:
            self.logger.warning("Ready-pose motion did not complete; client remains paused")

    def start_keyboard_listener(self) -> bool:
        if self._keyboard_thread is not None and self._keyboard_thread.is_alive():
            return True

        if not sys.stdin.isatty():
            self.logger.warning("stdin is not a TTY; demo pause/resume keyboard controls are disabled")
            return False

        self._keyboard_stop_event.clear()
        self._keyboard_thread = threading.Thread(
            target=self._keyboard_loop,
            daemon=True,
            name="DemoKeyboardListener",
        )
        self._keyboard_thread.start()
        self.logger.info("Demo keyboard controls enabled: 's'=pause/ready/open-grippers, 'f'=resume")
        return True

    def _keyboard_loop(self) -> None:
        fd = sys.stdin.fileno()
        try:
            attrs = termios.tcgetattr(fd)
            with self._terminal_lock:
                self._terminal_fd = fd
                self._terminal_attrs = attrs

            tty.setcbreak(fd)

            while self.running and not self._keyboard_stop_event.is_set():
                readable, _, _ = select.select([fd], [], [], 0.1)
                if not readable:
                    continue

                data = os.read(fd, 64)
                if not data:
                    break
                for key in data.decode(errors="ignore").lower():
                    if key == "s":
                        self.pause_and_ready()
                    elif key == "f":
                        self.resume_from_pause()

        except Exception as exc:
            self.logger.warning("Demo keyboard listener stopped: %s", exc)
        finally:
            self._restore_terminal()

    def _restore_terminal(self) -> None:
        with self._terminal_lock:
            fd = self._terminal_fd
            attrs = self._terminal_attrs
            self._terminal_fd = None
            self._terminal_attrs = None

        if fd is None or attrs is None:
            return

        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
        except Exception as exc:
            self.logger.warning("Failed to restore terminal settings: %s", exc)

    def _put_latest_remote_observation(
        self,
        generation: int,
        observation: TimedObservation,
        remote_observation: dict[str, Any],
    ) -> None:
        payload = (generation, observation, remote_observation)
        try:
            self.remote_observation_queue.put_nowait(payload)
            return
        except Full:
            pass

        with suppress(Empty):
            self.remote_observation_queue.get_nowait()
        self.remote_observation_queue.put_nowait(payload)

    def control_loop_remote_observation(self, task: str) -> RawObservation | None:
        if self._is_control_blocked():
            return None

        try:
            raw_observation: RawObservation = self.robot.get_observation()
            raw_observation["task"] = task

            with self.latest_action_lock:
                latest_action = self.latest_action

            observation = TimedObservation(
                timestamp=time.time(),
                observation=raw_observation,
                timestep=max(latest_action, 0),
            )

            with self.action_queue_lock:
                observation.must_go = self.must_go.is_set() and self.action_queue.empty()

            generation = self._current_pause_generation()
            remote_observation = self._build_remote_observation(raw_observation)

            if not self._can_accept_remote_response(generation):
                return None

            self._put_latest_remote_observation(generation, observation, remote_observation)

            if observation.must_go:
                self.must_go.clear()

            return raw_observation

        except Exception as exc:
            self.logger.error("Error in %s observation loop: %s", self.remote_backend_name, exc)
            return None

    def control_loop_action(self) -> dict[str, Any] | None:
        """Pop and send one action unless policy control is paused."""
        with self.policy_control_lock:
            if self._is_control_blocked():
                return None

            with self.action_queue_lock:
                try:
                    timed_action = self.action_queue.get_nowait()
                except Empty:
                    return None

            action = self._action_tensor_to_action_dict(timed_action.get_action())

            with self.latest_action_lock:
                self.latest_action = timed_action.get_timestep()

            return self.robot.send_action(action)

    def _receive_and_enqueue_remote_actions(
        self,
        generation: int,
        observation: TimedObservation,
        remote_observation: dict[str, Any],
    ) -> bool:
        request_start = time.perf_counter()
        action_dict = self.remote_client.get_action(remote_observation)
        request_time = time.perf_counter() - request_start

        if not self._can_accept_remote_response(generation):
            self.logger.info(
                "Discarding stale %s action response for generation %s", self.remote_backend_name, generation
            )
            return False

        timed_actions = self._convert_remote_actions(action_dict, observation)

        with self.policy_control_lock:
            if not self._can_accept_remote_response(generation):
                self.logger.info(
                    "Discarding %s action response after conversion because state changed", self.remote_backend_name
                )
                return False

            self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))
            self._aggregate_action_queues(timed_actions, self.config.aggregate_fn)
            self.must_go.set()

        self.logger.debug(
            "%s action request for obs #%s took %.2fms",
            self.remote_backend_name,
            observation.get_timestep(),
            request_time * 1000,
        )
        return True

    def receive_remote_actions(self):
        try:
            self.remote_client = Pi05ZMQClient(
                self.server_address,
                self.config.zmq_timeout_ms,
                cancelled=self._request_cancelled,
            )
            self.start_barrier.wait()
            connected = False
            while self.running:
                if not connected:
                    if not self._wait_for_server():
                        break
                    connected = True
                    with self.policy_control_lock:
                        self._drain_remote_observation_queue()
                        if not self._is_control_blocked():
                            self.must_go.set()
                try:
                    generation, observation, remote_observation = self.remote_observation_queue.get(timeout=0.1)
                except Empty:
                    continue
                if not self._can_accept_remote_response(generation):
                    continue
                try:
                    self._request_generation = generation
                    self._receive_and_enqueue_remote_actions(generation, observation, remote_observation)
                except InterruptedError:
                    connected = False
                except Exception as exc:
                    self.logger.warning("Pi05 request failed; reconnecting with a fresh observation: %s", exc)
                    self._discard_failed_request(generation)
                    connected = False
                    self.shutdown_event.wait(RECONNECT_DELAY_S)
                finally:
                    self._request_generation = None
        except Exception:
            self.logger.exception("Pi05 receiver failed")
            self.shutdown_event.set()
            self.start_barrier.abort()
        finally:
            try:
                if self.remote_client is not None:
                    self.remote_client.close()
                    self.remote_client = None
            finally:
                self._receiver_done.set()

    def control_loop(self, task: str) -> None:
        self.start_barrier.wait()
        self.logger.info("Control loop started; instruction %r", task)

        while self.running:
            control_loop_start = time.perf_counter()

            if not self._is_control_blocked() and self.actions_available():
                self.control_loop_action()

            if not self._is_control_blocked() and self._ready_to_send_observation():
                self.control_loop_remote_observation(task)

            time.sleep(max(0, self.config.environment_dt - (time.perf_counter() - control_loop_start)))

    def stop(self):
        self.shutdown_event.set()
        self.start_barrier.abort()
        self._keyboard_stop_event.set()
        self._receiver_done.wait()

        if self._keyboard_thread is not None and self._keyboard_thread.is_alive():
            self._keyboard_thread.join(timeout=0.5)
        self._restore_terminal()

        with self.pause_state_lock:
            ready_pose_thread = self._ready_pose_thread

        if ready_pose_thread is not None and ready_pose_thread.is_alive():
            ready_pose_thread.join(timeout=0.5)
            if ready_pose_thread.is_alive():
                self.logger.warning("Ready-pose worker is still running; continuing shutdown")

        super().stop()


@draccus.wrap()
def async_client(cfg: DemoRobotClientConfig):
    logging.info(pformat(asdict(cfg)))

    client = DemoPi05RobotClient(cfg)

    if client.start():
        action_receiver_thread = threading.Thread(target=client.receive_remote_actions, daemon=True)
        try:
            action_receiver_thread.start()
            client.start_keyboard_listener()
            client.control_loop(task=cfg.task)
        finally:
            if action_receiver_thread.ident is None:
                client._receiver_done.set()
            client.stop()
            if action_receiver_thread.ident is not None:
                action_receiver_thread.join(timeout=1.0)
            client.logger.info("Client stopped")


def main() -> None:
    register_third_party_plugins()
    async_client()


if __name__ == "__main__":
    main()
