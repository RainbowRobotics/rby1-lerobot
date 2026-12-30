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

"""RB-Y1 robot client for Pi0.5 (openpi) and GR00T policy servers over ZMQ."""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pprint import pformat
from queue import Empty, Queue
from typing import Any

import draccus
import torch

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots import make_robot_from_config
from lerobot.utils.import_utils import register_third_party_plugins

from .configs import RobotClientConfig, crossfade
from .field_defaults import use_field_defaults
from .helpers import (
    RawObservation,
    TimedAction,
    TimedObservation,
    get_logger,
    visualize_action_queue_size,
)
from .policy.groot_zmq import (
    GR00TZMQClient,
    build_groot_n16_observation,
    groot_n16_action_dict_to_timed_actions,
    validate_groot_robot_compatibility,
)
from .policy.pi05_zmq import (
    Pi05ZMQClient,
    build_pi05_observation,
    pi05_action_dict_to_timed_actions,
    validate_pi05_robot_compatibility,
)

REMOTE_ZMQ_BACKENDS = {
    "groot_zmq": {
        "label": "GR00T",
        "client_cls": GR00TZMQClient,
        "validator": validate_groot_robot_compatibility,
        "build_observation": build_groot_n16_observation,
        "convert_actions": groot_n16_action_dict_to_timed_actions,
    },
    "pi05_zmq": {
        "label": "Pi05",
        "client_cls": Pi05ZMQClient,
        "validator": validate_pi05_robot_compatibility,
        "build_observation": build_pi05_observation,
        "convert_actions": pi05_action_dict_to_timed_actions,
    },
}


class RobotClient:
    prefix = "robot_client"
    logger = get_logger(prefix)

    def __init__(self, config: RobotClientConfig):
        if config.backend not in REMOTE_ZMQ_BACKENDS:
            raise ValueError(f"Unsupported remote backend: {config.backend}")
        self.config = config
        self.backend = config.backend
        self.server_address = config.server_address
        self.remote_client = None

        self.robot = make_robot_from_config(config.robot)
        self.robot.connect()
        REMOTE_ZMQ_BACKENDS[self.backend]["validator"](
            self.robot,
            front_camera_key=config.front_camera_key,
            left_wrist_camera_key=config.left_wrist_camera_key,
            right_wrist_camera_key=config.right_wrist_camera_key,
        )
        self.logger.info(f"Robot connected; {self.remote_backend_name} server at {self.server_address}")

        self.shutdown_event = threading.Event()
        self.latest_action_lock = threading.Lock()
        self.latest_action = -1
        # The last action taken from the queue; None before the first one.
        self.last_action: torch.Tensor | None = None
        # Where and at which step the last chunk that met an empty queue took over (see _aggregate_action_queues).
        self.restart_from: torch.Tensor | None = None
        self.restart_step = -1
        self.action_chunk_size = -1
        self._chunk_size_threshold = config.chunk_size_threshold

        self.action_queue = Queue()
        self.action_queue_size: list[int] = []  # filled with --debug_visualize_queue_size
        self.action_queue_lock = threading.Lock()
        self.start_barrier = threading.Barrier(2)
        # Set by the control loop while the queue is down to the threshold, cleared when an observation is read.
        self.observation_due = threading.Event()
        # Set by the control loop after every step (see _wait_until_observation_due).
        self.step_done = threading.Event()
        # Held while the robot is read, so that stop() does not disconnect it meanwhile.
        self.robot_read_lock = threading.Lock()

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    @property
    def remote_backend_name(self) -> str:
        return REMOTE_ZMQ_BACKENDS[self.backend]["label"]

    def start(self):
        """Connect to the policy server; False when it does not answer a ping."""
        self.remote_client = REMOTE_ZMQ_BACKENDS[self.backend]["client_cls"](
            server_address=self.server_address,
            timeout_ms=self.config.zmq_timeout_ms,
        )
        if not self.remote_client.ping():
            self.logger.error(f"Failed to connect to {self.remote_backend_name} inference server")
            self.remote_client.close()
            self.remote_client = None
            return False

        self.shutdown_event.clear()
        return True

    def stop(self):
        self.shutdown_event.set()
        with self.robot_read_lock:
            self.robot.disconnect()
        if self.remote_client is not None:
            self.remote_client.close()
            self.remote_client = None

    def _aggregate_action_queues(
        self,
        incoming_actions: list[TimedAction],
        aggregate_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ):
        """Merge a new chunk into the queue; the two actions after the executed one are kept.

        A chunk that meets no queued action to merge with (the queue ran empty) takes over from the
        last action within --restart_blend_steps steps instead of jumping to its own. A further chunk
        that arrives during these steps follows the same ramp.
        """
        if aggregate_fn is None:

            def aggregate_fn(x1, x2):
                return x2

        future_action_queue = Queue()
        with self.action_queue_lock:
            internal_queue = list(self.action_queue.queue)
            current_action_queue = {action.get_timestep(): action.get_action() for action in internal_queue}

            with self.latest_action_lock:
                latest_action = self.latest_action

            guard_until = latest_action + 2
            protected_timesteps = {
                old_action.get_timestep()
                for old_action in internal_queue
                if latest_action < old_action.get_timestep() <= guard_until
            }
            for old_action in internal_queue:
                if old_action.get_timestep() in protected_timesteps:
                    future_action_queue.put(old_action)

            def is_overlap(timestep: int) -> bool:
                return (
                    timestep > latest_action
                    and timestep not in protected_timesteps
                    and timestep in current_action_queue
                )

            overlap_count = sum(is_overlap(a.get_timestep()) for a in incoming_actions)
            ramp_steps = min(self.config.crossfade_steps, overlap_count) or overlap_count
            overlap_index = 0

            if overlap_count == 0:
                kept = list(future_action_queue.queue)
                self.restart_from = kept[-1].get_action() if kept else self.last_action
                self.restart_step = kept[-1].get_timestep() if kept else latest_action

            for new_action in incoming_actions:
                timestep = new_action.get_timestep()
                if timestep <= latest_action or timestep in protected_timesteps:
                    continue

                in_queue = timestep in current_action_queue
                overlap_index += in_queue
                restart_weight = (timestep - self.restart_step) / (self.config.restart_blend_steps + 1)
                restarting = self.restart_from is not None and restart_weight < 1
                if not in_queue and not restarting:
                    future_action_queue.put(new_action)
                    continue

                old_action = current_action_queue.get(timestep)
                if restarting:
                    action = crossfade(self.restart_from, new_action.get_action(), restart_weight)
                elif aggregate_fn is crossfade:
                    new_weight = min(1.0, overlap_index / (ramp_steps + 1))
                    action = crossfade(old_action, new_action.get_action(), new_weight)
                else:
                    action = aggregate_fn(old_action, new_action.get_action())
                future_action_queue.put(
                    TimedAction(timestamp=new_action.get_timestamp(), timestep=timestep, action=action)
                )
            self.action_queue = future_action_queue

    def actions_available(self):
        with self.action_queue_lock:
            return not self.action_queue.empty()

    def _action_tensor_to_action_dict(self, action_tensor: torch.Tensor) -> dict[str, float]:
        return {key: action_tensor[i].item() for i, key in enumerate(self.robot.action_features)}

    def control_loop_action(self) -> dict[str, Any] | None:
        with self.action_queue_lock:
            if self.config.debug_visualize_queue_size:
                self.action_queue_size.append(self.action_queue.qsize())
            try:
                timed_action = self.action_queue.get_nowait()
            except Empty:
                return None
            with self.latest_action_lock:
                self.latest_action = timed_action.get_timestep()
            self.last_action = timed_action.get_action()

        action = self._action_tensor_to_action_dict(timed_action.get_action())
        return self.robot.send_action(action)

    def _ready_to_send_observation(self):
        with self.action_queue_lock:
            return self.action_queue.qsize() / self.action_chunk_size <= self._chunk_size_threshold

    def _build_remote_observation(self, raw_observation: RawObservation) -> dict[str, Any]:
        return REMOTE_ZMQ_BACKENDS[self.backend]["build_observation"](
            raw_observation,
            front_camera_key=self.config.front_camera_key,
            left_wrist_camera_key=self.config.left_wrist_camera_key,
            right_wrist_camera_key=self.config.right_wrist_camera_key,
        )

    def _convert_remote_actions(
        self,
        action_dict: dict[str, Any],
        observation: TimedObservation,
    ) -> list[TimedAction]:
        return REMOTE_ZMQ_BACKENDS[self.backend]["convert_actions"](
            action_dict,
            timestamp=observation.get_timestamp(),
            timestep=observation.get_timestep(),
            environment_dt=self.config.environment_dt,
            client_device=self.config.client_device,
        )

    def _mark_step_done(self) -> None:
        """Control loop: the action of this step is sent; a due observation is to be read now."""
        if self._ready_to_send_observation():
            self.observation_due.set()
        self.step_done.set()

    def _wait_until_observation_due(self) -> bool:
        """Request thread: True right after a step if a chunk is due, False after 0.1 s without a step.

        An observation is read at that moment only. Its chunk starts at the last step sent: read
        somewhere between two steps, it would be off by up to one step, and the robot jumps when it is
        merged. A chunk that was due while the last request ran counts too: it is asked for at the next
        step, although the queue is above the threshold again. The actions executed are newer that way.
        """
        self.step_done.clear()
        if not self.step_done.wait(timeout=0.1) or not self.observation_due.is_set():
            return False
        self.observation_due.clear()
        return True

    def _read_observation(self, task: str) -> TimedObservation | None:
        """Read the robot and the cameras (request thread); None when the client is stopping."""
        with self.robot_read_lock:
            if not self.running:
                return None
            # Taken before the read: the control loop goes on during it.
            with self.latest_action_lock:
                latest_action = self.latest_action
            timestamp = time.time()
            raw_observation: RawObservation = self.robot.get_observation()
        raw_observation["task"] = task
        with self.action_queue_lock:
            queue_empty = self.action_queue.empty()
        return TimedObservation(
            timestamp=timestamp,
            observation=raw_observation,
            timestep=max(latest_action, 0),
            must_go=queue_empty,
        )

    def receive_remote_actions(self):
        """Request thread: read an observation when a chunk is due, ask the policy server, merge the answer.

        Reading waits for the cameras, so it is done here and never in the control loop.
        """
        if self.remote_client is None:
            raise RuntimeError("Run RobotClient.start() before requesting actions.")

        self.start_barrier.wait()

        while self.running:
            if not self._wait_until_observation_due():
                continue

            try:
                observation = self._read_observation(self.config.task)
                if observation is None:
                    break
                remote_observation = self._build_remote_observation(observation.get_observation())

                request_start = time.perf_counter()
                action_dict = self.remote_client.get_action(remote_observation)
                request_time = time.perf_counter() - request_start

                timed_actions = self._convert_remote_actions(action_dict, observation)
                self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))
                self._aggregate_action_queues(timed_actions, self.config.aggregate_fn)

                self.logger.debug(
                    f"{self.remote_backend_name} action request for obs #{observation.get_timestep()} "
                    f"took {request_time * 1000:.2f}ms"
                )

            except Exception as e:
                self.logger.error(f"Error in {self.remote_backend_name} request loop: {e}")
                self.shutdown_event.wait(self.config.environment_dt)

    def control_loop(self) -> None:
        """Execute one queued action per turn at --fps (main thread). Nothing here waits for the
        cameras or the policy server; with an empty queue the robot keeps its last target."""
        self.start_barrier.wait()

        while self.running:
            control_loop_start = time.perf_counter()
            if self.actions_available():
                self.control_loop_action()
            self._mark_step_done()

            time.sleep(max(0, self.config.environment_dt - (time.perf_counter() - control_loop_start)))


@draccus.wrap()
def async_client(cfg: RobotClientConfig):
    logging.info(pformat(asdict(cfg)))

    client = RobotClient(cfg)

    if client.start():
        action_receiver_thread = threading.Thread(target=client.receive_remote_actions, daemon=True)
        action_receiver_thread.start()
        try:
            client.control_loop()
        finally:
            client.stop()
            action_receiver_thread.join(timeout=1.0)
            client.logger.info("Client stopped")
            if cfg.debug_visualize_queue_size:
                visualize_action_queue_size(client.action_queue_size)


def main() -> None:
    register_third_party_plugins()
    async_client()


if __name__ == "__main__":  # python -m ...: the old command
    use_field_defaults()
    main()
