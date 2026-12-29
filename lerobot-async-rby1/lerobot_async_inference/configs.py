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

from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from lerobot.robots.config import RobotConfig

SUPPORTED_BACKENDS = ["groot_zmq", "pi05_zmq"]
# Old names; a Thor and a GPU Pi0.5 server speak the same protocol.
BACKEND_ALIASES = {"pi05_thor": "pi05_zmq"}


def crossfade(old: torch.Tensor, new: torch.Tensor, new_weight: float = 0.5) -> torch.Tensor:
    return (1 - new_weight) * old + new_weight * new


AGGREGATE_FUNCTIONS = {
    "crossfade": crossfade,
    "weighted_average": lambda old, new: 0.3 * old + 0.7 * new,
    "weighted_90": lambda old, new: 0.1 * old + 0.9 * new,
    "weighted_80": lambda old, new: 0.2 * old + 0.8 * new,
    "weighted_60": lambda old, new: 0.4 * old + 0.6 * new,
    "weighted_50": lambda old, new: 0.5 * old + 0.5 * new,
    "latest_only": lambda old, new: new,
    "average": lambda old, new: 0.5 * old + 0.5 * new,
    "conservative": lambda old, new: 0.7 * old + 0.3 * new,
}


def get_aggregate_function(name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if name not in AGGREGATE_FUNCTIONS:
        raise ValueError(f"Unknown aggregate function '{name}'. Available: {list(AGGREGATE_FUNCTIONS)}")
    return AGGREGATE_FUNCTIONS[name]


@dataclass
class RobotClientConfig:
    robot: RobotConfig = field(metadata={"help": "Robot configuration"})
    backend: str = field(default="pi05_zmq", metadata={"help": f"Policy server protocol: {SUPPORTED_BACKENDS}"})
    task: str = field(default="", metadata={"help": "Task instruction sent with every observation"})
    server_address: str = field(default="localhost:5555", metadata={"help": "Policy server address (host:port)"})
    client_device: str = field(default="cpu", metadata={"help": "Device the received actions are moved to"})
    chunk_size_threshold: float = field(
        default=0.5,
        metadata={"help": "Request the next chunk when the queue holds this share of a chunk or less"},
    )
    fps: int = field(
        default=30,
        metadata={"help": "Control loop rate (Hz), one action per turn: the dataset fps plays the policy at its own speed"},
    )
    zmq_timeout_ms: int = field(default=10_000, metadata={"help": "Timeout of one request (ms)"})
    front_camera_key: str = field(default="front", metadata={"help": "Camera name of the front (head) camera"})
    right_wrist_camera_key: str = field(default="right", metadata={"help": "Camera name of the right wrist camera"})
    left_wrist_camera_key: str = field(default="left", metadata={"help": "Camera name of the left wrist camera"})
    aggregate_fn_name: str = field(
        default="weighted_average",
        metadata={"help": f"How an overlapping new chunk is merged into the queue: {list(AGGREGATE_FUNCTIONS)}"},
    )
    crossfade_steps: int = field(
        default=0,
        metadata={"help": "With crossfade: overlap steps the new chunk takes to reach full weight (0 = all)"},
    )
    restart_blend_steps: int = field(
        default=10,
        metadata={"help": "Steps over which a chunk that meets an empty queue takes over from the last action (0 = at once)"},
    )
    debug_visualize_queue_size: bool = field(
        default=False, metadata={"help": "Plot the action queue size over the run when the client stops"}
    )
    # Options of the 0.5.x / 0.6.x clients. They configured the gRPC policy server; a ZMQ server
    # decides both itself, so they are accepted for old commands and not used.
    actions_per_chunk: int | None = field(default=None, metadata={"help": "Not used (old commands)"})
    policy_device: str | None = field(default=None, metadata={"help": "Not used (old commands)"})

    @property
    def environment_dt(self) -> float:
        return 1 / self.fps

    def __post_init__(self):
        self.backend = BACKEND_ALIASES.get(self.backend, self.backend)
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"backend must be one of {SUPPORTED_BACKENDS}, got {self.backend!r}")
        if not self.server_address:
            raise ValueError("server_address cannot be empty")
        if not self.client_device:
            raise ValueError("client_device cannot be empty")
        if not 0 <= self.chunk_size_threshold <= 1:
            raise ValueError(f"chunk_size_threshold must be between 0 and 1, got {self.chunk_size_threshold}")
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if self.zmq_timeout_ms <= 0:
            raise ValueError(f"zmq_timeout_ms must be positive, got {self.zmq_timeout_ms}")
        for name in ("front_camera_key", "right_wrist_camera_key", "left_wrist_camera_key"):
            if not getattr(self, name):
                raise ValueError(f"{name} cannot be empty")
        if self.crossfade_steps < 0:
            raise ValueError(f"crossfade_steps must be non-negative, got {self.crossfade_steps}")
        if self.restart_blend_steps < 0:
            raise ValueError(f"restart_blend_steps must be non-negative, got {self.restart_blend_steps}")

        self.aggregate_fn = get_aggregate_function(self.aggregate_fn_name)
