"""Configuration for the LeRobot 0.7.x ZMQ-only robot client."""
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from lerobot.robots.config import RobotConfig

AGGREGATE_FUNCTIONS: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "weighted_average": lambda old, new: 0.2 * old + 0.8 * new,
    "latest_only": lambda old, new: new,
    "average": lambda old, new: 0.5 * old + 0.5 * new,
    "conservative": lambda old, new: 0.7 * old + 0.3 * new,
}


def get_aggregate_function(name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    try:
        return AGGREGATE_FUNCTIONS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown aggregate_fn_name {name!r}; choose from {tuple(AGGREGATE_FUNCTIONS)}") from exc


_BACKEND_ALIASES = {
    "pi05": "pi05", "pi05_zmq": "pi05",
    "groot_n16": "groot_n16", "groot_zmq": "groot_n16",
}


@dataclass
class RobotClientConfig:
    robot: RobotConfig = field(metadata={"help": "LeRobot robot configuration, e.g. --robot.type=rby1"})
    backend: str = "pi05"
    server_address: str = "localhost:5556"
    zmq_timeout_ms: int = 30_000
    task: str = ""
    client_device: str = "cpu"
    # Optional physical schema from the dataset used to train the served policy.
    # No metadata retains the original 16D joint protocol.
    meta_path: str | None = None

    fps: int = 30
    actions_per_chunk: int = 50  # Legacy field; does not truncate server response.
    chunk_size_threshold: float = 0.8
    aggregate_fn_name: str = "weighted_average"
    guard_steps: int = 4
    front_camera_key: str = "front"
    left_wrist_camera_key: str = "left"
    right_wrist_camera_key: str = "right"
    image_crop_params: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    debug_visualize_queue_size: bool = False
    interpolation_multiplier: int = 1
    return_to_initial_position: bool = False

    @property
    def environment_dt(self) -> float:
        return 1.0 / self.fps

    @property
    def control_dt(self) -> float:
        return self.environment_dt / self.interpolation_multiplier

    @property
    def aggregate_fn(self) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        return get_aggregate_function(self.aggregate_fn_name)

    @property
    def policy_adapter_name(self) -> str:
        return _BACKEND_ALIASES.get(self.backend, self.backend)

    def __post_init__(self) -> None:
        if not self.backend.strip():
            raise ValueError("backend cannot be empty")
        if not self.server_address:
            raise ValueError("server_address cannot be empty")
        if self.fps <= 0 or self.actions_per_chunk <= 0:
            raise ValueError("fps and actions_per_chunk must be positive")
        if self.zmq_timeout_ms <= 0:
            raise ValueError("zmq_timeout_ms must be positive")
        if not 0 <= self.chunk_size_threshold <= 1:
            raise ValueError("chunk_size_threshold must be between 0 and 1")
        if self.guard_steps < 0:
            raise ValueError("guard_steps must be nonnegative")
        if self.interpolation_multiplier not in (1, 2):
            raise ValueError("interpolation_multiplier must be 1 or 2")
        if not self.client_device:
            raise ValueError("client_device cannot be empty")
        for key in (self.front_camera_key, self.left_wrist_camera_key, self.right_wrist_camera_key):
            if not key:
                raise ValueError("camera keys must not be empty")
        get_aggregate_function(self.aggregate_fn_name)
        if self.meta_path is not None and self.policy_adapter_name != "pi05":
            raise ValueError("meta_path is currently supported only by pi05")
        if self.meta_path is not None and self.return_to_initial_position:
            raise ValueError("return_to_initial_position is unsupported in metadata mode")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RobotClientConfig":
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in (
            "backend", "server_address", "zmq_timeout_ms", "task", "client_device", "meta_path",
            "fps", "actions_per_chunk", "chunk_size_threshold", "aggregate_fn_name", "guard_steps",
            "front_camera_key", "left_wrist_camera_key", "right_wrist_camera_key", "image_crop_params",
            "debug_visualize_queue_size", "interpolation_multiplier", "return_to_initial_position",
        )}
