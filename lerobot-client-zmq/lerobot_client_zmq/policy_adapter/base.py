"""Common policy adapter; ordered state and action schemas are independent."""
from abc import ABC, abstractmethod
from typing import Any
import numpy as np
import torch

from ..feature_schema import FeatureSchema
from ..helpers import RawObservation, TimedAction

# Kept for legacy Pi0.5 / GR00T and external imports.
ACTION_NAMES = (
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "right_gripper_0", "left_gripper_0",
)
LEGACY_SCHEMA = FeatureSchema(ACTION_NAMES, ACTION_NAMES)


def _find_feature_key(features: Any, name: str) -> str:
    """Only allow exact names or the legacy bare/.pos spelling alias."""
    if name in features:
        return name
    alt = name.removesuffix(".pos") if name.endswith(".pos") else (
        f"{name}.pos" if "." not in name else None
    )
    if alt is not None and alt in features:
        return alt
    raise KeyError(f"Missing robot feature: {name} (alias: {alt})")


class BasePolicyAdapter(ABC):
    name = "base"

    def __init__(self, front_camera_key="front", left_wrist_camera_key="left",
                 right_wrist_camera_key="right", schema: FeatureSchema | None = None):
        self.front_camera_key = front_camera_key
        self.left_wrist_camera_key = left_wrist_camera_key
        self.right_wrist_camera_key = right_wrist_camera_key
        self.schema = schema if schema is not None else LEGACY_SCHEMA
        self.explicit_schema = schema is not None
        self.state_names = self.schema.state_names
        self.action_names = self.schema.action_names
        self._action_keys: dict[str, str] = {}
        self._observation_keys: dict[str, str] = {}

    @property
    def action_dim(self):
        return self.schema.action_dim

    @property
    def state_dim(self):
        return self.schema.state_dim

    @property
    def mobile_action(self):
        return any(n in self.action_names for n in ("x.vel", "y.vel", "theta.vel"))

    @property
    def supports_initial_return(self):
        # Keep the old joint-only feature; never ramp EE/null/velocity commands
        # from a joint state. Explicit schema mode is intentionally conservative.
        return not self.explicit_schema

    def validate_robot(self, robot: Any) -> None:
        action_keys = {n: _find_feature_key(robot.action_features, n) for n in self.action_names}
        obs_keys = {n: _find_feature_key(robot.observation_features, n) for n in self.state_names}
        if len(set(action_keys.values())) != len(action_keys) or len(set(obs_keys.values())) != len(obs_keys):
            raise ValueError("Multiple schema names map to the same robot feature")
        extra = set(robot.action_features) - set(action_keys.values())
        if extra:
            raise ValueError(f"Robot action features not in policy schema: {sorted(extra)}")
        cameras = (self.front_camera_key, self.left_wrist_camera_key, self.right_wrist_camera_key)
        if len(set(cameras)) != 3:
            raise ValueError("Front, left and right cameras must be distinct")
        for key in cameras:
            if key not in robot.observation_features:
                raise KeyError(f"Missing robot camera feature: {key}")
        if self.mobile_action and not callable(getattr(robot, "hold", None)):
            raise ValueError("Mobile policy requires a driver with hold() to stop base on starvation")
        self._action_keys = action_keys
        self._observation_keys = obs_keys

    def normalize_observation(self, raw_observation: RawObservation) -> RawObservation:
        observation = dict(raw_observation)
        for name, robot_key in self._observation_keys.items():
            observation[name] = raw_observation[robot_key]
        return observation

    @abstractmethod
    def build_observation(self, raw_observation: RawObservation) -> dict[str, Any]: ...

    @abstractmethod
    def parse_actions(self, action_response: dict[str, Any]) -> np.ndarray: ...

    def convert_actions(self, action_response, *, timestamp, timestep,
                        environment_dt, client_device="cpu") -> list[TimedAction]:
        actions = np.asarray(self.parse_actions(action_response), dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim or not len(actions):
            raise ValueError(f"Expected nonempty (T, {self.action_dim}) actions, got {actions.shape}")
        if not np.isfinite(actions).all():
            raise ValueError("Policy actions contain NaN or Inf")
        device = torch.device(client_device)
        return [TimedAction(timestamp=timestamp+i*environment_dt, timestep=timestep+i,
                            action=torch.from_numpy(np.ascontiguousarray(action)).to(device=device, dtype=torch.float32))
                for i, action in enumerate(actions)]

    def to_robot_action(self, action: torch.Tensor | np.ndarray) -> dict[str, float]:
        if tuple(action.shape) != (self.action_dim,):
            raise ValueError(f"Expected ({self.action_dim},) action, got {action.shape}")
        if not self._action_keys:
            raise RuntimeError("Call validate_robot() before dispatch")
        command = {self._action_keys[name]: float(action[i]) for i, name in enumerate(self.action_names)}
        if not np.isfinite(list(command.values())).all():
            raise ValueError("Robot command contains NaN or Inf")
        return command
