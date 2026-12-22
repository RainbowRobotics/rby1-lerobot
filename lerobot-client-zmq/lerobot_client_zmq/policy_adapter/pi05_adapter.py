"""Pi0.5 ZMQ protocol; ordered physical dimensions come from FeatureSchema."""
from typing import Any
import numpy as np
from .base import ACTION_NAMES, BasePolicyAdapter, LEGACY_SCHEMA

PI05_STATE_KEYS = ACTION_NAMES  # compatibility exports
ACTION_DOF = len(ACTION_NAMES)
ARM_DOF = 7
GRIPPER_DOF = 1


def ensure_uint8_hwc_image(image: Any) -> np.ndarray:
    image_arr = np.asarray(image)
    if image_arr.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got {image_arr.shape}")
    if image_arr.shape[0] == 3 and image_arr.shape[-1] != 3:
        image_arr = np.transpose(image_arr, (1, 2, 0))
    if image_arr.shape[-1] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {image_arr.shape}")
    if image_arr.dtype == np.uint8:
        return np.ascontiguousarray(image_arr)
    if np.issubdtype(image_arr.dtype, np.floating):
        if not np.isfinite(image_arr).all():
            raise ValueError("Image contains NaN or Inf")
        max_val = image_arr.max(initial=0.0)
        image_arr = np.clip(image_arr, 0.0, 1.0 if max_val <= 1.0 else 255.0)
        if max_val <= 1.0:
            image_arr = image_arr * 255.0
    return np.ascontiguousarray(image_arr.astype(np.uint8))


def _squeeze_optional_batch(array: np.ndarray) -> np.ndarray:
    # (1,D) is a valid single-step chunk, not an optional batch axis.
    return array[0] if array.ndim == 3 and array.shape[0] == 1 else array


def _get_action_part(action_dict, key, dim):
    if key not in action_dict:
        raise KeyError(f"pi05 action response missing key: {key}")
    action = _squeeze_optional_batch(np.asarray(action_dict[key], dtype=np.float32))
    if action.ndim != 2 or action.shape[1] != dim:
        raise ValueError(f"Expected {key} shape (T,{dim}) or (1,T,{dim}), got {action.shape}")
    return action


class Pi05Adapter(BasePolicyAdapter):
    name = "pi05"

    def build_observation(self, raw_observation: dict[str, Any]) -> dict[str, Any]:
        observation = self.normalize_observation(raw_observation)
        state = np.asarray([observation[key] for key in self.state_names], dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError(f"Invalid {self.state_dim}D state: {state.shape}")
        result = {"observation/state": state, "prompt": str(observation.get("task", ""))}
        shapes = dict(self.schema.camera_shapes)
        for role, raw_key in (("front", self.front_camera_key), ("left", self.left_wrist_camera_key),
                              ("right", self.right_wrist_camera_key)):
            image = ensure_uint8_hwc_image(observation[raw_key])
            expected = shapes.get(role)
            if expected is not None and tuple(image.shape) != expected:
                raise ValueError(f"Camera {role}: expected {expected}, got {image.shape}")
            result[f"observation/{role}_image"] = image
        return result

    def parse_actions(self, action_response: dict[str, Any]) -> np.ndarray:
        if "actions" in action_response:
            actions = _squeeze_optional_batch(np.asarray(action_response["actions"], dtype=np.float32))
            if actions.ndim != 2 or actions.shape[1] != self.action_dim or not len(actions):
                raise ValueError(f"Expected (T,{self.action_dim}) or (1,T,{self.action_dim}), got {actions.shape}; no implicit truncation")
        else:
            # Named-part protocol is only defined for legacy dual-arm joint layout.
            canonical = tuple(n.removesuffix(".pos") for n in self.action_names)
            if canonical != LEGACY_SCHEMA.action_names:
                raise ValueError("Non-legacy pi05 schema requires combined 'actions' response")
            parts = [_get_action_part(action_response, key, dim) for key, dim in
                     (("right_arm", 7), ("left_arm", 7), ("right_gripper", 1), ("left_gripper", 1))]
            if len({p.shape[0] for p in parts}) != 1 or not len(parts[0]):
                raise ValueError("pi05 action chunk lengths do not match or are empty")
            actions = np.concatenate(parts, axis=-1)
        if not np.isfinite(actions).all():
            raise ValueError("Policy actions contain NaN or Inf")
        return np.ascontiguousarray(actions, dtype=np.float32)
