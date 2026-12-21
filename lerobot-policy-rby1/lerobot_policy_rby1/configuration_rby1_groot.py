"""``--policy.type=rby1_groot``: GR00T N1.7 with configurable image preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.groot.configuration_groot import GrootConfig


@PreTrainedConfig.register_subclass("rby1_groot")
@dataclass
class Rby1GrootConfig(GrootConfig):
    """``GrootConfig`` plus the preprocessing settings lerobot takes from the checkpoint only.

    ``None`` keeps the checkpoint's value, so the defaults behave like ``groot``.
    The resolved values are saved in ``policy_preprocessor.json``; a value set here
    also wins over that file when a fine-tuned checkpoint is loaded.
    """

    # Isaac-GR00T's cv2 transform (keeps the aspect ratio, random crop in training).
    # False selects lerobot's torch transform (center crop, resizes to a square).
    use_albumentations: bool | None = None
    # Resize the shortest image edge to this before cropping (px)
    shortest_image_edge: int | None = None
    # Fraction of each edge the crop keeps; 1.0 disables cropping
    crop_fraction: float | None = None
    # Output size (height, width) of the image transform (px)
    image_target_size: tuple[int, int] | None = None
    # Pad every camera to a square before anything else. Needed when the cameras do
    # not share one resolution, e.g. a 480x640 front and 640x480 wrist cameras.
    letter_box_transform: bool | None = None
    # Probability of zeroing the state of a training sample
    state_dropout_prob: float | None = None
    # Hub id or directory of the Qwen3-VL processor, for hosts without access to the
    # gated nvidia/Cosmos-Reason2-2B
    vlm_processor_path: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.crop_fraction is not None and not 0.0 < self.crop_fraction <= 1.0:
            raise ValueError(f"crop_fraction must be in (0, 1], got {self.crop_fraction}")
        if self.state_dropout_prob is not None and not 0.0 <= self.state_dropout_prob <= 1.0:
            raise ValueError(f"state_dropout_prob must be in [0, 1], got {self.state_dropout_prob}")
        if self.shortest_image_edge is not None and self.shortest_image_edge <= 0:
            raise ValueError(f"shortest_image_edge must be positive, got {self.shortest_image_edge}")
