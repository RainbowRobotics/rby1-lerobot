"""Processors of ``rby1_groot``: lerobot's GR00T pipeline with the config's overrides applied.

lerobot copies the image settings of ``processor_config.json`` into the pipeline steps
and has no config field for them. Both factories below let lerobot build the pipeline
first and then set the fields the user asked for on the finished steps.
"""

from __future__ import annotations

import logging
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.policies.groot.processor_groot import (
    GrootN17PackInputsStep,
    GrootN17VLMEncodeStep,
    make_groot_pre_post_processors,
    make_groot_pre_post_processors_from_pretrained,
)
from lerobot.processor import PolicyProcessorPipeline, ProcessorStep, ProcessorStepRegistry
from lerobot.utils.constants import OBS_IMAGE, OBS_IMAGES
from lerobot.utils.hub import split_hub_reference

from .configuration_rby1_groot import Rby1GrootConfig

logger = logging.getLogger(__name__)

# The files lerobot's _load_n1_7_checkpoint_processor_assets reads.
_SIDECARS = ["config.json", "processor_config.json", "statistics.json", "embodiment_id.json"]


@ProcessorStepRegistry.register(name="rby1_letter_box")
@dataclass
class Rby1LetterBoxStep(ProcessorStep):
    """Pad every camera image to its own square, centered on black.

    The GR00T pack step stacks the cameras into a single array, which fails when their
    resolutions differ. lerobot's own ``letter_box_transform`` runs after that step.
    Squares of different sizes are also resized to ``edge``, the size the image transform
    resizes to first, so each camera ends up as Isaac-GR00T's per-camera padding leaves it.
    """

    edge: int = 256

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = transition.get(TransitionKey.OBSERVATION) or {}
        keys = [k for k in observation if k == OBS_IMAGE or k.startswith(f"{OBS_IMAGES}.")]
        if not keys:
            return transition
        padded = {k: _pad_to_square(observation[k]) for k in keys}
        if len({image.shape[-1] for image in padded.values()}) > 1:
            padded = {k: _resize_square(image, self.edge) for k, image in padded.items()}
        return {**transition, TransitionKey.OBSERVATION: {**observation, **padded}}

    def get_config(self) -> dict[str, Any]:
        return {"edge": self.edge}

    def transform_features(self, features):
        return features


def _pad_to_square(image: torch.Tensor) -> torch.Tensor:
    height, width = image.shape[-2:]
    edge = max(height, width)
    top, left = (edge - height) // 2, (edge - width) // 2
    return F.pad(image, (left, edge - width - left, top, edge - height - top))


def _resize_square(image: torch.Tensor, edge: int) -> torch.Tensor:
    """cv2 INTER_AREA on uint8, as in Isaac-GR00T's transform; returns uint8."""
    if image.is_floating_point():
        image = (image.clamp(0, 1) * 255.0).to(torch.uint8)  # as the pack step converts it
    if image.shape[-1] == edge:
        return image
    frames = image.reshape(-1, *image.shape[-3:]).permute(0, 2, 3, 1).cpu().numpy()
    resized = np.stack([cv2.resize(frame, (edge, edge), interpolation=cv2.INTER_AREA) for frame in frames])
    return torch.from_numpy(resized).permute(0, 3, 1, 2).reshape(*image.shape[:-2], edge, edge).to(image.device)


def _with_local_sidecars(config: Rby1GrootConfig) -> Rby1GrootConfig:
    """Point ``base_model_path`` at a local directory holding the checkpoint's sidecar files.

    lerobot reads ``processor_config.json`` only from a local directory. With a Hub id it
    silently uses its own defaults, so the same model is preprocessed differently.
    """
    if config.base_model_path is None or Path(config.base_model_path).expanduser().is_dir():
        return config
    repo_id, revision = split_hub_reference(config.base_model_path)
    config = copy(config)
    config.base_model_path = snapshot_download(repo_id, revision=revision, allow_patterns=_SIDECARS)
    return config


def _apply_overrides(preprocessor: PolicyProcessorPipeline, config: Rby1GrootConfig) -> None:
    """Set the config's non-None preprocessing values on the pipeline steps."""
    vlm_values: dict[str, Any] = {
        "use_albumentations": config.use_albumentations,
        "shortest_image_edge": config.shortest_image_edge,
        "crop_fraction": config.crop_fraction,
        "image_target_size": None if config.image_target_size is None else list(config.image_target_size),
        "letter_box_transform": config.letter_box_transform,
        "model_name": config.vlm_processor_path,
    }
    _set_fields(preprocessor, GrootN17VLMEncodeStep, vlm_values)
    _set_fields(preprocessor, GrootN17PackInputsStep, {"state_dropout_prob": config.state_dropout_prob})

    steps = [step for step in preprocessor.steps if not isinstance(step, Rby1LetterBoxStep)]
    vlm = next(step for step in steps if isinstance(step, GrootN17VLMEncodeStep))
    if vlm.letter_box_transform:
        edge = vlm.shortest_image_edge or (vlm.image_target_size or [256])[0]
        pack_index = next(i for i, step in enumerate(steps) if isinstance(step, GrootN17PackInputsStep))
        steps.insert(pack_index, Rby1LetterBoxStep(edge=edge))
    preprocessor.steps = steps


def _set_fields(preprocessor: PolicyProcessorPipeline, step_type: type, values: dict[str, Any]) -> None:
    step = next((step for step in preprocessor.steps if isinstance(step, step_type)), None)
    if step is None:
        raise ValueError(f"GR00T preprocessor has no {step_type.__name__}; is the lerobot version supported?")
    for name, value in values.items():
        if value is None:
            continue
        # setattr would accept a field lerobot has renamed and then do nothing.
        if not hasattr(step, name):
            raise ValueError(f"{step_type.__name__} has no field {name!r}; is the lerobot version supported?")
        if getattr(step, name) != value:
            logger.info("%s.%s: %r -> %r", step_type.__name__, name, getattr(step, name), value)
            setattr(step, name, value)


def make_rby1_groot_pre_post_processors(
    config: Rby1GrootConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    dataset_meta: Any | None = None,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Build the processors for fine-tuning a base checkpoint."""
    preprocessor, postprocessor = make_groot_pre_post_processors(
        _with_local_sidecars(config), dataset_stats=dataset_stats, dataset_meta=dataset_meta
    )
    _apply_overrides(preprocessor, config)
    return preprocessor, postprocessor


def make_rby1_groot_pre_post_processors_from_pretrained(
    config: Rby1GrootConfig, pretrained_path: str, **kwargs: Any
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Load the processors of a saved checkpoint (resume, eval, rollout, policy server)."""
    preprocessor, postprocessor = make_groot_pre_post_processors_from_pretrained(
        config=config, pretrained_path=pretrained_path, **kwargs
    )
    _apply_overrides(preprocessor, config)
    return preprocessor, postprocessor
