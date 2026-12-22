"""rby1_groot: which image settings reach the training batch of a GR00T N1.7 fine-tuning run.

The batches are built by the functions lerobot-train calls (make_dataset, make_pre_post_processors,
_preprocess_dataset_batch) from a parsed command line, so the flags under test are the real ones.
"""

from __future__ import annotations

import json

import draccus
import pytest
import torch

pytest.importorskip("diffusers", reason="needs lerobot[groot]")
pytest.importorskip("lerobot_policy_rby1")

from lerobot_policy_rby1 import Rby1GrootConfig  # noqa: E402
from synthetic_vla import write_dataset, write_groot  # noqa: E402

from lerobot.configs.train import TrainPipelineConfig  # noqa: E402
from lerobot.datasets.factory import make_dataset  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.groot.processor_groot import (  # noqa: E402
    GrootN17PackInputsStep,
    GrootN17VLMEncodeStep,
)
from lerobot.scripts.lerobot_train import _make_image_augmentation, _preprocess_dataset_batch  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES  # noqa: E402

FRONT = {"front": (120, 160)}
MIXED = {"front": (120, 160), "wrist": (160, 120)}
# One strong jitter that is always applied, so an unchanged batch cannot be bad luck.
JITTER = [
    "--dataset.image_transforms.enable=true",
    "--dataset.image_transforms.max_num_transforms=1",
    '--dataset.image_transforms.tfs={"jitter": {"type": "ColorJitter", "kwargs": {"brightness": [0.4, 0.5]}}}',
]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return write_groot(tmp_path_factory.mktemp("groot"))


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    roots = {}
    for name, cameras in (("front", FRONT), ("mixed", MIXED)):
        roots[name] = tmp_path_factory.mktemp("ds") / name
        write_dataset(roots[name], cameras)
    return roots


def _config(checkpoint, root, *args, policy="rby1_groot"):
    # rby1_groot needs the local processor; stock groot has no option for it (see _build).
    vlm = [f"--policy.vlm_processor_path={checkpoint / 'vlm'}"] if policy == "rby1_groot" else []
    return draccus.parse(TrainPipelineConfig, args=[
        "--dataset.repo_id=local/synthetic", f"--dataset.root={root}", f"--policy.type={policy}",
        f"--policy.base_model_path={checkpoint}", "--policy.device=cpu", "--policy.push_to_hub=false",
        *vlm, *args,
    ])


def _build(cfg, checkpoint):
    dataset = make_dataset(cfg)
    preprocessor, _ = make_pre_post_processors(cfg.policy, dataset_stats=dataset.meta.stats, dataset_meta=dataset.meta)
    if cfg.policy.type == "groot":
        _step(preprocessor, GrootN17VLMEncodeStep).model_name = str(checkpoint / "vlm")
    return dataset, preprocessor


def _step(pipeline, step_type):
    return next(step for step in pipeline.steps if isinstance(step, step_type))


def _batch(cfg, checkpoint, seed=0):
    """The first training batch, as lerobot-train hands it to the policy."""
    dataset, preprocessor = _build(cfg, checkpoint)
    torch.manual_seed(seed)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
    augmentation = _make_image_augmentation(cfg, dataset, torch.device("cpu"), 0)
    if augmentation is not None:
        batch = augmentation.observation(batch)
    with torch.no_grad():  # no random crop, so only the flags under test differ
        return _preprocess_dataset_batch(batch, dataset.meta.camera_keys, {}, preprocessor)


def _grid(batch):
    return [tuple(row) for row in batch["image_grid_thw"].tolist()]


# --- What stock lerobot does -------------------------------------------------------------


def test_stock_groot_takes_image_settings_from_the_checkpoint_only(checkpoint, datasets):
    _, preprocessor = _build(_config(checkpoint, datasets["front"], policy="groot"), checkpoint)
    vlm = _step(preprocessor, GrootN17VLMEncodeStep)
    assert (vlm.use_albumentations, vlm.shortest_image_edge, vlm.crop_fraction) == (True, 256, 0.95)
    with pytest.raises(draccus.utils.DecodingError, match="`crop_fraction` are not valid for GrootConfig"):
        _config(checkpoint, datasets["front"], "--policy.crop_fraction=0.8", policy="groot")


@pytest.mark.parametrize("policy", ["groot", "rby1_groot"])
@pytest.mark.parametrize("backend", ["dataloader", "gpu"])
def test_color_jitter_reaches_the_training_batch(checkpoint, datasets, policy, backend):
    plain = _batch(_config(checkpoint, datasets["front"], policy=policy), checkpoint)
    jittered = _batch(
        _config(checkpoint, datasets["front"], *JITTER, f"--dataset.image_transforms.backend={backend}",
                "--dataset.image_transforms.gpu_compile=false", policy=policy), checkpoint)
    assert _grid(plain) == _grid(jittered)
    # pixel_values are normalized with mean = std = 0.5; undo that to compare brightness.
    ratio = (jittered["pixel_values"] / 2 + 0.5).mean() / (plain["pixel_values"] / 2 + 0.5).mean()
    assert 0.38 < ratio < 0.52


def test_disabled_image_transforms_leave_the_batch_unchanged(checkpoint, datasets):
    disabled = ["--dataset.image_transforms.enable=false", *JITTER[1:]]
    plain = _batch(_config(checkpoint, datasets["front"]), checkpoint)
    batch = _batch(_config(checkpoint, datasets["front"], *disabled), checkpoint)
    assert torch.equal(plain["pixel_values"], batch["pixel_values"])


# --- What the plugin adds ----------------------------------------------------------------


def test_defaults_match_stock_groot(checkpoint, datasets):
    stock = _batch(_config(checkpoint, datasets["front"], policy="groot"), checkpoint)
    plugin = _batch(_config(checkpoint, datasets["front"]), checkpoint)
    assert stock.keys() == plugin.keys()
    for key, value in stock.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, plugin[key]), key


def test_overrides_change_the_training_batch(checkpoint, datasets):
    base = _batch(_config(checkpoint, datasets["front"]), checkpoint)
    cropped = _batch(_config(checkpoint, datasets["front"], "--policy.crop_fraction=0.5"), checkpoint)
    assert _grid(base) == _grid(cropped)
    assert not torch.allclose(base["pixel_values"], cropped["pixel_values"], atol=0.05)

    small = _batch(_config(checkpoint, datasets["front"], "--policy.shortest_image_edge=128"), checkpoint)
    assert small["pixel_values"].shape[0] < base["pixel_values"].shape[0] / 3


def test_state_dropout_override(checkpoint, datasets):
    cfg = _config(checkpoint, datasets["front"], "--policy.state_dropout_prob=0.0")
    _, preprocessor = _build(cfg, checkpoint)
    assert _step(preprocessor, GrootN17PackInputsStep).state_dropout_prob == 0.0


def test_mixed_camera_resolutions_need_the_letter_box(checkpoint, datasets):
    """The reason rby1-gr00t patches image_augmentations.py: 480x640 front, 640x480 wrists."""
    with pytest.raises(ValueError, match="same shape"):
        _batch(_config(checkpoint, datasets["mixed"], policy="groot"), checkpoint)

    batch = _batch(_config(checkpoint, datasets["mixed"], "--policy.letter_box_transform=true"), checkpoint)
    assert _grid(batch) == [(1, 16, 16)] * 4  # 2 samples x 2 cameras, 256x256 px each
    assert batch["pixel_values"].min() == -1.0  # black padding


def test_letter_box_treats_each_camera_on_its_own():
    """Isaac-GR00T pads per camera, so a small camera must not shrink next to a larger one."""
    from lerobot.lerobot_types import TransitionKey
    from lerobot.policies.groot.processor_groot import _transform_n1_7_image_for_vlm_albumentations
    from lerobot_policy_rby1.processor_rby1_groot import Rby1LetterBoxStep

    def transform(image):
        return _transform_n1_7_image_for_vlm_albumentations(
            image, image_crop_size=None, image_target_size=[256, 256], shortest_image_edge=256,
            crop_fraction=0.95, letter_box_transform=True)

    images = {"small": torch.randint(0, 256, (240, 320, 3), dtype=torch.uint8),
              "wrist": torch.randint(0, 256, (640, 480, 3), dtype=torch.uint8)}
    observation = {f"observation.images.{k}": v.permute(2, 0, 1)[None] / 255 for k, v in images.items()}
    out = Rby1LetterBoxStep(edge=256)({TransitionKey.OBSERVATION: observation})[TransitionKey.OBSERVATION]
    for name, image in images.items():
        boxed = out[f"observation.images.{name}"][0].permute(1, 2, 0).numpy()
        assert (transform(boxed) == transform(image.numpy())).all(), name


def test_overrides_survive_saving_and_win_over_the_saved_pipeline(checkpoint, datasets, tmp_path):
    cfg = _config(checkpoint, datasets["mixed"], "--policy.letter_box_transform=true", "--policy.crop_fraction=0.8")
    _, preprocessor = _build(cfg, checkpoint)
    cfg.policy.save_pretrained(tmp_path)
    preprocessor.save_pretrained(tmp_path)
    _, postprocessor = make_pre_post_processors(cfg.policy, dataset_stats={"action": {"min": [0.0], "max": [1.0]}})
    postprocessor.save_pretrained(tmp_path)

    saved = [step["registry_name"] for step in json.loads((tmp_path / "policy_preprocessor.json").read_text())["steps"]]
    assert saved.count("rby1_letter_box") == 1

    loaded, _ = make_pre_post_processors(cfg.policy, pretrained_path=str(tmp_path))
    assert [type(s) for s in loaded.steps] == [type(s) for s in preprocessor.steps]
    assert _step(loaded, GrootN17VLMEncodeStep).crop_fraction == 0.8

    cfg.policy.crop_fraction = 0.9
    loaded, _ = make_pre_post_processors(cfg.policy, pretrained_path=str(tmp_path))
    assert _step(loaded, GrootN17VLMEncodeStep).crop_fraction == 0.9


def test_hub_id_uses_the_checkpoint_settings(checkpoint, datasets, monkeypatch):
    """Stock lerobot reads processor_config.json from local directories only."""
    import lerobot_policy_rby1.processor_rby1_groot as plugin

    monkeypatch.setattr(plugin, "snapshot_download", lambda *a, **k: str(checkpoint))
    for policy, albumentations in (("groot", False), ("rby1_groot", True)):
        cfg = _config(checkpoint, datasets["front"], policy=policy)
        cfg.policy.base_model_path = "nvidia/GR00T-N1.7-3B"
        _, preprocessor = _build(cfg, checkpoint)
        assert _step(preprocessor, GrootN17VLMEncodeStep).use_albumentations is albumentations
        assert cfg.policy.base_model_path == "nvidia/GR00T-N1.7-3B"


@pytest.mark.parametrize("values", [{"crop_fraction": 1.5}, {"state_dropout_prob": -1.0}, {"shortest_image_edge": 0}])
def test_invalid_overrides_are_rejected(values):
    with pytest.raises(ValueError, match=f"{next(iter(values))} must be"):
        Rby1GrootConfig(device="cpu", **values)
