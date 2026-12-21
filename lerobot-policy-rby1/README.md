# lerobot_policy_rby1

LeRobot policy plugin for the RB-Y1. It adds `--policy.type=rby1_groot`: LeRobot's own
GR00T N1.7 policy with the image preprocessing exposed as command-line options. LeRobot
itself is not modified.

```bash
pip install 'lerobot[core_scripts,training,groot]==0.7.1'
pip install -e lerobot-policy-rby1
```

## Why

In LeRobot 0.7.1, `--policy.type=groot` copies the image settings from the base checkpoint's
`processor_config.json` into the processor steps. `GrootConfig` has no field for them, so
they cannot be changed from the command line. Fine-tuned checkpoints store the copied
values in `policy_preprocessor.json`, which fixes them again on resume and at inference.

`--dataset.image_transforms.*` (color jitter etc.) is separate: it runs before these steps
and works with both `groot` and `rby1_groot`.

## Options

All default to `None`, which keeps the checkpoint's value.

| Option | GR00T-N1.7-3B | Description |
|---|---|---|
| `--policy.letter_box_transform` | `false` | Pad all cameras to one square. Required when their resolutions differ (e.g. 480x640 front, 640x480 wrists): `groot` stops with an error on such a dataset |
| `--policy.use_albumentations` | `true` | Isaac-GR00T's transform (keeps the aspect ratio, random crop in training) or LeRobot's (center crop, square resize) |
| `--policy.shortest_image_edge` | `256` | Resize the shortest edge to this (px) |
| `--policy.crop_fraction` | `0.95` | Fraction of each edge the crop keeps; `1.0` disables it |
| `--policy.image_target_size` | `[256, 256]` | Output height and width (px) |
| `--policy.state_dropout_prob` | `0.2` | Probability of zeroing the state of a training sample |
| `--policy.vlm_processor_path` | `nvidia/Cosmos-Reason2-2B` | Where to load the Qwen3-VL processor from; that repository is gated |

There is one difference from `groot` without any option set: with a Hub id as
`--policy.base_model_path`, `groot` does not read `processor_config.json` and uses its own
defaults (no albumentations, no state dropout). `rby1_groot` downloads the file, so a Hub
id and a local copy of the checkpoint give the same preprocessing.

## Fine-tuning

LeRobot does not apply the checkpoint's `color_jitter_params`. The `image_transforms`
options below request the same ranges:

```bash
lerobot-train --policy.type=rby1_groot --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.letter_box_transform=true --policy.push_to_hub=false \
  --dataset.repo_id=<hf_user>/<dataset> \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.max_num_transforms=1 \
  --dataset.image_transforms.tfs='{"jitter": {"type": "ColorJitter", "kwargs": {"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08}}}'
```

## Extending it

LeRobot imports every installed distribution whose name starts with `lerobot_policy_` and
finds the rest by name. To add a policy type `my_pi05`:

| File | Must define |
|---|---|
| `configuration_my_pi05.py` | `@PreTrainedConfig.register_subclass("my_pi05") class MyPi05Config(PI05Config)`; import it in `__init__.py` |
| `modeling_my_pi05.py` | `class MyPi05Policy(PI05Policy)` with `config_class` and `name` |
| `processor_my_pi05.py` | `make_my_pi05_pre_post_processors(config, dataset_stats)`; optionally `make_my_pi05_pre_post_processors_from_pretrained(...)` to change the processors of saved checkpoints |

Machines that load the checkpoint (evaluation, rollout, policy server) need the plugin too.

`python scripts/verify_policy_plugin.py` checks the discovery and runs a two-step
`lerobot-train` offline. `pytest tests/test_groot_preprocessing.py` covers the options.
