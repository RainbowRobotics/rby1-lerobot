"""Random-weight GR00T N1.7 / pi0.5 checkpoints and a dataset, built without downloads.

The checkpoints have the file layout and architecture of the public ones, so the real
lerobot code loads them. ``size="full"`` keeps the public model dimensions (use it to
measure latency); ``"tiny"`` is for tests. Outputs of random weights are meaningless.

    python tests/synthetic_vla.py groot /tmp/groot-full --size full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

# processor_kwargs of nvidia/GR00T-N1.7-3B (revision 373d34e), without its modality configs.
BASE_PROCESSOR_KWARGS = {
    "use_percentiles": True,
    "image_crop_size": [230, 230],
    "image_target_size": [256, 256],
    "formalize_language": True,
    "color_jitter_params": {"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08},
    "letter_box_transform": False,
    "state_dropout_prob": 0.2,
    "use_albumentations": True,
    "shortest_image_edge": 256,
    "crop_fraction": 0.95,
    "max_action_horizon": 40,
    "use_relative_action": True,
    "modality_configs": {},
}

_TOKENS = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
           "<|image_pad|>", "<|video_pad|>"]
_CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }} {% for c in m['content'] %}"
    "{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ c['text'] }}{% endif %}{% endfor %}<|im_end|>{% endfor %}"
)


def write_vlm(path: Path) -> Path:
    """Write a tiny Qwen3-VL config together with its tokenizer and image processor."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLConfig

    words = ["user", "pick", "up", "the", "red", "box"]
    vocab = {token: i for i, token in enumerate(_TOKENS + words)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>", additional_special_tokens=_TOKENS[2:],
        chat_template=_CHAT_TEMPLATE,
    )
    tokenizer.save_pretrained(path)
    size = {"shortest_edge": 32 * 32, "longest_edge": 4096 * 4096}
    half = [0.5, 0.5, 0.5]
    Qwen2VLImageProcessor(patch_size=16, size=size, image_mean=half, image_std=half).save_pretrained(path)
    (path / "video_preprocessor_config.json").write_text(json.dumps(
        {"video_processor_type": "Qwen3VLVideoProcessor", "patch_size": 16, "size": size}))

    config = Qwen3VLConfig(
        image_token_id=vocab["<|image_pad|>"], video_token_id=vocab["<|video_pad|>"],
        vision_start_token_id=vocab["<|vision_start|>"], vision_end_token_id=vocab["<|vision_end|>"],
        tie_word_embeddings=True,
        text_config={
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32, "rope_theta": 5000000,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [6, 5, 5], "rope_type": "default"},
            "tie_word_embeddings": True,
        },
        vision_config={
            "depth": 2, "deepstack_visual_indexes": [0], "hidden_size": 32, "intermediate_size": 64,
            "num_heads": 2, "num_position_embeddings": 2304, "out_hidden_size": 64, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2,
        },
    )
    config.save_pretrained(path)
    return path


def write_groot(path: Path, size: str = "tiny", **processor_kwargs) -> Path:
    """Write a raw GR00T N1.7 checkpoint; ``processor_kwargs`` override its processor_config."""
    from lerobot.policies.groot.groot_n1_7 import GR00TN17, GR00TN17Config

    path.mkdir(parents=True, exist_ok=True)
    if size == "full":
        config = GR00TN17Config(load_bf16=True)
    else:
        attention = {"num_attention_heads": 2, "positional_embeddings": None, "final_dropout": True}
        config = GR00TN17Config(
            model_name=str(write_vlm(path / "vlm")), backbone_embedding_dim=64, hidden_size=32,
            input_embedding_dim=48, select_layer=2, max_num_embodiments=16,
            diffusion_model_cfg={**attention, "num_layers": 4, "attention_head_dim": 24, "output_dim": 32,
                                 "norm_type": "ada_norm", "dropout": 0.0, "interleave_self_attention": True},
            vl_self_attention_cfg={**attention, "num_layers": 1, "attention_head_dim": 32, "dropout": 0.0},
        )
    torch.manual_seed(0)
    model = GR00TN17(config, load_backbone_weights=False).to(torch.bfloat16)
    # lerobot takes a directory with one model.safetensors for a fine-tuned LeRobot checkpoint;
    # the public GR00T checkpoint is sharded.
    model.save_pretrained(path, max_shard_size="5GB" if size == "full" else "200KB")
    (path / "processor_config.json").write_text(json.dumps(
        {"processor_class": "Gr00tN1d7Processor",
         "processor_kwargs": {**BASE_PROCESSOR_KWARGS, **processor_kwargs}}))
    (path / "statistics.json").write_text("{}")
    (path / "embodiment_id.json").write_text(json.dumps({"new_embodiment": 10}))
    return path


def write_pi05(path: Path) -> Path:
    """Write a full-size pi0.5 checkpoint (lerobot has no smaller vision tower to configure)."""
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    config = PI05Config(
        device="cpu", dtype=torch.bfloat16,
        input_features={
            **{f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for c in cameras},
            "observation.state": PolicyFeature(FeatureType.STATE, (32,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (32,))},
    )
    torch.manual_seed(0)
    PI05Policy(config).save_pretrained(path)
    return path


def write_dataset(root: Path, cameras: dict[str, tuple[int, int]], frames: int = 60) -> str:
    """Write a one-episode image dataset; ``cameras`` maps a name to (height, width)."""
    from lerobot.datasets import LeRobotDataset

    joints = [f"right_arm_{i}.pos" for i in range(7)]
    vector = {"dtype": "float32", "shape": (len(joints),), "names": joints}
    dataset = LeRobotDataset.create(
        "local/synthetic", fps=30, root=root, use_videos=False,
        features={
            "observation.state": vector, "action": vector,
            **{f"observation.images.{name}": {"dtype": "image", "shape": (*hw, 3),
                                              "names": ["height", "width", "channels"]}
               for name, hw in cameras.items()},
        },
    )
    rng = np.random.default_rng(0)
    for _ in range(frames):
        images = {}
        for name, (height, width) in cameras.items():
            # Smooth colour gradient: crops, padding and jitter all change it measurably.
            y, x = np.mgrid[0:height, 0:width]
            images[f"observation.images.{name}"] = np.stack(
                [40 + 170 * x // width, 40 + 170 * y // height, np.full_like(x, 120)], -1).astype(np.uint8)
        dataset.add_frame({"observation.state": rng.random(7, np.float32), "action": rng.random(7, np.float32),
                           "task": "pick up the red box", **images})
    dataset.save_episode()
    dataset.finalize()
    return dataset.repo_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", choices=["groot", "pi05"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--size", choices=["tiny", "full"], default="tiny", help="groot only; pi05 is full size")
    args = parser.parse_args()
    print(write_groot(args.path, args.size) if args.policy == "groot" else write_pi05(args.path))
