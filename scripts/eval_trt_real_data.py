"""PoC: compare eager PyTorch and TensorRT on recorded frames of a LeRobot dataset.

    python scripts/eval_trt_real_data.py --checkpoint <fine-tuned groot or pi05> --dataset <root>
    python scripts/eval_trt_real_data.py --checkpoint ... --dataset ... --eager   # without TensorRT

The frames go through the checkpoint's own preprocessor, and the actions of
``export_trt_poc.py`` through its postprocessor, so all errors are in the dataset's
action units. The recorded action chunk is the reference for both backends (open loop:
the robot does not move). A checkpoint fitted on the same episodes scores better than it
would on new ones; the difference between the two backends is what this script is for.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


def read_v3(root: Path, picks: int, horizon: int) -> list[dict[str, Any]]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata("local/eval", root=root)
    episodes = [i for i in range(meta.total_episodes)
                if all((root / meta.get_video_file_path(i, key)).exists() for key in meta.video_keys)]
    episodes = [episodes[i] for i in np.linspace(0, len(episodes) - 1, picks).astype(int)]
    dataset = LeRobotDataset("local/eval", root=root, episodes=sorted(set(episodes)), video_backend="pyav",
                             delta_timestamps={"action": [i / meta.fps for i in range(horizon)]})
    index = np.asarray(dataset.hf_dataset["episode_index"])
    items = []
    for n, episode in enumerate(episodes):
        rows = np.flatnonzero(index == episode)
        # A different point of each episode, with a full action chunk after it.
        items.append(dataset[int(rows[int((len(rows) - horizon) * (n + 0.5) / picks)])])
    return items


def read_v2(root: Path, picks: int, horizon: int) -> list[dict[str, Any]]:
    """v2.1 datasets, which lerobot 0.7 only reads after a conversion."""
    import av
    import pyarrow.parquet as pq

    info = json.loads((root / "meta/info.json").read_text())
    tasks = {t["task_index"]: t["task"] for t in map(json.loads, (root / "meta/tasks.jsonl").open())}
    cameras = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    items = []
    for n, episode in enumerate(np.linspace(0, info["total_episodes"] - 1, picks).astype(int)):
        place = {"episode_chunk": episode // info["chunks_size"], "episode_index": episode}
        table = pq.read_table(root / info["data_path"].format(**place)).to_pydict()
        frame = int((len(table["action"]) - horizon) * (n + 0.5) / picks)
        item = {"observation.state": torch.tensor(table["observation.state"][frame], dtype=torch.float32),
                "action": torch.tensor(table["action"][frame:frame + horizon], dtype=torch.float32),
                "task": tasks[table["task_index"][frame]]}
        for camera in cameras:
            with av.open(root / info["video_path"].format(**place, video_key=camera)) as video:
                for i, image in enumerate(video.decode(video=0)):
                    if i == frame:
                        item[camera] = torch.from_numpy(image.to_ndarray(format="rgb24")).permute(2, 0, 1) / 255
                        break
        items.append(item)
    return items


def split(batch: dict[str, Any], count: int) -> list[dict[str, torch.Tensor]]:
    """One batch per sample. GR00T concatenates the image patches of all samples in dim 0."""
    tensors = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor) and k != "action"}
    return [{k: v[i * (len(v) // count): (i + 1) * (len(v) // count)].clone() for k, v in tensors.items()}
            for i in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="local dataset root (v2.1 or v3.0)")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--vlm-processor", default="Qwen/Qwen3-VL-2B-Instruct", help="groot: Qwen3-VL processor")
    parser.add_argument("--tokenizer", default="google/paligemma-3b-pt-224", help="pi05: tokenizer")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--eager", action="store_true", help="only compare PyTorch with the recorded actions")
    args, export_args = parser.parse_known_args()

    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.device = "cpu"
    groot = "groot" in config.type
    if groot:  # "libero" converts the gripper to the simulator's convention; keep the dataset's
        config.action_decode_transform = None
    overrides: dict[str, Any] = {"device_processor": {"device": "cpu"}}
    if groot:
        overrides["groot_n1_7_vlm_encode_v1"] = {"model_name": args.vlm_processor}
    else:
        overrides["tokenizer_processor"] = {"tokenizer_name": args.tokenizer}
    preprocess, postprocess = make_pre_post_processors(
        config, pretrained_path=str(args.checkpoint), preprocessor_overrides=overrides,
        postprocessor_overrides={"device_processor": {"device": "cpu"}})

    info = json.loads((args.dataset / "meta/info.json").read_text())
    read = read_v3 if info["codebase_version"].startswith("v3") else read_v2
    items = read(args.dataset, args.samples, config.chunk_size)
    recorded = torch.stack([item["action"] for item in items])
    keys = ["observation.state", *config.image_features]
    raw = {k: torch.stack([item[k] for item in items]) for k in keys if k in items[0]}
    raw["task"] = [item["task"] for item in items]
    batches = split(preprocess(raw), len(items))
    print(f"{len(items)} frames, {len(set(raw['task']))} task(s), e.g. {raw['task'][0]!r}", flush=True)

    names = info["features"]["action"].get("names")
    names = next(iter(names.values())) if isinstance(names, dict) else names
    if args.eager:
        from export_trt_poc import load_policy, noise_for

        policy = load_policy(str(args.checkpoint), torch.bfloat16)
        with torch.no_grad():
            chunks = [policy.predict_action_chunk({k: v.cuda() if torch.is_tensor(v) else v for k, v in b.items()},
                                                  noise=noise_for(policy, i)).float().cpu()
                      for i, b in enumerate(batches)]
        decoded = postprocess(torch.cat(chunks))
        steps = min(recorded.shape[1], decoded.shape[1])
        recorded = recorded[:, :steps]
        error = (decoded[:, :steps, :recorded.shape[2]].float() - recorded).abs().mean((0, 1)).tolist()
        still = (recorded[:, :1] - recorded).abs().mean((0, 1)).tolist()
        print(f"\nmean error in the dataset's action units, {len(items)} samples x {steps} steps")
        print(f"{'':18}{'model':>11}{'hold still':>12}")
        for i, (a, b) in enumerate(zip(error, still, strict=True)):
            print(f"{str(names[i]) if names else i:18}{a:11.5f}{b:12.5f}")
        if args.json:
            args.json.write_text(json.dumps({"action_names": names, "mae_model": error, "mae_hold_still": still}, indent=2))
        return

    with tempfile.TemporaryDirectory(prefix="trt-real-") as folder:
        torch.save(batches, f"{folder}/batches.pt")
        subprocess.run([sys.executable, Path(__file__).with_name("export_trt_poc.py"), "--checkpoint",
                        args.checkpoint, "--batch", f"{folder}/batches.pt", "--save-actions",
                        f"{folder}/actions.pt", "--json", f"{folder}/report.json", *export_args], check=True)
        actions = torch.load(f"{folder}/actions.pt", weights_only=True)
        report = json.loads(Path(f"{folder}/report.json").read_text())

    # The postprocessor still holds the states of these samples, for relative actions.
    decoded = {name: postprocess(torch.cat(chunks)) for name, chunks in actions.items()}
    steps = min(recorded.shape[1], decoded["eager"].shape[1])
    recorded = recorded[:, :steps]
    eager, trt = (decoded[name][:, :steps, :recorded.shape[2]].float() for name in ("eager", "tensorrt"))
    report["real_data"] = {
        "samples": len(items), "steps": steps, "action_names": names,
        "mae_eager_vs_recorded": (eager - recorded).abs().mean((0, 1)).tolist(),
        "mae_trt_vs_recorded": (trt - recorded).abs().mean((0, 1)).tolist(),
        "mae_trt_vs_eager": (trt - eager).abs().mean((0, 1)).tolist(),
        "max_trt_vs_eager": (trt - eager).abs().amax((0, 1)).tolist(),
        "mae_hold_still_vs_recorded": (recorded[:, :1] - recorded).abs().mean((0, 1)).tolist()}
    result = report["real_data"]
    print(f"\nin the dataset's action units, {len(items)} samples x {steps} steps")
    print(f"{'':18}{'eager-rec':>11}{'trt-rec':>11}{'trt-eager':>11}{'max t-e':>11}{'hold-rec':>11}")
    for i in range(recorded.shape[2]):
        print(f"{str(names[i]) if names else i:18}" + "".join(f"{result[k][i]:11.5f}" for k in (
            "mae_eager_vs_recorded", "mae_trt_vs_recorded", "mae_trt_vs_eager", "max_trt_vs_eager",
            "mae_hold_still_vs_recorded")))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
