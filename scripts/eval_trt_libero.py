"""PoC: success rate of a GR00T N1.7 or pi0.5 LIBERO checkpoint, eager or with TensorRT.

    pip install 'lerobot[libero]==0.7.1'
    MUJOCO_GL=egl python scripts/eval_trt_libero.py --checkpoint <dir> --engine eager --json eager.json
    MUJOCO_GL=egl python scripts/eval_trt_libero.py --checkpoint <dir> --engine tensorrt --json trt.json
    python scripts/eval_trt_libero.py --compare eager.json trt.json

The episodes run through lerobot-eval's own ``eval_policy``. Runs with the same --noise-seed
get the same initial states, noise and input padding, so episode i of one run pairs with
episode i of the other. Two eager runs with different noise seeds show how many episodes
change by chance. For ``lerobot/pi05_libero_finetuned_v044`` pass ``--action-steps 10``: the
checkpoint's own value replans only every 50 steps.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from eval_trt_real_data import split
from export_trt_poc import (
    add_engine_arguments,
    convert_stages,
    groot_stages,
    load_policy,
    noise_for,
    pi05_stages,
    record_inputs,
)


def camera_names(config: Any) -> dict[str, str]:
    """Simulator camera -> the checkpoint's name; the wrist camera is ``wrist_image`` or ``image2``."""
    names = {key.removeprefix("observation.images.") for key in config.image_features}
    wrist = names & {"wrist_image", "image2"}
    if "image" not in names or len(wrist) != 1:
        raise SystemExit(f"Not a LIBERO checkpoint with a front and a wrist camera: {sorted(names)}")
    return {"agentview_image": "image", "robot0_eye_in_hand_image": wrist.pop()}


def pad_left(batch: dict[str, Any], length: int, pad_token: int) -> dict[str, Any]:
    """Engines have a fixed prompt length, and the tasks' instructions do not."""
    shape = batch["input_ids"].shape
    missing = length - shape[1]
    if missing < 0:
        raise ValueError(f"the prompt has {shape[1]} tokens: raise --tokens")
    return {k: torch.nn.functional.pad(v, (missing, 0), value=pad_token if k == "input_ids" else 0)
            if isinstance(v, torch.Tensor) and v.shape == shape else v for k, v in batch.items()}


class BatchOne:
    """Predict each environment's action chunk on its own, with noise fixed by (seed, task, episode, chunk)."""

    def __init__(self, policy: torch.nn.Module, args: argparse.Namespace, prepare: Callable | None):
        self.policy, self.args, self.prepare, self.count = policy, args, prepare, args.envs
        self.predict, self.reset_policy = policy.predict_action_chunk, policy.reset
        self.task, self.rollout, self.chunk, self.times = 0, -1, 0, []
        policy.predict_action_chunk, policy.reset = self, self.reset

    def start_task(self, task: int) -> None:
        self.task, self.rollout = task, -1

    def reset(self) -> None:
        self.rollout, self.chunk = self.rollout + 1, 0
        self.reset_policy()

    def __call__(self, batch: dict[str, Any], **_: Any) -> torch.Tensor:
        count, actions = self.count, []
        for i, sample in enumerate(split(batch, count)):
            if "input_ids" in sample:  # pi0.5's tokenizer already pads
                sample = pad_left(sample, self.args.tokens, self.args.pad_token)
            seed = hash((self.args.noise_seed, self.task, self.rollout * count + i, self.chunk)) % 2**31
            noise = noise_for(self.policy, seed)
            if self.prepare is not None:  # build the engines on the first real observation
                self.prepare(self.predict, sample, noise)
                self.prepare = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            actions.append(self.predict(sample, noise=noise))
            torch.cuda.synchronize()
            self.times.append((time.perf_counter() - start) * 1e3)
        self.chunk += 1
        return torch.cat(actions)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from lerobot.configs import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_eval import eval_policy

    cameras = camera_names(PreTrainedConfig.from_pretrained(args.checkpoint))
    env_config = LiberoEnvConfig(task=args.suite, task_ids=args.tasks, camera_name_mapping=cameras,
                                 observation_height=256, observation_width=256)
    # Before CUDA starts: the workers are forked.
    envs = make_env(env_config, n_envs=args.envs, use_async_envs=args.envs > 1)[args.suite]

    policy = load_policy(args.checkpoint, torch.bfloat16, args.base_model)
    groot = "groot" in policy.config.type
    if args.action_steps:
        policy.config.n_action_steps = args.action_steps
        if groot:  # computed once, when the policy is created
            policy._action_queue_steps = policy._resolve_action_queue_steps()  # noqa: SLF001
        policy.reset()
    preprocess, postprocess = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint)
    env_preprocess, env_postprocess = make_env_pre_post_processors(env_config, policy.config)
    stages: dict[str, dict] = {}

    def build(predict: Callable, sample: dict[str, torch.Tensor], noise: torch.Tensor) -> None:
        with torch.inference_mode(False), torch.no_grad():
            sample, noise = {k: v.clone() for k, v in sample.items()}, noise.clone()
            policy.predict_action_chunk = predict
            modules = (groot_stages if groot else pi05_stages)(policy, sample)
            records = record_inputs(modules, policy, sample, noise)
            stages.update(convert_stages(policy, modules, records, args, "dynamo"))
            policy.predict_action_chunk = runner
        if any(s["status"] != "tensorrt" for s in stages.values()):
            raise SystemExit("Not every stage was converted; the comparison would mix backends.")

    runner = BatchOne(policy, args, build if args.engine == "tensorrt" else None)
    result: dict[str, Any] = {"engine": args.engine, "noise_seed": args.noise_seed, "suite": args.suite,
                              "checkpoint": args.checkpoint, "policy": policy.config.type,
                              "action_steps": policy._action_queue.maxlen, "episodes": {}}
    for task, env in envs.items():
        runner.start_task(task)
        with torch.no_grad():
            info = eval_policy(env, policy, env_preprocess, env_postprocess, preprocess, postprocess,
                               n_episodes=args.episodes, start_seed=args.env_seed)
        env.close()
        result["episodes"][str(task)] = [bool(e["success"]) for e in info["per_episode"]]
        done = [s for episodes in result["episodes"].values() for s in episodes]
        print(f"{args.engine} seed {args.noise_seed} task {task}: {sum(result['episodes'][str(task)])}/{args.episodes}, "
              f"total {sum(done)}/{len(done)}, {info['aggregated']['eval_s']:.0f} s", flush=True)
    result["stages"] = stages
    result["policy_ms"] = sorted(runner.times)[len(runner.times) // 2]
    result["policy_calls"] = len(runner.times)
    return result


def wilson(successes: int, count: int) -> tuple[float, float]:
    z, p = 1.96, successes / count
    middle, half = p + z * z / (2 * count), z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count))
    return (middle - half) / (1 + z * z / count) * 100, (middle + half) / (1 + z * z / count) * 100


def compare_runs(first: Path, second: Path) -> None:
    runs = [json.loads(path.read_text()) for path in (first, second)]
    for key in ("checkpoint", "suite", "action_steps"):
        if runs[0].get(key) != runs[1].get(key):
            raise SystemExit(f"The runs differ in {key}: {runs[0].get(key)} and {runs[1].get(key)}.")
    if runs[0]["episodes"].keys() != runs[1]["episodes"].keys():
        raise SystemExit("The runs cover different tasks.")
    pairs = []
    print(f"{'task':>5}" + "".join(f"{r['engine'] + '/' + str(r['noise_seed']):>14}" for r in runs))
    for task in runs[0]["episodes"]:
        a, b = (r["episodes"][task] for r in runs)
        pairs += zip(a, b, strict=True)
        print(f"{task:>5}{sum(a):>10}/{len(a)}{sum(b):>11}/{len(b)}")
    for i, r in enumerate(runs):
        won = sum(pair[i] for pair in pairs)
        low, high = wilson(won, len(pairs))
        print(f"{r['engine']}/{r['noise_seed']}: {won}/{len(pairs)} = {won / len(pairs):.1%} "
              f"(95% CI {low:.1f}-{high:.1f}%), median inference {r['policy_ms']:.1f} ms")
    only_a, only_b = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
    changed = only_a + only_b
    tail = sum(math.comb(changed, k) for k in range(min(only_a, only_b) + 1)) / 2**changed
    print(f"only the first succeeds: {only_a}, only the second: {only_b}, exact McNemar p = {min(1, 2 * tail):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", nargs=2, type=Path, metavar="JSON", help="compare two finished runs")
    parser.add_argument("--checkpoint", help="local directory of a fine-tuned groot or pi05 checkpoint")
    parser.add_argument("--base-model", help="groot: replaces the base_model_path saved in the checkpoint")
    parser.add_argument("--engine", choices=["eager", "tensorrt"], default="eager")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--tasks", type=int, nargs="+", help="task ids (default: all)")
    parser.add_argument("--episodes", type=int, default=20, help="per task")
    parser.add_argument("--envs", type=int, default=10, help="simulators running at the same time")
    parser.add_argument("--action-steps", type=int, help="steps to run before replanning (default: the checkpoint's)")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--env-seed", type=int, default=1000)
    parser.add_argument("--tokens", type=int, default=192, help="groot: prompt length the engines are built for")
    parser.add_argument("--pad-token", type=int, default=151643, help="Qwen3-VL's <|endoftext|>")
    parser.add_argument("--json", type=Path)
    add_engine_arguments(parser)
    args = parser.parse_args()
    if args.compare:
        return compare_runs(*args.compare)
    if not args.checkpoint:
        parser.error("--checkpoint is required")
    # What convert_stages reads from export_trt_poc.py's command line.
    vars(args).update(iterations=20, warmup=3)
    with tempfile.TemporaryDirectory(prefix="trt-poc-") as args.workdir:
        result = evaluate(args)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
