"""PoC: lerobot-policy-server with TensorRT engines for a groot, rby1_groot or pi05 checkpoint.

    python scripts/serve_tensorrt.py --config_path=server.yaml

Takes the arguments of ``lerobot-policy-server`` and the engine options of ``export_trt_poc.py``.
The engines are built, or loaded from ``--engine-cache``, during the server's warm-up, so the
server is ready only when every stage runs on TensorRT; otherwise it does not start.
"""

from __future__ import annotations

import argparse
import functools
import logging
import sys
import time
from typing import Any

import torch
from eval_trt_libero import pad_left
from export_trt_poc import (
    add_engine_arguments,
    compare,
    convert_stages,
    groot_stages,
    noise_for,
    pi05_stages,
    record_inputs,
)

logger = logging.getLogger("serve_tensorrt")


def use_engines(policy: torch.nn.Module, args: argparse.Namespace) -> None:
    """Build the engines on the first call of ``predict_action_chunk``, which is the server's warm-up."""
    predict = policy.predict_action_chunk
    groot = "groot" in policy.config.type
    length = None

    def build(batch: dict[str, Any]) -> None:
        start = time.perf_counter()
        # The server predicts in inference mode, whose tensors torch.export does not accept.
        with torch.inference_mode(False), torch.no_grad():
            policy.predict_action_chunk = predict
            batch = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            noise = noise_for(policy)
            stages = (groot_stages if groot else pi05_stages)(policy, batch)
            records = record_inputs(stages, policy, batch, noise)
            report = convert_stages(policy, stages, records, args, "dynamo")
            failed = {name: s["status"] for name, s in report.items() if s["status"] != "tensorrt"}
            if failed:
                raise RuntimeError(f"not every stage runs on TensorRT: {failed}")
            error = compare(records["_action"], predict(dict(batch), noise=noise).float())
            policy.predict_action_chunk = run
        logger.info("TensorRT engines ready in %.0f s (%d of %d from the cache), warm-up action cosine %.6f",
                    time.perf_counter() - start, sum(s["detail"].startswith("loaded") for s in report.values()),
                    len(report), error["cosine"])

    @functools.wraps(predict)
    def run(batch: dict[str, Any], **kwargs: Any) -> torch.Tensor:
        nonlocal length
        first = length is None
        if groot:  # pi0.5's tokenizer already pads
            if first:
                length = batch["input_ids"].shape[1] + args.task_tokens
            batch = pad_left(batch, length, args.pad_token)
        elif first:
            length = 0
        if first:
            build(batch)
        return predict(batch, **kwargs)

    policy.predict_action_chunk = run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--task-tokens", type=int, default=64,
                        help="groot: room for the task text in the fixed prompt length")
    parser.add_argument("--pad-token", type=int, default=151643, help="Qwen3-VL's <|endoftext|>")
    add_engine_arguments(parser)
    args, server_args = parser.parse_known_args()
    vars(args).update(iterations=10, warmup=3)
    if not torch.cuda.is_available():
        raise SystemExit("TensorRT needs an NVIDIA GPU and torch.cuda is not available.")

    from lerobot.remote_inference import deployment
    from lerobot.scripts import lerobot_policy_server

    get_policy_class = deployment.get_policy_class

    def engine_policy_class(name: str) -> Any:
        if name not in ("groot", "rby1_groot", "pi05"):
            raise ValueError(f"no TensorRT stages for policy type {name!r}")
        policy_class = get_policy_class(name)

        class Loader:
            @staticmethod
            def from_pretrained(path: Any, *, config: Any, **kwargs: Any) -> torch.nn.Module:
                config.dtype = torch.bfloat16
                if name == "pi05":
                    config.compile_model = False  # torch.compile would hide the stages
                else:
                    config.use_bf16 = True
                policy = policy_class.from_pretrained(path, config=config, **kwargs).requires_grad_(False)
                use_engines(policy, args)
                return policy

        return Loader

    load_deployment = deployment.load_deployment

    def load(cfg: Any) -> Any:
        if list(cfg.execution.supported_modes) != ["chunk"]:
            raise ValueError("TensorRT engines support execution.supported_modes: [chunk] only")
        return load_deployment(cfg)

    deployment.get_policy_class = engine_policy_class
    lerobot_policy_server.load_deployment = load
    sys.argv = [sys.argv[0], *server_args]
    lerobot_policy_server.main()


if __name__ == "__main__":
    main()
