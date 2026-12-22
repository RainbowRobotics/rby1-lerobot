"""PoC: run a LeRobot GR00T N1.7 or pi0.5 checkpoint with TensorRT engines.

    python scripts/export_trt_poc.py --check-env
    python scripts/export_trt_poc.py --checkpoint <groot or pi05 checkpoint>

The policy is loaded with lerobot and keeps running through ``predict_action_chunk``.
Its heavy parts (stages) are replaced one by one by TensorRT engines:

    groot: vision, llm, vl_attention, dit      pi05: vision, llm, denoise

Both runs get the same inputs and noise, so the report compares the eager and the
TensorRT action chunk directly. Input shapes (cameras, prompt length, batch 1) are fixed in the
engines. Built engines are kept in ``--engine-cache`` and loaded the next time; other weights,
shapes, options, versions or another GPU build new ones. The inputs are synthetic unless ``--batch`` gives a preprocessed batch
(``torch.save(preprocessor(sample), path)``).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import operator
import statistics
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

PACKAGES = {  # import name -> distributions that provide it
    "torch": ("torch",),
    "torch_tensorrt": ("torch-tensorrt",),
    "tensorrt": ("tensorrt", "tensorrt-cu13", "tensorrt-cu12"),
    "executorch": ("executorch",),
    "onnxruntime": ("onnxruntime-gpu", "onnxruntime"),
    "onnx": ("onnx",),
    "onnxscript": ("onnxscript",),
}


# --- Environment -------------------------------------------------------------------------


def check_env() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for module, distributions in PACKAGES.items():
        versions[module] = None
        if importlib.util.find_spec(module) is None:
            continue
        for distribution in distributions:
            with contextlib.suppress(importlib.metadata.PackageNotFoundError):
                versions[module] = importlib.metadata.version(distribution)
                break
        else:
            versions[module] = "unknown version"
    return versions


def pick_backend(versions: dict[str, str | None]) -> str:
    if versions["torch_tensorrt"]:
        return "dynamo"
    if versions["onnxruntime"] and versions["onnx"] and versions["onnxscript"]:
        import onnxruntime

        if "TensorrtExecutionProvider" in onnxruntime.get_available_providers():
            return "onnx"
    raise SystemExit("No TensorRT path: install torch-tensorrt, or onnxruntime-gpu with onnx and onnxscript.")


# --- Stages: tensor-only modules that can be exported ------------------------------------


@dataclass
class Stage:
    """One exportable part of a policy and how to put its replacement back."""

    name: str
    module: nn.Module
    install: Callable[[Callable], None]  # install(run): route the policy's calls to run(*tensors)
    weights: list[nn.Module]  # eager modules that are unused once the engine runs


class Autocast(nn.Module):
    """Run a module under the BF16 autocast its policy uses, so the export contains the same casts."""

    def __init__(self, module: nn.Module, enabled: bool):
        super().__init__()
        self.module = module
        self.enabled = enabled

    def forward(self, *inputs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.enabled):
            return self.module(*inputs)


class GrootVision(nn.Module):
    """Qwen3-VL vision tower for one fixed set of image sizes."""

    def __init__(self, visual: nn.Module, grid: torch.Tensor):
        from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen

        super().__init__()
        self.visual = visual
        merge = visual.config.spatial_merge_size
        indices, weights = qwen.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=visual.num_grid_per_side, mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners, spatial_merge_size=merge)
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("interpolation", weights, persistent=False)
        self.register_buffer("positions", qwen.get_vision_position_ids(grid, merge), persistent=False)
        # A numpy array keeps the per-image split sizes Python constants during export.
        self.cu_seqlens = qwen.get_vision_attention_seqlens(grid, visual.config)[0].cpu().numpy()

    def forward(self, pixel_values):
        output = self.visual(
            pixel_values, grid_thw=None, interp_indices=self.indices, interp_weights=self.interpolation,
            position_ids=self.positions, cu_seqlens=self.cu_seqlens, return_dict=True)
        return (output.pooler_output, *output.deepstack_features)


class GrootLLM(nn.Module):
    """Qwen3 decoder layers without the final norm, which is what the action head reads."""

    def __init__(self, language_model: nn.Module):
        super().__init__()
        self.language_model = language_model

    def forward(self, embeds, attention_mask, position_ids, *deepstack):
        model = self.language_model
        norm = model.norm
        model.norm = nn.Identity()
        # The original adds the image features by boolean indexing (dynamic shapes);
        # here they arrive already scattered over the sequence.
        model._deepstack_process = lambda hidden, _mask, dense: hidden + dense  # noqa: SLF001
        try:
            return model(
                inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids,
                use_cache=False, visual_pos_masks=None, deepstack_visual_embeds=list(deepstack),
            ).last_hidden_state
        finally:
            model.norm = norm
            del model._deepstack_process


class GrootDiT(nn.Module):
    def __init__(self, dit: nn.Module):
        super().__init__()
        self.dit = dit

    def forward(self, hidden_states, encoder_hidden_states, timestep, image_mask, backbone_attention_mask):
        return self.dit(
            hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, timestep=timestep,
            image_mask=image_mask, backbone_attention_mask=backbone_attention_mask)


class _Call(nn.Module):
    """A plain function where the policy expects a submodule."""

    def __init__(self, function: Callable):
        super().__init__()
        self.function = function

    def forward(self, *args, **kwargs):
        return self.function(*args, **kwargs)


def groot_stages(policy: nn.Module, batch: dict[str, Any]) -> list[Stage]:
    backbone, head = policy._groot_model.backbone, policy._groot_model.action_head
    qwen = backbone.model.model
    vision = GrootVision(qwen.visual, batch["image_grid_thw"])
    llm = GrootLLM(qwen.language_model)
    calls: dict[str, Callable] = {"vision": vision, "llm": llm}

    def backbone_features(model_input: dict[str, torch.Tensor]) -> torch.Tensor:
        embeds = qwen.get_input_embeddings()(model_input["input_ids"])
        mask = (model_input["input_ids"] == backbone.model.config.image_token_id)[..., None]
        pooled, *deepstack = calls["vision"](model_input["pixel_values"].to(embeds.dtype))
        dense = [torch.zeros_like(embeds).masked_scatter(mask, f.to(embeds.dtype)) for f in deepstack]
        embeds = embeds.masked_scatter(mask, pooled.to(embeds.dtype))
        return calls["llm"](embeds, model_input["attention_mask"], model_input["position_ids"], *dense)

    def install_backbone(name: str) -> Callable[[Callable], None]:
        def install(run: Callable) -> None:
            calls[name] = run
            backbone._last_decoder_layer_output = backbone_features

        return install

    def install_dit(run: Callable) -> None:
        head.model = _Call(lambda hidden_states, encoder_hidden_states, timestep, image_mask,
                           backbone_attention_mask: run(hidden_states, encoder_hidden_states, timestep,
                                                        image_mask, backbone_attention_mask))

    def install_vl_attention(run: Callable) -> None:
        head.vl_self_attention = _Call(run)

    stages = [
        Stage("vision", vision, install_backbone("vision"), [qwen.visual]),
        Stage("llm", llm, install_backbone("llm"), [qwen.language_model.layers]),
        Stage("dit", GrootDiT(head.model), install_dit, [head.model]),
    ]
    if any(True for _ in head.vl_self_attention.parameters()):
        stages.insert(2, Stage("vl_attention", head.vl_self_attention, install_vl_attention,
                               [head.vl_self_attention]))
    for stage in stages:  # GrootPolicy.predict_action_chunk runs everything under autocast
        stage.module = Autocast(stage.module, policy.config.use_bf16)
    return stages


class Pi05Vision(nn.Module):
    def __init__(self, paligemma: nn.Module):
        super().__init__()
        self.paligemma = paligemma

    def forward(self, image):
        return self.paligemma.model.get_image_features(image).pooler_output


class Pi05LLM(nn.Module):
    """Prefix pass; returns the key/value cache as two stacked tensors."""

    def __init__(self, language_model: nn.Module):
        super().__init__()
        self.language_model = language_model

    def forward(self, embeds, attention_mask, position_ids):
        cache = self.language_model(
            inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=None, use_cache=True, adarms_cond=None).past_key_values
        return stack_cache(cache)


class Pi05Denoise(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        # The bound method: installing the engine replaces the instance attribute.
        self.denoise_step = model.denoise_step

    def forward(self, prefix_pad_masks, keys, values, x_t, timestep):
        return self.denoise_step(prefix_pad_masks, unstack_cache(keys, values), x_t, timestep)


def stack_cache(cache) -> tuple[torch.Tensor, torch.Tensor]:
    layers = [(layer[0], layer[1]) for layer in cache]
    return torch.stack([k for k, _ in layers]), torch.stack([v for _, v in layers])


def unstack_cache(keys: torch.Tensor, values: torch.Tensor):
    from transformers.cache_utils import DynamicCache

    return DynamicCache(tuple((k, v, None) for k, v in zip(keys.unbind(0), values.unbind(0), strict=True)))


def pi05_stages(policy: nn.Module, batch: dict[str, Any]) -> list[Stage]:
    model = policy.model
    joint = model.paligemma_with_expert
    language_model = joint.paligemma.model.language_model
    # sample_actions sets these before every pass; the export must see the same setting.
    language_model.config._attn_implementation = "eager"  # noqa: SLF001
    joint.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

    def install_vision(run: Callable) -> None:
        joint.embed_image = lambda image, **_: run(image)

    def install_llm(run: Callable) -> None:
        eager_forward = joint.forward

        def forward(attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                    use_cache=None, adarms_cond=None, **kwargs):
            if inputs_embeds[1] is not None:  # the denoising pass, when that stage stays eager
                return eager_forward(attention_mask, position_ids, past_key_values, inputs_embeds, use_cache,
                                     adarms_cond, **kwargs)
            return [None, None], unstack_cache(*run(inputs_embeds[0], attention_mask, position_ids))

        joint.forward = forward

    def install_denoise(run: Callable) -> None:
        model.denoise_step = lambda prefix_pad_masks, past_key_values, x_t, timestep: run(
            prefix_pad_masks, *stack_cache(past_key_values), x_t, timestep)

    return [
        Stage("vision", Autocast(Pi05Vision(joint.paligemma), joint.precision == torch.bfloat16), install_vision,
              [joint.paligemma.model.vision_tower, joint.paligemma.model.multi_modal_projector]),
        Stage("llm", Pi05LLM(language_model), install_llm, [language_model.layers]),
        Stage("denoise", Pi05Denoise(model), install_denoise, [joint.gemma_expert.model]),
    ]


# --- Backends ----------------------------------------------------------------------------


def drop_empty_cat_inputs(program: torch.export.ExportedProgram) -> None:
    """Remove empty tensors from ``cat``.

    A new transformers KV cache starts as ``cat([tensor([]), key])``. Torch-TensorRT has no converter
    for that, and each one would split the graph; without the empty input the result is the same.
    """
    for node in program.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.aten.cat.default:
            kept = [n for n in node.args[0] if tuple(n.meta["val"].shape) != (0,)]
            if kept and len(kept) < len(node.args[0]):
                node.args = (kept, *node.args[1:])
    program.graph_module.recompile()


def engine_key(stage: Stage, inputs: tuple[torch.Tensor, ...], args: argparse.Namespace) -> str:
    """Hash of everything an engine depends on: weights, shapes, options, code, versions and the GPU."""
    digest = hashlib.sha256()
    for part in (Autocast, GrootVision, GrootLLM, GrootDiT, Pi05Vision, Pi05LLM, Pi05Denoise, stack_cache,
                 unstack_cache, drop_empty_cat_inputs, build_dynamo):
        digest.update(inspect.getsource(part).encode())
    versions = {name: check_env()[name] for name in ("torch", "torch_tensorrt", "tensorrt")}
    versions |= {name: importlib.metadata.version(name) for name in ("lerobot", "transformers")}
    vision = getattr(stage.module, "module", None)
    digest.update(json.dumps({
        "stage": stage.name, "versions": versions, "gpu": torch.cuda.get_device_name(),
        "compute": torch.cuda.get_device_capability(), "autocast": getattr(stage.module, "enabled", None),
        "options": [args.min_block_size, args.optimization_level, args.fp32_acc],
        "inputs": [(list(t.shape), str(t.dtype)) for t in inputs],
        "image_splits": vision.cu_seqlens.tolist() if isinstance(vision, GrootVision) else None,
    }, sort_keys=True).encode())
    for name, tensor in (*stage.module.named_parameters(), *stage.module.named_buffers()):
        digest.update(f"{name} {tensor.dtype} {list(tensor.shape)}".encode())
        digest.update(tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()[:32]


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock, so that two processes do not build the same engine at the same time."""
    with path.open("w") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for another process that builds {path.stem}", flush=True)
            fcntl.flock(file, fcntl.LOCK_EX)
        yield


def save_engine(compiled: nn.Module, inputs: tuple[torch.Tensor, ...], path: Path) -> bool:
    """Write a stage that became one engine: a JSON header line, then the engine as TensorRT serialized it.

    ``torch_tensorrt.save`` stores the engine as base64 text inside a pickle, which takes several
    times as long and needs several copies of the weights in host memory.
    """
    nodes = {op: [n for n in compiled.graph.nodes if n.op == op] for op in ("placeholder", "call_module", "output")}
    others = [n for n in compiled.graph.nodes if n.op == "call_function" and n.target is not operator.getitem]
    if len(nodes["call_module"]) != 1 or others or len(nodes["placeholder"]) != len(inputs):
        return False
    call = nodes["call_module"][0]
    engine = compiled.get_submodule(call.target)
    results: list[torch.fx.Node] = []
    torch.fx.node.map_arg(nodes["output"][0].args, results.append)
    picks = [0 if n is call else n.args[1] for n in results]
    count = len(engine.output_binding_names)
    if (any(n is not call and n.args[0] is not call for n in results) or (call in results and count != 1)
            or engine.requires_output_allocator or engine.aliased_io):
        return False
    header = {"name": engine.name, "size": len(engine.serialized_engine), "inputs": engine.input_binding_names,
              "outputs": engine.output_binding_names, "order": [nodes["placeholder"].index(n) for n in call.args],
              "picks": picks}
    partial = path.with_suffix(".partial")
    try:
        with partial.open("wb") as file:
            file.write(json.dumps(header).encode() + b"\n")
            file.write(engine.serialized_engine)
        partial.replace(path)  # atomic: a reader never sees a half-written file
    finally:
        partial.unlink(missing_ok=True)
    return True


def load_engine(path: Path) -> Callable:
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    with path.open("rb") as file:
        header = json.loads(file.readline())
        data = file.read()
    if len(data) != header["size"]:
        raise ValueError(f"{len(data)} bytes instead of {header['size']}")
    engine = TorchTensorRTModule(data, header["inputs"], header["outputs"], name=header["name"])
    engine.serialized_engine = None  # the runtime has its own copy

    def run(*tensors: torch.Tensor):
        outputs = engine(*(tensors[i] for i in header["order"]))
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        picked = tuple(outputs[i] for i in header["picks"])
        return picked if len(picked) > 1 else picked[0]

    return run


def cached_dynamo(stage: Stage, inputs: tuple[torch.Tensor, ...], args: argparse.Namespace) -> tuple[Callable, str]:
    """``build_dynamo``, but an engine that was built before is loaded from ``args.engine_cache``."""
    if args.engine_cache is None:
        return build_dynamo(stage, inputs, args)
    args.engine_cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.engine_cache / f"{stage.name}-{engine_key(stage, inputs, args)}.engine"
    with locked(path.with_suffix(".lock")):
        if path.exists():
            stage.module.to("cpu")  # room for the engine, which has its own copy of the weights
            torch.cuda.empty_cache()
            try:
                engine = load_engine(path)
                engine(*inputs)
                return engine, f"loaded {path.name}"
            except Exception as error:  # noqa: BLE001 - an unusable file: build the engine again
                print(f"cannot use {path}, building again: {type(error).__name__}: {error}"[:300], flush=True)
            engine = None
            gc.collect()
            torch.cuda.empty_cache()
            stage.module.to("cuda")
        engine, detail = build_dynamo(stage, inputs, args)
        try:
            saved = save_engine(engine, inputs, path)
            detail += f", saved {path.stat().st_size / 1e9:.1f} GB" if saved else ", not saved (more than one engine)"
        except OSError as error:  # e.g. a full disk: the engine itself is fine
            detail += f", not saved ({error})"
        return engine, detail


def build_dynamo(stage: Stage, inputs: tuple[torch.Tensor, ...], args: argparse.Namespace) -> tuple[Callable, str]:
    """torch.export + torch_tensorrt.dynamo.compile."""
    import torch_tensorrt

    program = torch.export.export(stage.module, inputs, strict=False)
    drop_empty_cat_inputs(program)
    compiled = torch_tensorrt.dynamo.compile(
        program, arg_inputs=list(inputs), min_block_size=args.min_block_size, truncate_double=True,
        optimization_level=args.optimization_level, use_fp32_acc=args.fp32_acc,
        offload_module_to_cpu=True, immutable_weights=True)
    del program
    engines = [n for n, _ in compiled.named_children() if n.startswith("_run_on_acc")]
    in_torch = sum(node.op == "call_function" for name, child in compiled.named_children()
                   if name not in engines and isinstance(child, torch.fx.GraphModule) for node in child.graph.nodes)
    if not engines:
        raise RuntimeError("no operator was converted to TensorRT")
    return compiled, f"{len(engines)} engine(s), {in_torch} op(s) left in PyTorch"


def build_onnx(stage: Stage, inputs: tuple[torch.Tensor, ...], args: argparse.Namespace) -> tuple[Callable, str]:
    """torch.onnx export + ONNX Runtime's TensorRT execution provider."""
    import onnxruntime

    path = Path(args.workdir) / stage.name / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [f"in{i}" for i in range(len(inputs))]
    torch.onnx.export(stage.module, inputs, path, dynamo=True, external_data=True, input_names=names,
                      verbose=False)
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True  # for the first run only, to see which provider ran each node
    options.profile_file_prefix = str(path.parent / "profile")
    providers = [("TensorrtExecutionProvider", {"trt_fp16_enable": False}), "CUDAExecutionProvider"]
    session = onnxruntime.InferenceSession(path, options, providers=providers)
    active = session.get_providers()
    if active[0] != "TensorrtExecutionProvider":
        raise RuntimeError(f"ONNX Runtime did not load its TensorRT provider (active: {active})")
    used = [i.name for i in session.get_inputs()]

    def run(*tensors: torch.Tensor):
        binding = session.io_binding()
        for name, tensor in zip(names, tensors, strict=True):
            if name in used:  # inputs the graph does not need are dropped by the exporter
                binding.bind_ortvalue_input(name, onnxruntime.OrtValue.from_dlpack(
                    torch.utils.dlpack.to_dlpack(tensor.detach().contiguous())))
        for output in session.get_outputs():
            binding.bind_output(output.name, "cuda", 0)
        session.run_with_iobinding(binding)
        # OrtValue's public class has from_dlpack only; the native value has the export.
        outputs = tuple(torch.from_dlpack(v._get_c_value().to_dlpack()) for v in binding.get_outputs())  # noqa: SLF001
        return outputs if len(outputs) > 1 else outputs[0]

    run(*inputs)
    ran_on = Counter(event["args"]["provider"].removesuffix("ExecutionProvider")
                     for event in json.loads(Path(session.end_profiling()).read_text())
                     if event.get("args", {}).get("provider"))
    if not ran_on["Tensorrt"]:
        raise RuntimeError(f"no node ran on the TensorRT provider ({dict(ran_on)})")
    return run, "nodes run per provider: " + ", ".join(f"{name} {count}" for name, count in ran_on.items())


BACKENDS = {"dynamo": cached_dynamo, "onnx": build_onnx}
DEFAULT_CACHE = Path("~/.cache/rby1-lerobot/tensorrt").expanduser()


def add_engine_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stages", nargs="+", help="convert only these stages (default: all)")
    parser.add_argument("--min-block-size", type=int, default=5, help="dynamo: smallest subgraph to convert")
    parser.add_argument("--optimization-level", type=int, default=3, help="dynamo: TensorRT builder level, 0-5")
    parser.add_argument("--fp32-acc", action="store_true", help="dynamo: accumulate matmuls in FP32")
    parser.add_argument("--engine-cache", type=Path, default=DEFAULT_CACHE,
                        help="dynamo: keep built engines here and reuse them (default: %(default)s)")
    parser.add_argument("--no-engine-cache", dest="engine_cache", action="store_const", const=None,
                        help="dynamo: always build, save nothing")


# --- Policy, inputs, measurement ---------------------------------------------------------


def load_policy(checkpoint: str, dtype: torch.dtype, base_model: str | None = None) -> nn.Module:
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    from lerobot.policies import get_policy_class
    from lerobot.policies.groot.configuration_groot import (
        GROOT_N1_7,
        GrootConfig,
        infer_groot_model_version,
        is_raw_groot_n1_7_checkpoint,
    )
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()  # rby1_groot checkpoints
    raw_hub_groot = not Path(checkpoint).exists() and infer_groot_model_version(checkpoint) == GROOT_N1_7
    if raw_hub_groot or is_raw_groot_n1_7_checkpoint(checkpoint):
        config = GrootConfig(
            base_model_path=checkpoint, device="cuda", dtype=dtype,
            input_features={"observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 256, 256))},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (16,))})
    else:
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.device, config.dtype = "cuda", dtype
        if base_model:
            config.base_model_path = base_model
    if getattr(config, "compile_model", False):  # pi05: torch.compile would hide the stages
        config.compile_model = False
    if hasattr(config, "use_bf16"):  # groot: runs under BF16 autocast whatever the weights are
        config.use_bf16 = dtype == torch.bfloat16
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config)
    return policy.to("cuda").eval().requires_grad_(False)


def synthetic_batch(policy: nn.Module, cameras: int, prompt_tokens: int, seed: int = 0) -> dict[str, torch.Tensor]:
    from lerobot.policies.groot.modeling_groot import GrootPolicy

    generator = torch.Generator("cuda").manual_seed(seed)

    def tokens(vocab: int, count: int) -> torch.Tensor:
        return torch.randint(vocab // 2, (1, count), generator=generator, device="cuda")

    if isinstance(policy, GrootPolicy):
        qwen, config = policy._groot_model.backbone.model.config, policy._groot_model.config
        vision = qwen.vision_config
        side = 256 // vision.patch_size
        image = torch.full((1, side * side // vision.spatial_merge_size**2 + 2), qwen.image_token_id, device="cuda")
        image[0, 0], image[0, -1] = qwen.vision_start_token_id, qwen.vision_end_token_id
        # Text ids above the special tokens of the tiny test tokenizer.
        text = tokens(qwen.text_config.vocab_size, prompt_tokens).clamp(min=8)
        input_ids = torch.cat([image] * cameras + [text], dim=1)
        patch = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": torch.rand(cameras * side * side, patch, generator=generator, device="cuda") * 2 - 1,
            "image_grid_thw": torch.tensor([[1, side, side]] * cameras, device="cuda"),
            "state": torch.rand(1, 1, config.max_state_dim, generator=generator, device="cuda") * 2 - 1,
            "embodiment_id": torch.tensor([10], device="cuda"),
            "action_mask": torch.ones(1, config.action_horizon, device="cuda"),
        }

    length = policy.config.tokenizer_max_length
    mask = torch.arange(length, device="cuda")[None] < prompt_tokens
    return {
        **{key: torch.rand(1, *feature.shape, generator=generator, device="cuda")
           for key, feature in policy.config.image_features.items()},
        "observation.language.tokens": tokens(257152, length) * mask,
        "observation.language.attention_mask": mask,
    }


def noise_for(policy: nn.Module, seed: int = 1) -> torch.Tensor:
    model = getattr(policy, "_groot_model", None)
    shape = ((1, model.config.action_horizon, model.config.max_action_dim) if model is not None
             else (1, policy.config.chunk_size, policy.config.max_action_dim))
    return torch.randn(shape, generator=torch.Generator("cuda").manual_seed(seed), device="cuda")


def measure(policy: nn.Module, batch: dict, noise: torch.Tensor, args: argparse.Namespace) -> tuple[dict, torch.Tensor]:
    times = []
    for i in range(args.warmup + args.iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        action = policy.predict_action_chunk(dict(batch), noise=noise)
        torch.cuda.synchronize()
        if i >= args.warmup:
            times.append((time.perf_counter() - start) * 1e3)
    mean = statistics.fmean(times)
    return {"mean_ms": mean, "p50_ms": statistics.median(times), "p95_ms": float(np.percentile(times, 95)),
            "hz": 1e3 / mean}, action.float()


def record_inputs(stages: list[Stage], policy: nn.Module, batch: dict, noise: torch.Tensor) -> dict[str, dict]:
    """Install the stages' own eager modules and keep the first inputs, outputs and time of each."""
    records: dict[str, dict] = {}

    def recorder(stage: Stage) -> Callable:
        def run(*tensors: torch.Tensor):
            output = stage.module(*tensors)
            if stage.name not in records:
                records[stage.name] = {"inputs": tuple(t.detach().clone() for t in tensors), "output": output}
            return output

        return run

    for stage in stages:
        stage.install(recorder(stage))
    records["_action"] = policy.predict_action_chunk(dict(batch), noise=noise).float()
    return records


def time_call(function: Callable, inputs: tuple[torch.Tensor, ...], args: argparse.Namespace) -> float:
    for _ in range(args.warmup):
        function(*inputs)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.iterations):
        function(*inputs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3 / args.iterations


def compare(reference: Any, output: Any) -> dict[str, float]:
    def flat(value: Any) -> torch.Tensor:
        value = value if isinstance(value, (tuple, list)) else (value,)
        return torch.cat([v.detach().float().flatten().cpu() for v in value]).double()

    a, b = flat(reference), flat(output)
    return {"cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
            "max_abs_diff": float((a - b).abs().max()), "reference_abs_max": float(a.abs().max())}


def free(modules: list[nn.Module]) -> None:
    """Drop weights the engines now hold; empty CUDA tensors keep ``policy.device`` valid."""
    for module in modules:
        for tensor in (*module.parameters(), *module.buffers()):
            tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
    gc.collect()
    torch.cuda.empty_cache()


def convert_stages(policy: nn.Module, stages: list[Stage], records: dict[str, dict], args: argparse.Namespace,
                   backend: str) -> dict[str, dict]:
    """Replace the policy's stages by engines, in place. A stage that fails stays eager and is reported."""
    report: dict[str, dict] = {}
    for stage in stages:
        if args.stages and stage.name not in args.stages:
            report[stage.name] = {"status": "eager (not selected)"}
            continue
        inputs, reference = records[stage.name]["inputs"], records[stage.name]["output"]
        eager_ms = time_call(stage.module, inputs, args)
        start = time.perf_counter()
        try:
            engine, detail = BACKENDS[backend](stage, inputs, args)
            engine_ms = time_call(engine, inputs, args)
            output = engine(*inputs)
        except Exception as error:  # noqa: BLE001 - a stage that fails stays eager and is reported
            logging.debug("stage %s failed", stage.name, exc_info=True)
            message = (str(error).strip().splitlines() or [""])[0][:200]
            report[stage.name] = {"status": f"eager (failed: {type(error).__name__}: {message})",
                                  "eager_ms": eager_ms}
        else:
            stage.install(engine)
            free(stage.weights)
            report[stage.name] = {
                "status": "tensorrt", "detail": detail, "build_s": time.perf_counter() - start,
                "eager_ms": eager_ms, "trt_ms": engine_ms, **compare(reference, output)}
        policy.to("cuda")  # the build moves the stage's weights to the CPU, shared embeddings included
        print(f"stage {stage.name}: {report[stage.name]}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    return report


@torch.no_grad()
def run(args: argparse.Namespace, backend: str) -> dict:
    from lerobot.policies.groot.modeling_groot import GrootPolicy
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    policy = load_policy(args.checkpoint, getattr(torch, args.dtype), args.base_model)
    if not isinstance(policy, (GrootPolicy, PI05Policy)):
        raise SystemExit(f"Unsupported policy type {policy.config.type!r}: expected groot or pi05.")
    if args.batch:
        loaded = torch.load(args.batch, weights_only=True)
        batches = [{k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in item.items()}
                   for item in (loaded if isinstance(loaded, list) else [loaded])]
        batch = batches[0]
    else:
        batch = synthetic_batch(policy, args.cameras, args.prompt_tokens)
    noise = noise_for(policy)

    report: dict[str, Any] = {"checkpoint": args.checkpoint, "policy": policy.config.type, "backend": backend,
                              "dtype": args.dtype, "gpu": torch.cuda.get_device_name(), "stages": {}}
    report["eager"], eager_action = measure(policy, batch, noise, args)
    print(f"eager PyTorch: {report['eager']['mean_ms']:.1f} ms", flush=True)

    # More inputs for the error only: one input and one noise sample say little about the worst case.
    samples = []
    count = len(batches) if args.batch and len(batches) > 1 else args.error_samples
    for seed in range(100, 100 + count):
        sample = (batches[(seed - 100) % len(batches)] if args.batch
                  else synthetic_batch(policy, args.cameras, args.prompt_tokens, seed))
        sample_noise = noise_for(policy, seed)
        samples.append((sample, sample_noise, policy.predict_action_chunk(dict(sample), noise=sample_noise).float()))

    stages = (groot_stages if isinstance(policy, GrootPolicy) else pi05_stages)(policy, batch)
    records = record_inputs(stages, policy, batch, noise)
    # The stage split itself must not change the result; otherwise the engines are not to blame.
    report["split_check"] = compare(eager_action, records["_action"])

    report["stages"] = convert_stages(policy, stages, records, args, backend)

    report["tensorrt"], trt_action = measure(policy, batch, noise, args)
    report["tensorrt"]["stages"] = [n for n, s in report["stages"].items() if s["status"] == "tensorrt"]
    report["action_error"] = compare(eager_action, trt_action)
    # The action is the noise plus what the model adds. Weights that predict little leave mostly
    # noise, which matches by construction, so compare the model's own contribution as well.
    start_noise = noise[:, : eager_action.shape[1], : eager_action.shape[2]]
    report["displacement_error"] = compare(eager_action - start_noise, trt_action - start_noise)
    errors, trt_actions = [], []
    for sample, sample_noise, expected in samples:
        start_noise = sample_noise[:, : expected.shape[1], : expected.shape[2]]
        action = policy.predict_action_chunk(dict(sample), noise=sample_noise).float()
        trt_actions.append(action.cpu())
        errors.append({**compare(expected, action),
                       "displacement_cosine": compare(expected - start_noise, action - start_noise)["cosine"]})
    if args.save_actions:
        torch.save({"eager": [expected.cpu() for *_, expected in samples], "tensorrt": trt_actions}, args.save_actions)
    if errors:
        report["worst_of_samples"] = {
            "samples": len(errors), "cosine": min(e["cosine"] for e in errors),
            "displacement_cosine": min(e["displacement_cosine"] for e in errors),
            "max_abs_diff": max(e["max_abs_diff"] for e in errors)}
    report["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return report


def print_report(report: dict) -> None:
    eager, trt, error = report["eager"], report["tensorrt"], report["action_error"]
    print(f"\n{report['policy']}  {report['backend']}  {report['dtype']}  {report['gpu']}")
    print(f"{'':14}{'mean ms':>9}{'p50 ms':>9}{'p95 ms':>9}{'Hz':>8}")
    for name, row in (("eager", eager), ("tensorrt", trt)) if trt["stages"] else (("eager", eager),):
        print(f"{name:14}{row['mean_ms']:9.1f}{row['p50_ms']:9.1f}{row['p95_ms']:9.1f}{row['hz']:8.1f}")
    if trt["stages"]:
        print(f"speed-up {eager['mean_ms'] / trt['mean_ms']:.2f}x with stages {', '.join(trt['stages'])}")
        print(f"action chunk: cosine {error['cosine']:.6f}, max abs diff {error['max_abs_diff']:.4g} "
              f"(largest eager value {error['reference_abs_max']:.4g})")
        print(f"action - noise: cosine {report['displacement_error']['cosine']:.6f}")
        if worst := report.get("worst_of_samples"):
            print(f"worst of {worst['samples']} other inputs: cosine {worst['cosine']:.6f}, "
                  f"action - noise {worst['displacement_cosine']:.6f}, max abs diff {worst['max_abs_diff']:.4g}")
        print()
    else:
        print("No stage was converted to TensorRT.\n")
    print(f"{'stage':14}{'eager ms':>9}{'trt ms':>9}{'cosine':>10}{'max diff':>10}{'build s':>9}  detail")
    for name, s in report["stages"].items():
        if s["status"] == "tensorrt":
            print(f"{name:14}{s['eager_ms']:9.2f}{s['trt_ms']:9.2f}{s['cosine']:10.6f}{s['max_abs_diff']:10.3g}"
                  f"{s['build_s']:9.0f}  {s['detail']}")
        else:
            print(f"{name:14}{s.get('eager_ms', float('nan')):9.2f}  {s['status']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="local directory or Hub id of a groot or pi05 checkpoint")
    parser.add_argument("--base-model", help="groot: replaces the base_model_path saved in the checkpoint, "
                                             "which may be a path on the training machine")
    parser.add_argument("--check-env", action="store_true", help="print the installed packages and exit")
    parser.add_argument("--backend", choices=["auto", *BACKENDS], default="auto")
    add_engine_arguments(parser)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"],
                        help="default: bfloat16 with dynamo, float32 with onnx (ONNX Runtime rejects bfloat16)")
    parser.add_argument("--batch", help="preprocessed batch, or list of batches of equal shapes, saved with torch.save "
                             "(default: synthetic inputs)")
    parser.add_argument("--save-actions", help="write the eager and TensorRT actions of the error samples here")
    parser.add_argument("--cameras", type=int, default=2, help="synthetic groot batch: number of 256x256 images")
    parser.add_argument("--prompt-tokens", type=int, default=32, help="synthetic batch: prompt length")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--error-samples", type=int, default=8,
                        help="further inputs and noise samples to compare the action on")
    parser.add_argument("--json", type=Path, help="also write the report to this file")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    versions = check_env()
    print("  ".join(f"{name}={version or 'not installed'}" for name, version in versions.items()), flush=True)
    if args.check_env:
        return
    if not args.checkpoint:
        parser.error("--checkpoint is required")
    if not torch.cuda.is_available():
        raise SystemExit("TensorRT needs an NVIDIA GPU and torch.cuda is not available.")
    backend = pick_backend(versions) if args.backend == "auto" else args.backend
    args.dtype = args.dtype or ("float32" if backend == "onnx" else "bfloat16")
    with tempfile.TemporaryDirectory(prefix="trt-poc-") as workdir:
        args.workdir = workdir
        report = run(args, backend)
    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
    if not report["tensorrt"]["stages"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
