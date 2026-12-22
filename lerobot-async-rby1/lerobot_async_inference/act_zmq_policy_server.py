"""LeRobot ACT policy served over the same ZMQ protocol as openpi's zmq_policy_server.py.

Runs on the inference machine (GPU); ``rby1-zmq-rollout`` is its robot side. The file needs
lerobot, msgpack and pyzmq only, so it can be copied there without this repository.

Request  (msgpack): {"endpoint": "ping" | "reset" | "get_action", "data": {"observation": {...}}}
Response (msgpack): get_action -> {"actions": float32 ndarray (chunk_size, action_dim)}
Numpy arrays travel as {"__ndarray_class__": True, "as_npy": <np.save bytes>}, like openpi.

Observation keys (either naming works):
  state : "observation.state"        or "observation/state"         (>= state_dim values; extras are dropped)
  images: "observation.images.front" or "observation/front_image"   (H, W, 3) uint8, also left / right
  "prompt" / "task" is accepted and ignored (ACT is not language-conditioned).

Example:
  python act_zmq_policy_server.py --policy-path <hf_user>/<policy> --host 0.0.0.0 --port 5555
"""

import argparse
import io
import time
from typing import Any

import msgpack
import numpy as np
import torch
import torch.nn.functional as F
import zmq

import lerobot
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act import configuration_act, modeling_act
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

STATE_KEY = "observation.state"
IMAGE_PREFIX = "observation.images."


def _install_convnext_act_shim() -> None:
    """Let upstream ACT load checkpoints trained with a ConvNeXt-Tiny backbone.

    Mirrors the training-side patch (ACT backbone = convnext_tiny `features`, 768 channels).
    The checkpoint is loaded with strict key/shape matching, so any mismatch still fails loudly.
    """
    import torchvision
    from torch import nn
    from torchvision.models._utils import IntermediateLayerGetter

    if getattr(modeling_act.ACT, "_convnext_shim", False):
        return

    orig_post_init = configuration_act.ACTConfig.__post_init__
    orig_act_init = modeling_act.ACT.__init__

    def post_init(self):
        if self.vision_backbone != "convnext_tiny":
            return orig_post_init(self)
        self.vision_backbone = "resnet18"  # pass upstream's ResNet-only validation
        try:
            orig_post_init(self)
        finally:
            self.vision_backbone = "convnext_tiny"

    def act_init(self, config):
        if config.vision_backbone != "convnext_tiny" or not config.image_features:
            return orig_act_init(self, config)
        backbone, weights = config.vision_backbone, config.pretrained_backbone_weights
        config.vision_backbone, config.pretrained_backbone_weights = "resnet18", None
        try:
            orig_act_init(self, config)
        finally:
            config.vision_backbone, config.pretrained_backbone_weights = backbone, weights
        convnext = torchvision.models.convnext_tiny(weights=None)  # weights come from the checkpoint
        self.backbone = IntermediateLayerGetter(convnext, return_layers={"features": "feature_map"})
        self.encoder_img_feat_input_proj = nn.Conv2d(
            convnext.classifier[-1].in_features, config.dim_model, kernel_size=1
        )

    configuration_act.ACTConfig.__post_init__ = post_init
    modeling_act.ACT.__init__ = act_init
    modeling_act.ACT._convnext_shim = True


class MsgSerializer:
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data, default=MsgSerializer._encode, use_bin_type=True)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data, object_hook=MsgSerializer._decode, raw=False, strict_map_key=False)

    @staticmethod
    def _encode(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            buf = io.BytesIO()
            np.save(buf, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        raise TypeError(f"Non-serializable type: {type(obj)}")

    @staticmethod
    def _decode(obj: Any) -> Any:
        if isinstance(obj, dict) and "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj


class ACTPolicyRunner:
    def __init__(self, policy_path: str, device: str, resize_images: bool, action_horizon: int | None):
        _install_convnext_act_shim()
        cfg = PreTrainedConfig.from_pretrained(policy_path)
        cfg.device = device
        # strict=True: every checkpoint tensor must match the built model (catches backbone mismatches).
        self.policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg, strict=True)
        self.policy.to(device).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            cfg,
            pretrained_path=policy_path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.device = torch.device(device)
        self.resize_images = resize_images
        self.action_horizon = action_horizon

        self.state_dim = cfg.input_features[STATE_KEY].shape[0]
        # camera name -> (C, H, W)
        self.cameras = {
            key.removeprefix(IMAGE_PREFIX): tuple(ft.shape)
            for key, ft in cfg.input_features.items()
            if key.startswith(IMAGE_PREFIX)
        }
        self.action_dim = cfg.output_features["action"].shape[0]
        self.chunk_size = cfg.chunk_size

    def describe(self) -> str:
        cams = ", ".join(f"{name}(H={s[1]},W={s[2]})" for name, s in self.cameras.items())
        horizon = self.action_horizon or self.chunk_size
        return (
            f"  state_dim={self.state_dim}  action_dim={self.action_dim}  "
            f"chunk_size={self.chunk_size}  returned_horizon={horizon}\n  cameras: {cams}"
        )

    def _get(self, obs: dict, *keys: str) -> Any:
        for key in keys:
            if key in obs:
                return obs[key]
        raise KeyError(f"Observation is missing {keys[0]!r} (also accepted: {list(keys[1:])}); got {sorted(obs)}")

    def _image_tensor(self, name: str, image: Any) -> torch.Tensor:
        image = np.asarray(image)
        if image.ndim != 3:
            raise ValueError(f"Image {name!r} must be 3-D, got shape {image.shape}")
        if image.shape[0] == 3 and image.shape[-1] != 3:  # CHW -> HWC
            image = np.transpose(image, (1, 2, 0))
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
        tensor = tensor.float() / 255.0 if tensor.dtype == torch.uint8 else tensor.float()
        tensor = tensor.permute(2, 0, 1)  # (3, H, W) in [0, 1]

        _, exp_h, exp_w = self.cameras[name]
        if tensor.shape[1:] != (exp_h, exp_w):
            if not self.resize_images:
                raise ValueError(
                    f"Image {name!r} is {tuple(tensor.shape[1:])} (H, W) but the model was trained on "
                    f"({exp_h}, {exp_w}). Send the training resolution or start the server with --resize-images."
                )
            tensor = F.interpolate(tensor[None], size=(exp_h, exp_w), mode="bilinear", align_corners=False)[0]
        return tensor

    def build_batch(self, obs: dict) -> dict:
        state = np.asarray(self._get(obs, STATE_KEY, "observation/state"), dtype=np.float32).reshape(-1)
        if state.shape[0] < self.state_dim:
            raise ValueError(f"State needs {self.state_dim} values, got {state.shape[0]}")
        batch = {STATE_KEY: torch.from_numpy(state[: self.state_dim].copy())}
        for name in self.cameras:
            image = self._get(obs, IMAGE_PREFIX + name, f"observation/{name}_image")
            batch[IMAGE_PREFIX + name] = self._image_tensor(name, image)
        batch["task"] = obs.get("prompt", obs.get("task", ""))
        return batch

    @torch.inference_mode()
    def infer(self, obs: dict) -> dict:
        batch = self.preprocessor(self.build_batch(obs))
        actions = self.policy.predict_action_chunk(batch)  # (1, chunk, action_dim), normalized
        actions = self.postprocessor(actions)
        actions = actions[0].float().cpu().numpy().astype(np.float32)
        if self.action_horizon:
            actions = actions[: self.action_horizon]
        return {"actions": actions}

    def dummy_observation(self) -> dict:
        obs = {STATE_KEY: np.zeros(self.state_dim, dtype=np.float32)}
        for name, (_, h, w) in self.cameras.items():
            obs[IMAGE_PREFIX + name] = np.random.randint(256, size=(h, w, 3), dtype=np.uint8)
        return obs


class ZMQPolicyServer:
    def __init__(self, runner: ACTPolicyRunner, host: str, port: int, timeout_ms: int):
        self.runner = runner
        self.address = f"tcp://{host}:{port}"
        self.timeout_ms = timeout_ms
        self.ctx = zmq.Context()
        self.sock = self._create_socket()

    def _create_socket(self) -> Any:
        sock = self.ctx.socket(zmq.REP)
        sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(self.address)
        return sock

    def _reset_socket(self) -> None:
        self.sock.close()
        self.sock = self._create_socket()

    def _handle(self, request: dict) -> Any:
        endpoint = request.get("endpoint")
        data = request.get("data") or {}
        if endpoint == "ping":
            return True
        if endpoint == "reset":
            self.runner.policy.reset()
            return {"ok": True}
        if endpoint == "get_action":
            start = time.perf_counter()
            result = self.runner.infer(data["observation"])
            elapsed = (time.perf_counter() - start) * 1000
            print(f"[get_action] infer_time={elapsed:.2f} ms  actions={result['actions'].shape}", flush=True)
            return result
        return {"error": f"Unknown endpoint: {endpoint}"}

    def run(self) -> None:
        print(f"ACT ZMQ policy server listening on {self.address}", flush=True)
        try:
            while True:
                try:
                    raw = self.sock.recv()
                except zmq.Again:
                    continue
                except zmq.ZMQError:
                    self._reset_socket()
                    continue

                try:
                    response = self._handle(MsgSerializer.from_bytes(raw))
                except Exception as exc:
                    print(f"[error] {exc!r}", flush=True)
                    response = {"error": repr(exc)}

                try:
                    self.sock.send(MsgSerializer.to_bytes(response))
                except zmq.ZMQError:
                    self._reset_socket()
        except KeyboardInterrupt:
            print("\nShutting down server...")
        finally:
            self.sock.close()
            self.ctx.term()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-path", required=True,
                        help="HF repo id or local pretrained_model directory")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5566)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--action-horizon", type=int, default=None,
                        help="Return only the first N actions of the chunk (default: full chunk)")
    parser.add_argument("--resize-images", action="store_true",
                        help="Resize images that differ from the training resolution instead of rejecting them")
    parser.add_argument("--warmup-runs", type=int, default=3,
                        help="Dummy inferences before opening the port (0 disables)")
    args = parser.parse_args()

    print("Starting ACT ZMQ inference server...")
    print(f"  lerobot: {lerobot.__file__}")
    print(f"  Policy: {args.policy_path}")
    runner = ACTPolicyRunner(args.policy_path, args.device, args.resize_images, args.action_horizon)
    print(runner.describe(), flush=True)

    for i in range(args.warmup_runs):
        start = time.perf_counter()
        actions = runner.infer(runner.dummy_observation())["actions"]
        if not np.isfinite(actions).all():
            raise RuntimeError("Warmup produced non-finite actions")
        print(f"[warmup] {i + 1}/{args.warmup_runs}: {(time.perf_counter() - start) * 1000:.2f} ms, "
              f"actions={actions.shape}", flush=True)

    ZMQPolicyServer(runner, args.host, args.port, args.timeout_ms).run()


if __name__ == "__main__":
    main()
