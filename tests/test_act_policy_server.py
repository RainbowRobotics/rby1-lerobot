"""rby1-act-policy-server: a small ACT checkpoint, served to the client of rby1-zmq-rollout."""

from __future__ import annotations

import threading

import numpy as np
import pytest

pytest.importorskip("zmq")
pytest.importorskip("msgpack")

from lerobot_async_inference import act_zmq_policy_server as server_module  # noqa: E402
from lerobot_robot_rby1 import zmq_rollout as zr  # noqa: E402

STATE_DIM, ACTION_DIM, CHUNK = 24, 31, 8
CAMERAS = {"front": (3, 48, 64), "left": (3, 64, 48)}


@pytest.fixture(scope="module", params=["resnet18", "convnext_tiny"])
def checkpoint(request, tmp_path_factory):
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    server_module._install_convnext_act_shim()  # the training machine has the same patch
    config = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (STATE_DIM,)),
            **{f"observation.images.{k}": PolicyFeature(FeatureType.VISUAL, s) for k, s in CAMERAS.items()},
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
        vision_backbone=request.param, pretrained_backbone_weights=None, chunk_size=CHUNK, n_action_steps=CHUNK,
        dim_model=32, n_heads=2, dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1,
        latent_dim=4, device="cpu",
    )
    stats = {
        "observation.state": {"mean": torch.zeros(STATE_DIM), "std": torch.ones(STATE_DIM)},
        "action": {"mean": torch.full((ACTION_DIM,), 5.0), "std": torch.full((ACTION_DIM,), 1e-3)},
        **{f"observation.images.{k}": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)} for k in CAMERAS},
    }
    path = tmp_path_factory.mktemp(request.param)
    ACTPolicy(config).save_pretrained(path)
    for processor in make_pre_post_processors(config, dataset_stats=stats):
        processor.save_pretrained(path)
    return path


def test_served_chunk(checkpoint) -> None:
    runner = server_module.ACTPolicyRunner(str(checkpoint), "cpu", resize_images=False, action_horizon=None)
    server = server_module.ZMQPolicyServer(runner, "127.0.0.1", 0, timeout_ms=100)
    endpoint = server.sock.getsockopt_string(server_module.zmq.LAST_ENDPOINT)
    threading.Thread(target=server.run, daemon=True).start()
    link = zr.PolicyLink(endpoint, timeout_ms=20_000)
    link.start()
    try:
        assert link.call("ping") is True
        link.call("reset")
        observation = {"observation.state": np.zeros(STATE_DIM, dtype=np.float32), "task": ""}
        for name, (_, height, width) in CAMERAS.items():
            observation[f"observation.images.{name}"] = np.zeros((height, width, 3), dtype=np.uint8)
        actions = zr.check_chunk(link.call("get_action", {"observation": observation}), ACTION_DIM)
        assert actions.shape == (CHUNK, ACTION_DIM)
        assert np.allclose(actions, 5.0, atol=0.1)  # un-normalised with the checkpoint's statistics

        observation["observation.images.front"] = np.zeros((24, 32, 3), dtype=np.uint8)
        with pytest.raises(zr.PolicyServerError, match="trained on"):
            link.call("get_action", {"observation": observation})
    finally:
        link.close()
