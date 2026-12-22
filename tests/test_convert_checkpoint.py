"""rby1-profile convert-checkpoint: old joint names become the ones the robot reports now."""

from __future__ import annotations

import json

import pytest
from lerobot_robot_rby1.profile_cli import main
from lerobot_robot_rby1.server_config import build_server_config

BARE = ["right_arm_0", "right_gripper_0"]
CURRENT = ["right_arm_0.pos", "right_gripper_0.pos"]


@pytest.fixture
def old(tmp_path):
    """The metadata of a pi0.5 checkpoint and dataset from plugin 0.1.x."""
    checkpoint, dataset = tmp_path / "ckpt", tmp_path / "ds"
    checkpoint.mkdir()
    (dataset / "meta").mkdir(parents=True)
    shape = {"shape": [2]}
    (checkpoint / "config.json").write_text(json.dumps({
        "input_features": {"observation.state": shape}, "output_features": {"action": shape},
        "action_feature_names": BARE, "relative_exclude_joints": ["gripper"]}))
    (checkpoint / "policy_preprocessor.json").write_text(json.dumps(
        {"steps": [{"registry_name": "relative_actions_processor", "config": {"action_names": BARE}}]}))
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    feature = {"dtype": "float32", "shape": [2], "names": BARE}
    (dataset / "meta/info.json").write_text(json.dumps(
        {"fps": 30, "robot_type": "rby1", "features": {"observation.state": feature, "action": feature}}))
    return checkpoint, dataset


def test_convert_checkpoint(old, tmp_path):
    checkpoint, dataset = old
    with pytest.raises(ValueError, match="convert-checkpoint"):
        build_server_config(checkpoint=str(checkpoint), dataset=str(dataset), semantics="s")

    out = tmp_path / "converted"
    assert main(["convert-checkpoint", "--checkpoint", str(checkpoint), "--out", str(out)]) == 0
    config = json.loads((out / "config.json").read_text())
    assert config["action_feature_names"] == CURRENT and config["relative_exclude_joints"] == ["gripper"]
    step = json.loads((out / "policy_preprocessor.json").read_text())["steps"][0]
    assert step["config"]["action_names"] == CURRENT
    assert (out / "model.safetensors").read_bytes() == b"weights"
    assert json.loads((checkpoint / "config.json").read_text())["action_feature_names"] == BARE  # untouched

    server = build_server_config(checkpoint=str(out), dataset=str(dataset), semantics="s")
    assert server["action_feature"]["names"] == server["features"][0]["names"] == CURRENT
    with pytest.raises(FileExistsError):
        main(["convert-checkpoint", "--checkpoint", str(checkpoint), "--out", str(out)])
