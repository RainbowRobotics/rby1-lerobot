"""Check that lerobot picks up ``lerobot_policy_rby1`` without any change to lerobot itself.

1. The installed lerobot files still match the hashes of its wheel.
2. ``--policy.type=rby1_groot`` is unknown before and known after lerobot's plugin discovery.
3. ``lerobot-train --policy.type=rby1_groot`` trains two steps on a random-weight checkpoint,
   and the saved checkpoint reloads with the preprocessing given on the command line.

Runs offline on the CPU in about a minute:  python scripts/verify_policy_plugin.py
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

POLICY_TYPE = "rby1_groot"


def modified_lerobot_files() -> list[str]:
    changed = []
    for file in importlib.metadata.distribution("lerobot").files or []:
        if file.hash is None:
            continue
        digest = hashlib.new(file.hash.mode, file.locate().read_bytes()).digest()
        if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != file.hash.value:
            changed.append(str(file))
    return changed


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}{f': {detail}' if detail else ''}", flush=True)
    if not ok:
        raise SystemExit(1)


def main() -> None:
    changed = modified_lerobot_files()
    version = importlib.metadata.version("lerobot")
    check("lerobot is unmodified", not changed, f"{version} {changed or 'matches its wheel'}")

    from lerobot.configs import PreTrainedConfig
    from lerobot.policies import get_policy_class
    from lerobot.utils.import_utils import register_third_party_plugins

    check("policy type is not built in", POLICY_TYPE not in PreTrainedConfig.get_known_choices())
    register_third_party_plugins()
    check("plugin discovery registers it", POLICY_TYPE in PreTrainedConfig.get_known_choices())
    policy_class = get_policy_class(POLICY_TYPE)
    check("policy class resolves", policy_class.name == POLICY_TYPE,
          f"{policy_class.__module__}.{policy_class.__name__}")

    from synthetic_vla import write_dataset, write_groot

    with tempfile.TemporaryDirectory(prefix="rby1-plugin-") as tmp:
        work = Path(tmp)
        checkpoint = write_groot(work / "groot")
        # The camera mix of the RB-Y1, scaled down: landscape front, portrait wrist.
        write_dataset(work / "ds", {"front": (120, 160), "wrist": (160, 120)})
        command = [
            str(Path(sys.executable).with_name("lerobot-train")), f"--policy.type={POLICY_TYPE}",
            f"--policy.base_model_path={checkpoint}", f"--policy.vlm_processor_path={checkpoint / 'vlm'}",
            "--policy.letter_box_transform=true", "--policy.crop_fraction=0.9",
            "--policy.device=cpu", "--policy.use_bf16=false", "--policy.push_to_hub=false",
            "--dataset.repo_id=local/synthetic", f"--dataset.root={work / 'ds'}",
            "--dataset.image_transforms.enable=true",
            "--steps=2", "--batch_size=2", "--num_workers=0", "--log_freq=1", "--save_freq=2",
            f"--output_dir={work / 'train'}",
        ]
        print("$ " + " ".join(["lerobot-train", *command[1:]]).replace(tmp, "$WORK"), flush=True)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "WANDB_MODE": "disabled"}
        run = subprocess.run(command, env=env, capture_output=True, text=True)
        output = run.stdout + run.stderr
        for line in output.splitlines():
            if "loss:" in line or "third-party plugin" in line or "GrootN17" in line:
                print("  " + line.split("] ")[-1][:200])
        if run.returncode != 0:
            print(output[-4000:])
        check("lerobot-train trains with the plugin", run.returncode == 0)

        saved = work / "train/checkpoints/last/pretrained_model"
        check("checkpoint keeps the policy type",
              json.loads((saved / "config.json").read_text())["type"] == POLICY_TYPE)

        from lerobot.policies import make_pre_post_processors

        config = PreTrainedConfig.from_pretrained(saved)
        preprocessor, _ = make_pre_post_processors(config, pretrained_path=str(saved))
        steps = {type(step).__name__: step for step in preprocessor.steps}
        vlm = steps["GrootN17VLMEncodeStep"]
        check("saved preprocessing reloads", "Rby1LetterBoxStep" in steps and vlm.crop_fraction == 0.9
              and vlm.letter_box_transform is True, " > ".join(steps))


if __name__ == "__main__":
    main()
