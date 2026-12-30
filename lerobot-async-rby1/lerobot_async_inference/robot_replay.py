"""Send a recorded list of actions to the robot, without a policy server.

    rby1-robot-replay --actions_file=actions.jsonl --fps=30 [--start_index=100] [--max_steps=300]

Each line of the file is a JSON object whose "action" maps the robot's action keys to
values; joint names with and without ``.pos`` are both accepted. For a LeRobot dataset
use ``lerobot-replay``.
"""

import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import draccus

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging

from .field_defaults import use_field_defaults


@dataclass
class ReplayConfig:
    robot: RobotConfig
    # JSON lines file with one {"action": {key: value}} per step.
    actions_file: str
    fps: float = 30.0
    # Lines skipped at the start of the file.
    start_index: int = 0
    # None = to the end of the file.
    max_steps: int | None = None

    def __post_init__(self):
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")


def load_actions(path: Path, start_index: int = 0, max_steps: int | None = None) -> list[dict[str, float]]:
    actions = []
    with path.open(encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx < start_index or not line.strip():
                continue
            if max_steps is not None and len(actions) >= max_steps:
                break
            actions.append(json.loads(line)["action"])
    return actions


@draccus.wrap()
def replay(cfg: ReplayConfig) -> None:
    path = Path(cfg.actions_file).expanduser()
    actions = load_actions(path, cfg.start_index, cfg.max_steps)
    if not actions:
        raise RuntimeError(f"No actions in {path} from line {cfg.start_index}.")
    logging.info(f"Replaying {len(actions)} actions of {path} at {cfg.fps} Hz")

    robot = make_robot_from_config(cfg.robot)
    robot.connect()
    try:
        for i, action in enumerate(actions):
            step_start = time.perf_counter()
            robot.send_action(action)
            if i % 30 == 0:
                logging.info(f"[{i}/{len(actions)}]")
            time.sleep(max(0.0, 1 / cfg.fps - (time.perf_counter() - step_start)))
    except KeyboardInterrupt:
        logging.info("Interrupted")
    finally:
        robot.disconnect()


def main() -> None:
    init_logging()
    register_third_party_plugins()
    if not any(arg.split("=")[0] == "--robot.type" for arg in sys.argv[1:]):
        sys.argv.append("--robot.type=rby1")
    replay()


if __name__ == "__main__":  # python -m ...: the old command
    use_field_defaults()
    main()
