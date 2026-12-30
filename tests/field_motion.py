"""One policy-client session played on the fake SDK, as the list of commands the robot got.

The same code drives the plugin of this repository and the one the robots used until 12/2026
(commit 004bdcb), so the two can be compared. To write the reference again:

    git archive 004bdcb lerobot-robot-rby1 | tar -x -C <dir>
    PYTHONPATH=<dir>/lerobot-robot-rby1:tests/fakes python tests/field_motion.py > tests/data/field_motion.json
"""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

ARM_KEYS = [f"{side}_arm_{i}" for side in ("right", "left") for i in range(7)]


def _plain(value: Any) -> Any:
    """A command builder as nested dicts {setter: arguments}."""
    if hasattr(value, "_calls"):
        return {name: [_plain(a) for a in args] for name, args in value._calls}
    if isinstance(value, (np.ndarray, list, tuple)):
        return [round(float(v), 9) for v in value]
    return round(value, 9) if isinstance(value, float) else value


def play_session(**config: Any) -> list[list[Any]]:
    """Connect, 6 s of actions, the ready pose of key 's', 1 s of actions; returns [event, content] pairs."""
    import rby1_sdk
    from lerobot_robot_rby1 import Rby1, Rby1Config
    from lerobot_robot_rby1 import gripper as gripper_module
    from lerobot_robot_rby1 import rby1 as robot_module

    now = [100.0]
    clock = SimpleNamespace(
        monotonic=lambda: now[0],
        perf_counter=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s),
        time=time.time,
        strftime=time.strftime,
    )
    log: list[list[Any]] = []

    class Robot(rby1_sdk.FakeRobot):
        def enable_control_manager(self, unlimited_mode_enabled=False):
            log.append(["enable", {"unlimited": unlimited_mode_enabled}])
            return super().enable_control_manager(unlimited_mode_enabled)

        def _apply(self, cmd):
            log.append(["command", _plain(cmd)["set_command"][0]])
            super()._apply(cmd)

    class Bus(rby1_sdk.DynamixelBus):
        def group_sync_write_send_position(self, pairs):
            log.append(["gripper", {str(i): round(float(p), 9) for i, p in pairs}])
            super().group_sync_write_send_position(pairs)

    saved = robot_module.time, gripper_module.time, rby1_sdk.create_robot, rby1_sdk.DynamixelBus
    robot_module.time = gripper_module.time = clock
    rby1_sdk.create_robot, rby1_sdk.DynamixelBus = Robot, Bus
    try:
        robot = Rby1(Rby1Config(address="stub.invalid:1", model="a", version="1.2", cameras={}, **config))
        robot.connect()

        def run(steps: int, dt: float) -> None:
            for step in range(steps):
                action = {key: 0.4 * np.sin(0.3 * step + i) for i, key in enumerate(ARM_KEYS)}
                action["right_arm_3"] = 0.5  # above its limit (1 deg)
                action["left_arm_6"] = -3.0  # below its limit (-155 deg)
                action |= {"right_gripper_0": 1.0 - 0.1 * step, "left_gripper_0": 0.5}
                robot.send_action({k: float(v) for k, v in action.items()})
                now[0] += dt

        run(7, 1.0)
        robot.move_to_ready_pose(minimum_time=1.5)
        run(3, 1 / 30)
        robot.disconnect()
    finally:
        robot_module.time, gripper_module.time, rby1_sdk.create_robot, rby1_sdk.DynamixelBus = saved
    return log


if __name__ == "__main__":
    sessions = {"default": play_session(), "torso_impedance": play_session(torso_impedance=True)}
    json.dump(sessions, sys.stdout, indent=None, separators=(",", ":"))
