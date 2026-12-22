"""Hardware-free test setup: shadow the real rby1_sdk with tests/fakes/rby1_sdk.

The fake must be importable before any plugin module imports ``rby1_sdk``, so
the path is prepended at collection time rather than in a fixture.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

FAKES_DIR = Path(__file__).parent / "fakes"
sys.path.insert(0, str(FAKES_DIR))
os.environ.setdefault("RBY1_FAKE_SUMMARY", "0")
# Keep default-path robot profiles out of ~/.cache during tests.
os.environ.setdefault("RBY1_PROFILE_DIR", str(Path(__import__("tempfile").mkdtemp(prefix="rby1-profiles-"))))

# Nor read the robot.yaml of the machine the tests run on.
os.environ["RBY1_ROBOT_CONFIG"] = os.devnull + "/none"

import pytest  # noqa: E402
import rby1_sdk  # noqa: E402

assert getattr(rby1_sdk, "FAKE", False), f"real rby1_sdk imported from {rby1_sdk.__file__}"

ADDRESS = "stub.invalid:1"


@pytest.fixture(scope="session", autouse=True)
def _register_plugins() -> None:
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()


@pytest.fixture(autouse=True)
def _forget_theta_vel_unit(monkeypatch) -> None:
    """The unit the VR teleoperators send is that of the last robot of the process."""
    from lerobot_robot_rby1 import theta_vel

    monkeypatch.setattr(theta_vel, "_robot_unit", None)


@pytest.fixture(scope="module")
def connected_robot():
    """A Rby1 (Model A, v1.2) connected to the fake SDK; connect() takes ~6 s."""
    from lerobot_robot_rby1 import Rby1, Rby1Config

    robot = Rby1(Rby1Config(address=ADDRESS, model="a", version="1.2"))
    robot.connect()
    yield robot
    robot.disconnect()


@pytest.fixture
def start_policy_server():
    """Factory of Pi0.5 ZMQ servers that hold the robot: every chunk repeats the observed joints."""
    import numpy as np
    import zmq
    from lerobot_async_inference.policy.pi05_zmq import MsgSerializer

    class HoldServer(threading.Thread):
        def __init__(self) -> None:
            super().__init__(daemon=True)
            self.socket = zmq.Context.instance().socket(zmq.REP)
            self.port = self.socket.bind_to_random_port("tcp://127.0.0.1")
            self.requests: list[dict] = []  # observations, in order
            self.closing = threading.Event()

        def run(self) -> None:
            while not self.closing.is_set():
                if not self.socket.poll(50):
                    continue
                request = MsgSerializer.from_bytes(self.socket.recv())
                reply = {"status": "ok"}
                if request["endpoint"] == "get_action":
                    observation = request["data"]["observation"]
                    self.requests.append(observation)
                    reply = {"actions": np.tile(observation["observation/state"], (20, 1))}
                self.socket.send(MsgSerializer.to_bytes(reply))
            self.socket.close(0)

    servers = []

    def start() -> HoldServer:
        servers.append(HoldServer())
        servers[-1].start()
        return servers[-1]

    yield start
    for server in servers:
        server.closing.set()
        server.join()
