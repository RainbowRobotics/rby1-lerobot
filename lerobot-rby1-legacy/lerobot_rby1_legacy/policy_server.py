"""Stands in for the removed gRPC policy server of lerobot 0.5.x / 0.6.x."""

import sys

MESSAGE = """\
lerobot.async_inference.policy_server (gRPC) was removed in lerobot 0.7.0. Use instead:
  LeRobot policies (ACT, Pi0.5, ...): lerobot-policy-server on the GPU machine and
      lerobot-rollout --inference.type=remote on the robot (rby1-lerobot README, "Remote inference")
  openpi Pi0.5 / NVIDIA GR00T: the ZMQ server of that project and
      python -m lerobot.async_inference.robot_client --backend=pi05_zmq (or groot_zmq)"""


def main() -> None:
    sys.exit(MESSAGE)


if __name__ == "__main__":
    main()
