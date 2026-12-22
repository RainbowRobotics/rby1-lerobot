"""Commands from the shell history of the robots' UPCs (2026-09 .. 12) that must keep working.

Task, server and dataset names are replaced. Commands of the space mouse and the
whole-body mode are not here yet: they need plugins / modes this repository does not have.
"""

from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
import sys
import threading
from pathlib import Path

import draccus
import pytest

CLIENT = "python -m lerobot.async_inference.robot_client"
DEMO = "python -m lerobot.async_inference.robot_client_demo"
ARM = (
    "--robot.type=rby1 --robot.address=192.168.30.1:50051 --robot.action_mode=joint --robot.use_left_arm=true "
    "--robot.use_right_arm=false --robot.use_torso=false --robot.use_mobile_base=false --robot.use_gripper=true "
    "--robot.use_velocity=false --robot.use_torque=false --teleop.type=rby1_leader_arm --teleop.use_left_arm=true "
    "--teleop.use_right_arm=false --teleop.use_gripper=true"
)
COMMANDS = [
    f"{CLIENT} --backend=pi05_zmq --server_address=S --task=T --policy_device=cuda --actions_per_chunk=40 "
    "--chunk_size_threshold=0.7 --debug_visualize_queue_size=True --robot.type=rby1 --fps=30",
    f"{CLIENT} --backend=pi05_thor --server_address=S --task=T --policy_device=cuda --actions_per_chunk=40 "
    "--chunk_size_threshold=0.7 --debug_visualize_queue_size=False --robot.type=rby1 --fps=30 --zmq_timeout_ms=3000000",
    f"{CLIENT} --backend=pi05_thor --robot.type=rby1 --server_address=S --task=T --actions_per_chunk=40 "
    "--chunk_size_threshold=0.7 --aggregate_fn_name=weighted_average --zmq_timeout_ms=300000",
    "python -m lerobot_async_inference.robot_client --backend=pi05_zmq --server_address=S --robot.type=rby1 --task=T "
    "--actions_per_chunk=40 --chunk_size_threshold=0.7 --fps=30 --aggregate_fn_name=average "
    "--robot.startup_ramp_duration=2.0",
    f"{DEMO} --backend=pi05_zmq --server_address=S --robot.type=rby1 --robot.torso_impedance=true --task=T "
    "--actions_per_chunk=40 --chunk_size_threshold=0.7 --aggregate_fn_name=average --fps=60 "
    "--debug_visualize_queue_size=False",
    f"{DEMO} --backend=pi05_zmq --server_address=S --task=T --policy_device=cuda --actions_per_chunk=40 "
    "--chunk_size_threshold=0.7 --debug_visualize_queue_size=False --robot.type=rby1 --fps=60 "
    "--zmq_timeout_ms=3000000 --torso_impedance true",
    f"{DEMO} --backend=pi05_zmq --server_address=S --robot.type=rby1 --task=T --actions_per_chunk=40 "
    "--chunk_size_threshold=0.8 --aggregate_fn_name=weighted_80 --fps=45 --torso_impedance=true "
    "--debug_visualize_queue_size=False --pause_gripper_open=0.5",
    f"{DEMO} --backend=pi05_zmq --server_address=S --robot.type=rby1 --task=T --actions_per_chunk=40 "
    "--chunk_size_threshold=0.7 --aggregate_fn_name=weighted_average --fps=30 --torso_impedance=true "
    "--pause_gripper_open=0.5 --debug_record=true --debug_record_note=run07 --extra_latency_ms=200",
    f"{DEMO} --backend=pi05_zmq --server_address=S --robot.type=rby1 --robot.torso_impedance=true --task=T "
    "--actions_per_chunk=40 --chunk_size_threshold=0.7 --fps=60 --debug_visualize_queue_size=False "
    '--aggregate_fn_name average --debug_record=true --debug_record_note="baseline"',
    "lerobot-record --robot.type=rby1 --teleop.type=rby1_leader_arm --display_data=true --dataset.repo_id=user/test "
    '--dataset.num_episodes=5 --dataset.single_task="Grab the black cube" --dataset.streaming_encoding=true '
    "--dataset.encoder_threads=2",
    f"lerobot-record {ARM} --dataset.repo_id=user/test --dataset.num_episodes=5 --dataset.single_task=T",
    "lerobot-record --robot.type=rby1 --robot.address=192.168.30.1:50051 --robot.use_impedance=true "
    "--teleop.type=rby1_leader_arm --dataset.repo_id=user/test --dataset.single_task=T --dataset.num_episodes=50 "
    "--dataset.episode_time_s=600000 --dataset.reset_time_s=600000",
    f"lerobot-teleoperate {ARM}",
]


def _config_class(command: str):
    from lerobot.scripts.lerobot_record import RecordConfig
    from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig
    from lerobot_async_inference.configs import RobotClientConfig
    from lerobot_async_inference.robot_client_demo import DemoRobotClientConfig

    if "robot_client_demo" in command:
        return DemoRobotClientConfig
    if "robot_client" in command:
        return RobotClientConfig
    return {"lerobot-record": RecordConfig, "lerobot-teleoperate": TeleoperateConfig}[command.split()[0]]


@pytest.mark.parametrize("command", COMMANDS, ids=[f"{i}-{c.split(' --')[0].split('.')[-1]}" for i, c in enumerate(COMMANDS)])
def test_command_is_accepted(command) -> None:
    words = shlex.split(command)
    first = next(i for i, word in enumerate(words) if word.startswith("--"))
    draccus.parse(_config_class(command), args=words[first:])


def test_old_module_names_are_the_current_modules() -> None:
    import lerobot.async_inference.robot_client_demo as old
    import lerobot_async_inference.robot_client_demo as new
    from lerobot.async_inference.policy import pi05_zmq
    from lerobot_async_inference.policy.pi05_zmq import Pi05ZMQClient

    assert old is new
    assert old.__spec__.name == new.__name__
    assert pi05_zmq.Pi05ZMQClient is Pi05ZMQClient
    with pytest.raises(ModuleNotFoundError):
        import lerobot.async_inference.nothing  # noqa: F401


def test_policy_server_names_the_replacement() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "lerobot.async_inference.policy_server", "--port=8080"], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "lerobot-policy-server" in result.stderr


@pytest.mark.parametrize(
    "options",
    [
        f"{CLIENT} --backend=pi05_zmq --policy_device=cuda --actions_per_chunk=40 --chunk_size_threshold=0.7 --fps=30",
        f"{DEMO} --backend=pi05_zmq --robot.torso_impedance=true --actions_per_chunk=40 --chunk_size_threshold=0.7 "
        "--aggregate_fn_name=average --fps=60 --debug_record=true --debug_record_dir=records",
        "python -c 'from lerobot_async_inference.robot_client import main; main()'",  # rby1-robot-client
    ],
    ids=["client", "demo", "new-command"],
)
def test_command_runs_the_robot(options, start_policy_server, tmp_path) -> None:
    """The whole command: old module name, fake robot and cameras, policy server, Ctrl-C."""
    server = start_policy_server()
    camera = "{type: fake, width: 64, height: 48}"
    process = subprocess.Popen(
        [sys.executable, *shlex.split(options)[1:], f"--server_address=127.0.0.1:{server.port}", "--task=pick",
         "--robot.type=rby1", "--robot.address=stub.invalid:1",
         f"--robot.cameras={{front: {camera}, right: {camera}, left: {camera}}}"],
        cwd=tmp_path, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent / "fakes"), "RBY1_FAKE_SUMMARY": "1"},
    )
    killer = threading.Timer(90, process.kill)
    killer.start()
    try:
        while len(server.requests) < 3 and process.poll() is None:
            threading.Event().wait(0.05)
        process.send_signal(signal.SIGINT)
        output = process.communicate()[0]
    finally:
        killer.cancel()
    assert len(server.requests) >= 3, output
    assert server.requests[0]["prompt"] == "pick"
    assert "Client stopped" in output
    assert re.search(r"stream_commands=[1-9]", output), output
    assert bool(list(tmp_path.glob("records/*/stats.json"))) == ("--debug_record=true" in options)
    # Only the old commands get the gains they were used with.
    assert ("'joint_impedance_arm_stiffness': [150.0" in output) == ("python -m" in options)
    assert ("'ready_pose_min_time': 1.5" in output) == ("robot_client_demo" in options)
