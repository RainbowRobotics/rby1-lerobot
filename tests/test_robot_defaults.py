"""robot.yaml defaults, and the old client commands moving the robot as they did."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
import rby1_sdk as rby
import yaml
from field_motion import play_session
from lerobot_async_inference.field_defaults import FIELD_VALUES
from lerobot_robot_rby1 import Rby1Config, robot_defaults
from lerobot_robot_rby1.gripper import Rby1Gripper

FIELD_MOTION = Path(__file__).parent / "data" / "field_motion.json"  # written by plugin 004bdcb
ARM = [150.0] * 6


@pytest.fixture
def robot_yaml(tmp_path, monkeypatch):
    """Write robot.yaml from a dict; no command defaults unless a test sets them."""
    path = tmp_path / "robot.yaml"
    monkeypatch.setenv("RBY1_ROBOT_CONFIG", str(path))
    monkeypatch.setattr(robot_defaults, "_command", None)
    return lambda data: path.write_text(yaml.safe_dump(data))


def test_file_gives_defaults_and_given_options_win(robot_yaml) -> None:
    robot_yaml({"robot": {
        "use_joint_impedance": True,
        "ready_head_deg": [0, 30],
        "cameras": {"front": {"type": "intelrealsense", "serial_number_or_name": "1", "fps": 30,
                              "width": 480, "height": 640, "rotation": 90}},
    }})
    config = Rby1Config()
    assert config.use_joint_impedance and config.ready_head_deg == [0.0, 30.0]
    assert config.cameras["front"].rotation.value == 90
    assert Rby1Config(use_joint_impedance=False, cameras={}).cameras == {}
    assert Rby1Config(use_joint_impedance=False).use_joint_impedance is False
    assert Rby1Config(use_impedance=False).use_joint_impedance is False  # old name
    assert dataclasses.replace(config, ready_head_deg=None).ready_head_deg is None


def test_leader_arm_starts_from_the_ready_pose_of_the_file(robot_yaml) -> None:
    """Otherwise the robot goes to its ready pose and is then pulled to the leader arm's."""
    from lerobot_teleoperator_rby1 import Rby1LeaderArmConfig

    built_in = Rby1LeaderArmConfig().settings_for("leader_arm")
    robot_yaml({"robot": {"ready_head_deg": [0, 30]}})
    assert Rby1LeaderArmConfig().settings_for("leader_arm") == built_in
    torso, right, left = [0, 40, -65, 55, 0, 0], [-35, -55, -5, -90, 85, -85, -10], [-35, 55, 5, -90, -85, -85, 10]
    robot_yaml({"robot": {"ready_body_deg": torso + right + left}})
    config = Rby1LeaderArmConfig(use_torso=True)
    assert config.torso_target_deg == torso
    settings = config.settings_for("leader_arm")
    offsets = (settings.right_wrist_offset_deg, settings.left_wrist_offset_deg)
    assert [*settings.right_init_q_deg[:6], settings.right_init_q_deg[6] + offsets[0]] == right
    assert [*settings.left_init_q_deg[:6], settings.left_init_q_deg[6] + offsets[1]] == left
    assert Rby1LeaderArmConfig(right_init_q_deg=[0.0] * 7).settings_for("leader_arm").right_init_q_deg == (0.0,) * 7


def test_no_file_changes_nothing(robot_yaml) -> None:
    config = Rby1Config()
    assert config.use_joint_impedance is False and config.ready_body_deg is None and config.cameras == {}


def test_command_defaults_rank_between_the_two_sections(robot_yaml) -> None:
    robot_yaml({
        "robot": {"use_joint_impedance": False, "joint_impedance_arm_stiffness": [500.0] * 7,
                  "ready_head_deg": [0, 30]},
        "legacy_client": {"joint_impedance_right_arm_stiffness": [*ARM, 40.0]},
    })
    robot_defaults.set_command_defaults("legacy_client", FIELD_VALUES)
    config = Rby1Config()
    assert config.use_joint_impedance and config.ready_head_deg == [0.0, 30.0]
    assert config.joint_impedance_arm_stiffness == [*ARM, 70.0]
    assert config.joint_impedance_right_arm_stiffness == [*ARM, 40.0]
    # A value for both arms on the command line is not overruled by the file's right arm.
    given = Rby1Config(joint_impedance_arm_stiffness=[200.0] * 7)
    assert given.joint_impedance_right_arm_stiffness is None


@pytest.mark.parametrize("data", [
    {"robot": {"use_impedance": True}},  # old names are for command lines only
    {"robot": {"stiffnes": 1}},
    {"robots": {}},
    {"robot": {"ready_head_deg": [0.0]}},
    {"robot": {"use_joint_impedance": "stiff"}},
    ["robot"],
])
def test_mistakes_in_the_file_are_reported(robot_yaml, data) -> None:
    robot_yaml(data)
    with pytest.raises(ValueError):
        Rby1Config()


def test_subclass_configs_follow_the_file(robot_yaml) -> None:
    """The SpaceMouse package derives its robot config from Rby1Config."""

    @dataclasses.dataclass
    class Derived(Rby1Config):
        extra: bool = False

    robot_yaml({"robot": {"use_joint_impedance": True, "extra": True}})
    config = Derived()
    assert config.use_joint_impedance and config.extra
    assert Derived(use_joint_impedance=False).use_joint_impedance is False


def test_subclass_keeps_the_gains_it_sets_itself(robot_yaml) -> None:
    """``rby1_ft`` of the SpaceMouse package has gains that must match its teleoperator's."""

    @dataclasses.dataclass
    class Derived(Rby1Config):
        joint_impedance_arm_stiffness: list[float] = dataclasses.field(default_factory=lambda: [900.0] * 7)

    robot_yaml({"robot": {"joint_impedance_arm_stiffness": [500.0] * 7, "ready_head_deg": [0, 30],
                          "joint_impedance_right_arm_stiffness": [400.0] * 7}})
    config = Derived()
    assert config.joint_impedance_arm_stiffness == [900.0] * 7 and config.joint_impedance_right_arm_stiffness is None
    assert config.ready_head_deg == [0.0, 30.0]
    assert Rby1Config().joint_impedance_arm_stiffness == [500.0] * 7


def _normal(session: list) -> list:
    """The core uses damping ratio 1.0 when a command has none."""
    for event, content in session:
        if event == "command":
            for limb in content["set_body_command"][0].values():
                if isinstance(limb[0], dict) and "set_stiffness" in limb[0]:
                    limb[0].setdefault("set_damping_ratio", [1.0])
    return session


@pytest.mark.parametrize("name,options", [("default", {}), ("torso_impedance", {"torso_impedance": True})])
def test_old_client_commands_move_the_robot_as_before(robot_yaml, name, options) -> None:
    """Every command, gripper target and control manager mode equals that of the plugin the robots used."""
    reference = json.loads(FIELD_MOTION.read_text())[name]
    ready = next(content for event, content in reference if event == "command")
    body, head = (ready[f"set_{part}_command"][0]["set_position"][0] for part in ("body", "head"))
    robot_yaml({"legacy_client": {
        "ready_body_deg": [math.degrees(q) for q in body], "ready_head_deg": [math.degrees(q) for q in head],
    }})
    robot_defaults.set_command_defaults("legacy_client", FIELD_VALUES)
    session = json.loads(json.dumps(play_session(**options)))
    assert [event for event, _ in session] == [event for event, _ in reference]
    for step, ((_, got), (_, want)) in enumerate(zip(_normal(session), _normal(reference))):
        assert _flat(got) == pytest.approx(_flat(want), abs=1e-6), f"event {step}"


def test_old_client_commands_hold_with_the_old_gripper_torque(robot_yaml, monkeypatch) -> None:
    """Their plugin followed the gripper targets with 0.3 Nm; every other version with 0.46 Nm."""
    sent = []
    monkeypatch.setattr(rby.DynamixelBus, "group_sync_write_send_torque", lambda self, pairs: sent.append(pairs))
    monkeypatch.setattr("lerobot_robot_rby1.gripper.GRIPPER_HOMING_STEPS", 1)

    def last_torque(**options) -> dict[int, float]:
        gripper = Rby1Gripper(position_torque=Rby1Config(**options).gripper_position_torque)
        gripper.connect()
        gripper.disconnect()
        return dict(sent[-1])

    assert last_torque() == {0: 0.46, 1: 0.46}
    robot_defaults.set_command_defaults("legacy_client", FIELD_VALUES)
    assert last_torque() == {0: 0.3, 1: 0.3}
    assert last_torque(gripper_position_torque=0.4) == {0: 0.4, 1: 0.4}
    with pytest.raises(ValueError, match="gripper_position_torque"):
        Rby1Config(gripper_position_torque=0.0)


def _flat(value, prefix="") -> dict[str, float]:
    if isinstance(value, dict):
        return {k: v for name, item in value.items() for k, v in _flat(item, f"{prefix}.{name}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in _flat(item, f"{prefix}[{i}]").items()}
    return {prefix: float(value)}

