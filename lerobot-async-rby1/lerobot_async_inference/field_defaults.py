"""Robot options of the old policy-client commands.

``python -m lerobot.async_inference.<module>`` and ``python -m lerobot_async_inference.<module>``
were used with a robot plugin whose gains differ from today's defaults. These commands keep them,
so that they move the robot as before; the ``rby1-robot-*`` commands use the plugin's defaults.
Every value can be changed with ``--robot.<option>`` or in robot.yaml (section ``legacy_client``).
"""

from lerobot_robot_rby1.robot_defaults import set_command_defaults

# Plugin 0.1.x, commit 004bdcb. Its damping ratio option (0.7) was never sent for the arms, which
# therefore ran with the core's default 1.0, the same as today.
FIELD_VALUES = {
    "use_joint_impedance": True,
    "joint_impedance_arm_stiffness": [150.0] * 6 + [70.0],
    "joint_impedance_arm_torque_limit": [40.0] * 7,
    "joint_impedance_torso_torque_limit": [500.0] * 6,
    "joint_impedance_torso_damping_ratio": 0.7,
    "unlimited_mode": True,
    "joint_startup_ramp_after_ready_pose": False,
    "gripper_position_torque": 0.3,
}


def use_field_defaults() -> None:
    set_command_defaults("legacy_client", FIELD_VALUES)
