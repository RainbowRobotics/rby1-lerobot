"""User-tunable configuration of the RB-Y1 follower robot.

The fields are grouped by the controller they feed:

====================  =====================================  ==========================
Section               Controller (rby1-sdk command)          Active when
====================  =====================================  ==========================
Joint mode            JointPosition / JointImpedance         ``action_mode="joint"``
Joint impedance       JointImpedance                         ``use_joint_impedance=True``
EE mode               CartesianImpedance (per group solver)  ``action_mode="ee"``
Whole-body mode       CartesianImpedance (one body solver)   ``action_mode="wholebody"``
Mobile base           SE2Velocity                            ``use_mobile_base=True``
====================  =====================================  ==========================

Fields of a section that is not active are ignored.
"""

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any, List, Tuple

from lerobot.cameras import CameraConfig, Cv2Rotation  # noqa: F401  (used by the camera template)
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots.config import RobotConfig

from . import robot_defaults, theta_vel
from .constants import (  # noqa: F401  (ready poses are re-exported for callers)
    ARM_DOF,
    ARM_TARGET_GAINS,
    DEFAULT_LEFT_ARM_JOINT_LIMITS,
    DEFAULT_NULL_LEFT_DEG,
    DEFAULT_NULL_RIGHT_DEG,
    DEFAULT_RIGHT_ARM_JOINT_LIMITS,
    DEFAULT_TORSO_JOINT_LIMITS,
    GRIPPER_POSITION_TORQUE,
    HEAD_DOF,
    READY_HEAD,
    READY_LEFT,
    READY_LEFT_V13,
    READY_POSE,
    READY_POSE_V13,
    READY_RIGHT,
    READY_RIGHT_V13,
    READY_TORSO,
    TORSO_DOF,
    TORSO_TARGET_GAINS,
    TOTAL_BODY_DOF,
    WB_ARM_TARGET_GAINS,
    WB_JOINT_LIMITS,
    WB_NULL_DOF,
    WB_NULLSPACE_WEIGHT,
    WB_STIFFNESS,
    WB_TORQUE_LIMIT,
    WB_TORSO_TARGET_GAINS,
    JointLimits,
    ready_pose_for_version,
)

logger = logging.getLogger(__name__)


def _old_name(current: str) -> Any:
    """Field that keeps an option's old name working: a given value moves to ``current``."""
    return field(default=None, metadata={"renamed_to": current})


def _default_cameras() -> dict[str, CameraConfig]:
    """Default camera layout: no cameras.

    All entries below are commented out, so this returns an empty dict by
    default. The front / right / left RealSense block is kept as a template —
    uncomment it (with the correct serial numbers) or override
    ``Rby1Config.cameras`` to add cameras.
    """
    return {
        # Example RealSense D435 config for one robot. Override with actual serial numbers and desired settings.

        # "front": RealSenseCameraConfig(
        #     serial_number_or_name="427622271135", fps=30, width=640, height=480
        # ),
        # "right": RealSenseCameraConfig(
        #     serial_number_or_name="230422270977", fps=30, width=480, height=640,
        #     rotation=Cv2Rotation.ROTATE_90,
        # ),
        # "left": RealSenseCameraConfig(
        #     serial_number_or_name="335122272086", fps=30, width=480, height=640,
        #     rotation=Cv2Rotation.ROTATE_90,
        # ),
    }


@RobotConfig.register_subclass("rby1")
@dataclass
class Rby1Config(RobotConfig):
    # ════════════════════════════════════════════════════════════════════
    # Connection
    # ════════════════════════════════════════════════════════════════════

    # gRPC address of the robot (host:port)
    address: str = "192.168.30.1:50051"

    # Robot model variant: "a" (24-DOF), "m" (26-DOF mecanum), or "auto" to
    # detect it from the robot via rby1-sdk on connect(). The upper-body "ub"
    # model is not supported: the ready pose, torso keys and EE solver gains
    # assume the 6-DOF torso of Model A/M.
    model: str = "auto"

    # Firmware version: "auto" to detect via rby1-sdk, or one of "1.0"/"1.1"/
    # "1.2"/"1.3". The version selects the ready pose set (v1.3 differs from
    # earlier versions near the wrist).
    version: str = "auto"

    # Timeout (seconds) for the model/version auto-detection probe connection.
    connect_timeout_sec: float = 3.0

    # Move robot to ready pose automatically when connect() is called.
    # Set False to skip the ready pose motion (e.g. during unit tests or
    # when the robot is already in a safe position).
    move_to_ready_on_connect: bool = True
    # True: a disabled arm (use_right_arm / use_left_arm = False) stays where it
    # is during every ready pose motion; the torso, the head and the enabled
    # arms move. False: both arms move to the ready pose.
    ready_pose_enabled_arms_only: bool = False

    # lerobot-record: when an episode ends and the reset phase starts, open the
    # grippers, move to the ready pose once (the same blocking joint-position
    # motion as on connect, 5 s) and leave the robot idle — control manager
    # enabled, no command streamed, actions ignored — until the next episode
    # starts recording. The mobile base stops and does not drive back. The
    # motion is a straight line in joint space: retract the arms before ending
    # an episode. record_reset_gripper_wait (s) is the pause between opening
    # the grippers and moving.
    ready_on_record_reset: bool = False
    record_reset_gripper_wait: float = 0.5

    # Ready pose in degrees: 20 body joints [torso 6 | right arm 7 | left arm 7]
    # and 2 head joints. None = the ready pose of the robot's version.
    # The whole-body VR teleoperator is tuned for its own ready pose, e.g.
    #   torso [0, 45, -80, 45, 0, 0], arms [0, ∓15, 0, -120, 0, 30, 0], head [0, 30].
    ready_body_deg: List[float] | None = None
    ready_head_deg: List[float] | None = None

    # Enable the control manager in its unlimited mode, which does not refuse a
    # start with a joint outside its limits. None = in EE and
    # whole-body mode only.
    unlimited_mode: bool | None = None

    # ════════════════════════════════════════════════════════════════════
    # Features — what the observation and the action contain
    # ════════════════════════════════════════════════════════════════════

    # "joint": actions are joint positions (radians) for the enabled groups,
    #          executed as joint position / joint impedance commands.
    # "ee":    actions are end-effector poses in the base frame
    #          (torso_ee.* / right_ee.* / left_ee.* — position in metres plus
    #          a rotation vector in radians), executed via the onboard
    #          Cartesian impedance solver. Produced e.g. by the rby1_vr
    #          teleoperator.
    # "wholebody": the three EE poses plus per-tick nullspace joint targets
    #          for the shoulder joints (<arm>_0..2.null, radians) and, with
    #          use_head, the head joints (head_0/1.pos), executed by ONE
    #          Cartesian impedance solver over torso + both arms. Requires
    #          use_torso, use_right_arm and use_left_arm. Produced by the
    #          rby1_vr_wholebody teleoperator. The observation is joint
    #          positions only (no EE poses), so with head, grippers and base
    #          the action is 31-D and the state 24-D.
    action_mode: str = "joint"

    # Whole-body mode only: include the head joints (head_0.pos, head_1.pos)
    # in the observation and the action.
    use_head: bool = False

    # Joint groups included in the observation and the action. A disabled
    # group is not commanded and holds its position. With use_torso=True the
    # torso is commanded in both action modes (torso_0..5.pos in joint mode,
    # torso_ee.* in EE mode), so the teleoperator or policy must provide it.
    use_torso: bool = False
    use_right_arm: bool = True
    use_left_arm: bool = True

    # Enable physical Dynamixel gripper (set False for simulation / gripper-less setups)
    use_gripper: bool = True
    # Per-side gripper switches (only used when use_gripper=True). A side is
    # used only if its arm and its switch are both on; a side not in use is not
    # powered, pinged, homed, read or commanded, so its hardware may be absent,
    # and its <side>_gripper_0.pos key is not in the observation / action.
    # The teleoperator's flags of the same name must match.
    use_right_gripper: bool = True
    use_left_gripper: bool = True

    # How far the grippers open, as a fraction of the mechanical range found by
    # homing (1.0 = fully open, 0.5 = half). A gripper value of 1.0 (open) in
    # the observation / action then means this limited opening, so keep it the
    # same between recording and inference. The homing sweep on connect still
    # opens the grippers fully once to measure the range.
    gripper_max_open: float = 1.0

    # Largest torque (Nm) with which the grippers follow their target, i.e. how
    # firmly they hold an object. Homing always uses GRIPPER_HOMING_TORQUE.
    gripper_position_torque: float = GRIPPER_POSITION_TORQUE

    # Enable the omnidirectional mobile base. When True, send_action consumes
    # the base velocity action keys (x.vel, y.vel in m/s, theta.vel in
    # theta_vel_unit) and forwards them to the robot as an SE2 velocity command.
    use_mobile_base: bool = False
    # Unit of the theta.vel action, sent and recorded: "deg/s" (LeRobot's
    # convention) or "rad/s", for datasets and policies made with plugin 0.3.x or
    # the whole-body branch. The RB-Y1 VR teleoperators follow this option;
    # LeRobot's keyboard / gamepad base teleop always sends deg/s.
    theta_vel_unit: str = theta_vel.DEG_PER_S

    # Include joint velocities / torques in observation_features
    use_velocity: bool = False
    use_torque: bool = False

    # Include the wrist force/torque sensor readings (right_ft.* / left_ft.*,
    # force in N and torque in Nm, raw sensor-frame values) for each enabled arm
    use_ft_sensor: bool = False

    # Map of camera name -> CameraConfig. Defaults to no cameras (the
    # RealSense layout in _default_cameras() is a commented-out template);
    # pass an explicit dict to enable cameras.
    cameras: dict[str, CameraConfig] = field(default_factory=_default_cameras)

    # ════════════════════════════════════════════════════════════════════
    # Joint mode (action_mode="joint") — JointPosition / JointImpedance
    # ════════════════════════════════════════════════════════════════════

    # Each command carries a minimum_time (s): the robot takes at least this
    # long to reach the target. At the beginning of a session it is ramped
    # linearly from joint_startup_min_time down to joint_min_time over
    # joint_startup_ramp_duration seconds, so the follower converges smoothly
    # to the first target instead of snapping to it. Set the duration to 0.0
    # to disable the ramp.
    # joint_min_time is also the minimum_time of the mobile-base velocity
    # command, in both action modes.
    joint_startup_ramp_duration: float = 5.0
    joint_startup_min_time: float = 5.0
    joint_min_time: float = 0.07
    # Start the ramp (and joint_impedance_torso_hold) anew after every
    # ready-pose motion. False: only the first action after connect does.
    joint_startup_ramp_after_ready_pose: bool = True

    # Velocity / acceleration limits are read from the URDF dynamics model at
    # connect() time. This factor multiplies ALL joints' URDF acceleration
    # limits: the raw values are very conservative; 30x is the SDK default
    # for real-time teleoperation responsiveness.
    joint_acceleration_limit_scale: float = 30.0

    # Low-pass cutoff (Hz) of the JointPosition controller, set on the robot
    # for the session by configure() (core parameter
    # joint_position_command.cutoff_frequency; restored on disconnect). It is
    # set in every mode, but only affects JointPosition commands: joint mode
    # without impedance, and the ready-pose motion.
    joint_position_cutoff_frequency: float = 5.0

    # ── JointImpedance (use_joint_impedance=True) ──────────────────────
    # When True, joint actions are sent as JointImpedance commands instead of
    # JointPosition, yielding compliant behaviour.
    use_joint_impedance: bool = False

    # Joint mode without use_torso: hold the torso with JointImpedance (torso
    # gains below) where it is at the first action after connect / ready pose.
    joint_impedance_torso_hold: bool = False

    # Joint stiffness (Nm/rad) and torque limit (Nm). The arm values apply to
    # both arms; the torso values are used when use_torso=True.
    # Higher stiffness -> stiffer, lower -> more compliant.
    # The arm stiffness follows the inertia each joint moves, so it is larger
    # towards the base: arm_0..3 give a natural frequency of about 3.5 Hz,
    # arm_4..5 about 6 Hz and arm_6 about 5 Hz in the ready pose.
    # The arm is stiff and its compliance comes from the torque limit: the
    # limit bounds the impedance torque only (gravity compensation is added
    # on top), so it is the most a joint pushes back when it is held away
    # from its target. arm_4..5 need 8 Nm and arm_6 4 Nm to follow the target
    # at all (about twice their friction). arm_6 values are in real N·m and
    # need a core with the corrected arm_6 torque constant (0.0414 N·m/A); an
    # older core reports and commands arm_6 torque at twice the real value, so
    # there they act as half (148 -> 74 N·m/rad, 4 -> 2 N·m). The torso torque
    # limits are the joint effort limits of the robot's URDF.
    joint_impedance_torso_stiffness: List[float] = field(default_factory=lambda: [400.0] * 6)
    joint_impedance_torso_torque_limit: List[float] = field(
        default_factory=lambda: [270.0, 270.0, 270.0, 120.0, 120.0, 120.0]
    )
    joint_impedance_arm_stiffness: List[float] = field(
        default_factory=lambda: [1075.0, 990.0, 580.0, 265.0, 190.0, 205.0, 148.0]
    )
    joint_impedance_arm_torque_limit: List[float] = field(
        default_factory=lambda: [30.0, 30.0, 25.0, 18.0, 8.0, 8.0, 4.0]
    )
    # Stiffness of one arm; None = joint_impedance_arm_stiffness.
    joint_impedance_right_arm_stiffness: List[float] | None = None
    joint_impedance_left_arm_stiffness: List[float] | None = None

    # Damping ratio zeta (> 0) applied to all joints. The RB-Y1 controller
    # computes D = zeta * (sqrt(M) sqrt(K) + sqrt(K) sqrt(M)) from the mass
    # matrix M and stiffness K, i.e. 2 * zeta * sqrt(m * k) per joint, so
    # 1.0 is critical damping (no overshoot); values below 1.0 respond faster
    # but overshoot (about 5 % at 0.7), values above 1.0 are overdamped.
    # The same convention applies to every *_damping_ratio below.
    joint_impedance_damping_ratio: float = 1.0
    # Damping ratio of the torso; None = joint_impedance_damping_ratio.
    joint_impedance_torso_damping_ratio: float | None = None

    # Multiply the wrist joint (last joint of each arm) velocity limit by
    # this factor. Only applied with use_joint_impedance=True, where the wrist
    # needs higher velocity headroom. (SDK example uses 10x.)
    joint_impedance_wrist_velocity_limit_scale: float = 10.0

    # ════════════════════════════════════════════════════════════════════
    # EE mode (action_mode="ee") — CartesianImpedance
    # The torso, right arm and left arm each run their own solver.
    # ════════════════════════════════════════════════════════════════════

    # The Cartesian commands use
    #   minimum_time = <action period> * ee_min_time_factor,
    # so the robot reaches each target just as the next one arrives.
    # With ee_auto_action_period=True the period is measured from the interval
    # between send_action calls (moving average; pauses such as episode saving
    # are ignored; kept within 0.01-0.2 s), so it follows --fps / the policy
    # rate. ee_action_period (s) is then only the starting value, used for the
    # first command and after a ready-pose motion. With False, ee_action_period
    # is used as a fixed period (the behaviour of plugin 0.3.0).
    ee_auto_action_period: bool = True
    ee_action_period: float = 1 / 15
    ee_min_time_factor: float = 1.02

    # Cartesian commands keep holding for this long (s) if the stream stalls.
    ee_hold_time: float = 1.0

    # When a new EE target jumps further than these thresholds from the
    # previous one (e.g. the teleoperator re-latched after the robot was
    # reset), set_reset_reference is sent so the solver re-references to
    # the robot's actual state instead of chasing the jump violently.
    ee_reset_position_threshold: float = 0.1   # metres
    ee_reset_rotation_threshold: float = 0.5   # radians

    # ── Torso solver ───────────────────────────────────────────────────
    ee_torso_stiffness: List[float] = field(default_factory=lambda: [1700.0] * 6)
    ee_torso_torque_limit: List[float] = field(default_factory=lambda: [600.0] * 6)
    ee_torso_damping_ratio: float = 1.0
    ee_torso_joint_limits: JointLimits = field(
        default_factory=lambda: dict(DEFAULT_TORSO_JOINT_LIMITS)
    )
    # add_target limits: (linear velocity m/s, angular velocity rad/s,
    # linear acceleration m/s^2, angular acceleration rad/s^2).
    ee_torso_target_gains: Tuple[float, float, float, float] = TORSO_TARGET_GAINS

    # ── Arm solvers (the same gains drive both arms) ───────────────────
    # Joint stiffness and torque limit: the same values as joint impedance
    # (joint_impedance_arm_stiffness / _torque_limit above).
    ee_arm_stiffness: List[float] = field(
        default_factory=lambda: [1075.0, 990.0, 580.0, 265.0, 190.0, 205.0, 148.0]
    )
    ee_arm_torque_limit: List[float] = field(
        default_factory=lambda: [30.0, 30.0, 25.0, 18.0, 8.0, 8.0, 4.0]
    )
    ee_arm_damping_ratio: float = 1.0
    ee_arm_target_gains: Tuple[float, float, float, float] = ARM_TARGET_GAINS
    ee_right_arm_joint_limits: JointLimits = field(
        default_factory=lambda: dict(DEFAULT_RIGHT_ARM_JOINT_LIMITS)
    )
    ee_left_arm_joint_limits: JointLimits = field(
        default_factory=lambda: dict(DEFAULT_LEFT_ARM_JOINT_LIMITS)
    )

    # ── Arm nullspace ──────────────────────────────────────────────────
    ee_null_right_arm_deg: List[float] = field(
        default_factory=lambda: list(DEFAULT_NULL_RIGHT_DEG)
    )
    ee_null_left_arm_deg: List[float] = field(
        default_factory=lambda: list(DEFAULT_NULL_LEFT_DEG)
    )
    ee_nullspace_weight: List[float] = field(
        default_factory=lambda: [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0]
    )
    ee_nullspace_stiffness: float = 0.2
    ee_nullspace_damping_ratio: float = 1.0

    # ════════════════════════════════════════════════════════════════════
    # Whole-body mode (action_mode="wholebody") — CartesianImpedance over
    # torso + both arms in one solver. minimum_time, the action period and
    # the reference-reset thresholds are shared with EE mode (ee_* above).
    # ════════════════════════════════════════════════════════════════════

    # Joint stiffness / torque limit for the 20 body joints [torso | right | left].
    wb_stiffness: List[float] = field(default_factory=lambda: list(WB_STIFFNESS))
    wb_torque_limit: List[float] = field(default_factory=lambda: list(WB_TORQUE_LIMIT))
    # None leaves the controller default.
    wb_damping_ratio: float | None = None
    wb_joint_limits: JointLimits = field(default_factory=lambda: dict(WB_JOINT_LIMITS))
    wb_torso_target_gains: Tuple[float, float, float, float] = WB_TORSO_TARGET_GAINS
    wb_arm_target_gains: Tuple[float, float, float, float] = WB_ARM_TARGET_GAINS
    # Weight of the arm_0..2 nullspace joint targets from the action, per arm
    # (the torso and arm_3..6 get weight 0). Stiffness / damping are the SDK's
    # k_p / k_d.
    wb_nullspace_weight: List[float] = field(default_factory=lambda: list(WB_NULLSPACE_WEIGHT))
    wb_nullspace_stiffness: float = 0.2
    wb_nullspace_damping: float = 0.2
    # Body and head commands keep holding for this long (s) if the stream stalls.
    wb_hold_time: float = 0.5

    # ════════════════════════════════════════════════════════════════════
    # Mobile base (use_mobile_base=True) — SE2Velocity
    # ════════════════════════════════════════════════════════════════════

    # The base keeps the last commanded velocity for this long (s) after the
    # action stream stops (e.g. while lerobot-record saves an episode), then
    # decelerates to a stop. Keep it short: it is how far the base coasts.
    mobile_base_hold_time: float = 0.5
    # Base velocity commands are clamped to these limits: m/s for the x/y
    # speed, rad/s for yaw (the SDK's unit; theta.vel actions are deg/s by default, so
    # the default 1.4 rad/s is about 80 deg/s). The defaults are the rby1_vr
    # joystick maximum.
    mobile_base_max_linear_velocity: float = 0.6
    mobile_base_max_angular_velocity: float = 1.4
    # Optional SE2 acceleration limits (m/s^2, rad/s^2); None = controller default.
    mobile_base_linear_acceleration_limit: float | None = None
    mobile_base_angular_acceleration_limit: float | None = None

    # ════════════════════════════════════════════════════════════════════
    # Robot profile (dataset <-> inference consistency)
    # See lerobot_robot_rby1.profile and the README "Keeping robots consistent".
    # ════════════════════════════════════════════════════════════════════
    # profile_out : write the robot profile here on connect, e.g.
    #               <dataset_root>/meta/rby1_profile.json while recording.
    #               None -> ~/.cache/rby1_lerobot/profiles/<time>.json.
    # profile_in  : reference profile to compare against on connect: a file,
    #               a dataset root, or a Hugging Face dataset repo id.
    # profile_mode: "check" (log differences; fail on feature / firmware
    #               version mismatches), "apply" (also adopt the profile's
    #               behaviour settings and core parameters for this session),
    #               or "off".
    # profile_force: when profile_out already holds a different profile, keep
    #               it and write a time-stamped extra profile instead of failing.
    profile_out: str | None = None
    profile_in: str | None = None
    profile_mode: str = "check"
    profile_force: bool = False

    # ════════════════════════════════════════════════════════════════════
    # Old option names, so commands written for earlier plugins keep working
    # ════════════════════════════════════════════════════════════════════
    # A given value is moved to the current field (it wins over that field)
    # and the old field is None again; robot profiles do not contain them.
    use_impedance: bool | None = _old_name("use_joint_impedance")
    torso_impedance: bool | None = _old_name("joint_impedance_torso_hold")
    startup_ramp_duration: float | None = _old_name("joint_startup_ramp_duration")
    startup_min_time: float | None = _old_name("joint_startup_min_time")

    # ------------------------------------------------------------------ #

    def __new__(cls, *args: Any, **kwargs: Any) -> "Rby1Config":
        # Remember which options were given: the others follow robot_defaults.
        config = super().__new__(cls)
        positional = [f.name for f in dataclasses.fields(cls) if not f.kw_only]
        config._given = {*positional[: len(args)], *kwargs}
        return config

    def __post_init__(self) -> None:
        super().__post_init__()
        for f in dataclasses.fields(self):
            current, value = f.metadata.get("renamed_to"), getattr(self, f.name)
            if current is not None and value is not None:
                logger.warning(f"--robot.{f.name} is now --robot.{current}; using {current}={value}.")
                setattr(self, current, value)
                setattr(self, f.name, None)
                self._given.add(current)
        # A robot type built on this one keeps its own value of an option that it redefines.
        bases = type(self).__mro__[: type(self).__mro__.index(Rby1Config)]
        redefined = {n for base in bases for n in vars(base).get("__annotations__", {}) if n in Rby1Config.__annotations__}
        for name, value in robot_defaults.defaults_for(type(self), self._given | redefined).items():
            setattr(self, name, value)
        if self.action_mode not in ("joint", "ee", "wholebody"):
            raise ValueError(
                'Rby1Config.action_mode must be "joint", "ee" or "wholebody", '
                f'got "{self.action_mode}".'
            )
        if self.action_mode == "wholebody" and not (
            self.use_torso and self.use_right_arm and self.use_left_arm
        ):
            raise ValueError(
                'Rby1Config.action_mode="wholebody" commands torso and both arms together: '
                "set use_torso=True, use_right_arm=True and use_left_arm=True."
            )
        if self.record_reset_gripper_wait < 0:
            raise ValueError(
                f"Rby1Config.record_reset_gripper_wait must be >= 0, got {self.record_reset_gripper_wait}."
            )
        if not 0.0 < self.gripper_max_open <= 1.0:
            raise ValueError(
                f"Rby1Config.gripper_max_open must be in (0, 1], got {self.gripper_max_open}."
            )
        if not self.gripper_position_torque > 0:
            raise ValueError(
                f"Rby1Config.gripper_position_torque must be > 0, got {self.gripper_position_torque}."
            )
        if self.theta_vel_unit not in theta_vel.UNITS:
            raise ValueError(
                f'Rby1Config.theta_vel_unit must be "deg/s" or "rad/s", got "{self.theta_vel_unit}".'
            )
        if self.use_head and self.action_mode != "wholebody":
            raise ValueError('Rby1Config.use_head is only supported with action_mode="wholebody".')
        for name in ("mobile_base_linear_acceleration_limit", "mobile_base_angular_acceleration_limit",
                     "wb_damping_ratio"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValueError(f"Rby1Config.{name} must be > 0 or None, got {value}.")
        if self.profile_mode not in ("check", "apply", "off"):
            raise ValueError(
                f'Rby1Config.profile_mode must be "check", "apply" or "off", got "{self.profile_mode}".'
            )
        if self.model.strip().lower() not in ("a", "m", "auto"):
            raise ValueError(
                f'Rby1Config.model must be "a", "m" or "auto", got "{self.model}" '
                '(the upper-body "ub" model is not supported).'
            )
        if self.version.strip().lower() not in ("auto", "", "1.0", "1.1", "1.2", "1.3"):
            raise ValueError(
                'Rby1Config.version must be "auto" or one of "1.0"/"1.1"/"1.2"/"1.3", '
                f'got "{self.version}".'
            )
        if self.joint_impedance_torso_hold and (self.action_mode != "joint" or self.use_torso):
            raise ValueError(
                "Rby1Config.joint_impedance_torso_hold holds a torso the action does not command: "
                'it needs action_mode="joint" and use_torso=False.'
            )
        for name in (
            # The controller rejects commands with a non-positive damping ratio.
            "joint_impedance_damping_ratio", "ee_torso_damping_ratio",
            "ee_arm_damping_ratio", "ee_nullspace_damping_ratio",
            "joint_position_cutoff_frequency", "ee_action_period", "ee_hold_time",
            "mobile_base_hold_time", "mobile_base_max_linear_velocity",
            "mobile_base_max_angular_velocity", "wb_hold_time", "wb_nullspace_stiffness",
            "wb_nullspace_damping",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"Rby1Config.{name} must be > 0, got {getattr(self, name)}.")
        torso_damping = self.joint_impedance_torso_damping_ratio
        if torso_damping is not None and not torso_damping > 0:
            raise ValueError(f"Rby1Config.joint_impedance_torso_damping_ratio must be > 0, got {torso_damping}.")
        for name, expected in (
            ("joint_impedance_torso_stiffness", TORSO_DOF),
            ("joint_impedance_torso_torque_limit", TORSO_DOF),
            ("joint_impedance_arm_stiffness", ARM_DOF),
            ("joint_impedance_arm_torque_limit", ARM_DOF),
            ("ee_torso_stiffness", TORSO_DOF),
            ("ee_torso_torque_limit", TORSO_DOF),
            ("ee_arm_stiffness", ARM_DOF),
            ("ee_arm_torque_limit", ARM_DOF),
            ("ee_null_right_arm_deg", ARM_DOF),
            ("ee_null_left_arm_deg", ARM_DOF),
            ("ee_nullspace_weight", ARM_DOF),
            ("wb_stiffness", TOTAL_BODY_DOF),
            ("wb_torque_limit", TOTAL_BODY_DOF),
            ("wb_nullspace_weight", WB_NULL_DOF),
            # Optional ones: None is not checked.
            ("ready_body_deg", TOTAL_BODY_DOF),
            ("ready_head_deg", HEAD_DOF),
            ("joint_impedance_right_arm_stiffness", ARM_DOF),
            ("joint_impedance_left_arm_stiffness", ARM_DOF),
        ):
            value = getattr(self, name)
            if value is not None and len(value) != expected:
                raise ValueError(f"Rby1Config.{name} must have length {expected}, got {len(value)}.")
