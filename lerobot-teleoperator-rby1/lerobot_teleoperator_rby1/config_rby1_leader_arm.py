from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from lerobot.teleoperators.config import TeleoperatorConfig

from .constants import (
    ARM_DOF,
    SUPPORTED_LEADER_VERSIONS,
    TORSO_DOF,
    leader_torso_target_for_version,
)
from .leader_arm_model import LEADER_ARM_MODEL_CHOICES, LeaderArmSettings, leader_arm_settings

_LEADER_DOF = 2 * ARM_DOF  # 14


@TeleoperatorConfig.register_subclass("rby1_leader_arm")
@dataclass
class Rby1LeaderArmConfig(TeleoperatorConfig):
    """Configuration for the RB-Y1 leader arm (physical master arm) teleoperator.

    The leader arm is a 14-DOF device (7 per arm) with per-hand trigger
    and button.  Joint positions are read from the leader arm's Dynamixel
    servos and returned directly as the teleoperator action — following
    LeRobot convention where the teleoperator does NOT send commands to
    the robot itself.
    """

    # ── Leader arm device ─────────────────────────────────────────────
    # Which leader arm is attached: "leader_arm" (original wrist),
    # "leader_arm_ypr" (YPR wrist) or "auto". "auto" asks rby1-sdk with the
    # robot's reported model and version (v1.3 / v1.4 robots of any model ship
    # with the YPR wrist leader arm, every other robot with leader_arm); without robot
    # information it is leader_arm (with a warning). With an rby1-sdk older
    # than the leader_arm_ypr model, a robot that ships with it is refused
    # before 12V. An explicit value works on any robot.
    leader_arm_model: str = "auto"
    # Directory holding <model>/model.urdf, searched before the rby1-sdk
    # package, an rby1-sdk source checkout and ~/rby1-sdk/models.
    leader_arm_models_dir: str | None = None
    # Path to the leader arm URDF itself (gravity compensation); wins over
    # $RBY1_LEADER_ARM_MODEL, leader_arm_models_dir and the search above. The
    # model it is for comes from leader_arm_model, or (with "auto") from its
    # folder name, else <mimic> joints mean leader_arm_ypr.
    leader_arm_model_path: str | None = None

    # RB-Y1 firmware version this leader arm is paired with. Selects the
    # version-specific init (ready) pose; v1.3 differs from v1.2 in the wrist
    # configuration. Must match the follower robot's resolved version.
    version: str = "1.2"

    # Leader arm control callback frequency in Hz.
    control_frequency: float = 100.0

    # ── 12V power (leader-arm Dynamixel supply) ──────────────────────
    # lerobot-teleoperate connects the teleoperator BEFORE the robot, so
    # Rby1.connect()'s power_on(".*") has not run yet. Power the 12V rail
    # here so the Dynamixel bus answers initialize().
    auto_power_on_12v: bool = True
    # Address of the follower robot. Used for the 12V rail above and to read
    # the robot's joint limits (below); the connections are closed again
    # before connect() returns.
    robot_address: str = "192.168.30.1:50051"
    connect_timeout_sec: float = 3.0

    # ── Robot joint limits ────────────────────────────────────────────
    # connect() reads the joint position limits from the robot at
    # `robot_address` (its URDF, so they match the model and version) and
    # get_action() clips the arm targets to them. The recorded action is the
    # teleoperator's output, so it must not exceed what the robot accepts.
    # True: connect() fails when the limits cannot be read.
    # False: a warning only, and the arm targets are output unclipped -- for
    # using the leader arm without a robot.
    require_robot_joint_limits: bool = True

    # ── Joint group selection ─────────────────────────────────────────
    # Must match the corresponding flags in Rby1Config so that
    # action_features are consistent between teleoperator and robot.
    use_torso: bool = False
    use_right_arm: bool = True
    use_left_arm: bool = True

    # The leader arm has no torso joints. With use_torso=True it outputs this
    # fixed torso target (degrees, torso_0..5) on every action, so the robot
    # holds the torso there and the dataset records it. None -> the torso of
    # the robot's ready pose for `version`. If the robot's torso is elsewhere
    # when teleoperation starts, it moves to this target during the robot's
    # startup ramp (Rby1Config.joint_startup_min_time). connect() rejects a
    # target outside the robot's torso joint limits.
    torso_target_deg: List[float] | None = None

    # Enable gripper control via trigger buttons on the leader arm.
    use_gripper: bool = True
    # Per-side gripper switches (only used when use_gripper=True). Must match
    # Rby1Config.use_right_gripper / use_left_gripper: a side whose arm or
    # gripper is off emits no <side>_gripper_0.pos action.
    use_right_gripper: bool = True
    use_left_gripper: bool = True

    # ── Initialisation trajectory ─────────────────────────────────────
    # Duration (seconds) for the smooth cosine interpolation from the
    # current leader arm pose to the init pose on connect().
    init_duration: float = 5.0

    # Init (ready) pose for each side in degrees.
    # When left as None, connect() derives it from the follower robot's ready
    # pose for `version` (see leader_init_pose_for_version), with the wrist
    # offset subtracted so the robot lands exactly on its ready pose. It must
    # lie inside the leader arm URDF's joint limits, or connect() fails before
    # the 12V rail is switched on.
    right_init_q_deg: List[float] | None = None
    left_init_q_deg: List[float] | None = None

    # ── Leader arm joint limits (14 DOF, degrees) ─────────────────────
    # Indices 0-6: right arm, 7-13: left arm. None -> the default of the
    # leader arm model (see leader_arm_model.LEADER_ARM_MODEL_DEFAULTS).
    # Leader frame (what the leader arm reads). At connect() they are
    # intersected with the robot's limits shifted back by the wrist offset
    # (robot = leader + offset on joint 6), so the barrier starts where the
    # robot target would be clipped. leader_arm: joint 6 (indices 6, 13) is
    # -260..80 (R) / -80..260 (L), the v1.2 robot limit (+-170 deg) minus the
    # wrist offset (R +90, L -90), so the leader covers the robot's full
    # range; its servos run in current control mode, which reports multi-turn
    # positions, so bounds past +-180 deg are valid. leader_arm_ypr: the YPR
    # wrist range, joint 5 +-50 and joint 6 +-85 deg.
    min_q_deg: List[float] | None = None
    max_q_deg: List[float] | None = None

    # ── Leader arm torque / safety parameters ─────────────────────────
    # Maximum torque applied per joint (Nm).
    torque_limit: List[float] = field(
        default_factory=lambda: [4.0, 4.0, 4.0, 4.0, 1.5, 1.5, 1.5] * 2
    )

    # Viscous friction-compensation gain per joint (Nm per rad/s). The control
    # loop adds +viscous_gain * qdot, i.e. torque in the direction of motion
    # that cancels joint friction (as in rby1-sdk example 35). It is not
    # damping: larger values make the arm feel lighter and eventually unstable.
    viscous_gain: List[float] = field(
        default_factory=lambda: [0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.002] * 2
    )

    # Barrier gain at joint limits (Nm/rad).
    joint_limit_barrier: float = 1.5

    # Scaling factor for gravity compensation torque when the arm is in
    # free (current-control) mode (button pressed).
    gravity_comp_scale: float = 0.4

    # ── Button press ──────────────────────────────────────────────────
    # While the button is released the arm is held with `torque_limit` only,
    # so it can be pushed away from the target it outputs. When the button is
    # then pressed, the output moves to the arm's real joint angles at this
    # speed (deg/s per joint) instead of in one step, and follows the arm
    # directly once it has caught up.
    resync_speed_deg_s: float = 60.0

    # ── Wrist offset (leader → robot mapping) ────────────────────────
    # Mechanical zero-offset for the last joint of each arm (degrees).
    # Leader-arm reads 0 → robot receives +offset. None -> the leader arm
    # model's: R +90 / L -90 for leader_arm, 0 / 0 for leader_arm_ypr.
    right_wrist_offset_deg: float | None = None
    left_wrist_offset_deg: float | None = None

    # ── Gripper trigger ───────────────────────────────────────────────
    # Raw trigger range is [0, gripper_trigger_max].
    # Normalised to 0.0–1.0 for the action dict.
    gripper_trigger_max: float = 1000.0
    # Gripper action of a fully opened trigger: 0.5 opens the gripper halfway.
    # Closed stays 0.0. The action and the dataset hold the reduced value; a
    # robot with its own Rby1Config.gripper_max_open scales it once more.
    gripper_max_open: float = 1.0

    # ── Startup ───────────────────────────────────────────────────────
    # Seconds to wait after starting the control loop for the leader arm
    # to reach the ready pose before returning from connect().
    startup_wait_time: float = 5.0

    # ── Shutdown ──────────────────────────────────────────────────────
    # On disconnect() the leader arm first moves to its zero position (all
    # joints 0 deg: the arms hang down), with a peak joint speed of
    # `return_speed_deg_s`, and the control loop stops after that. The robot
    # does not follow this motion: no action is read during it. False stops
    # the control loop where the arm is.
    return_to_zero_on_disconnect: bool = True
    return_speed_deg_s: float = 30.0

    # Record this teleoperator's config in the robot profile file (use the
    # same path as --robot.profile_out, e.g. <dataset_root>/meta/rby1_profile.json).
    # It is stored under "teleop" for reproducibility and never compared.
    profile_out: str | None = None

    # ------------------------------------------------------------------ #

    def __post_init__(self) -> None:
        version = self.version.strip()
        if version not in SUPPORTED_LEADER_VERSIONS:
            raise ValueError(
                f"Rby1LeaderArmConfig.version must be one of "
                f"{SUPPORTED_LEADER_VERSIONS}, got {self.version!r}."
            )
        self.version = version

        model = (self.leader_arm_model or "").strip().lower()
        if model not in LEADER_ARM_MODEL_CHOICES:
            raise ValueError(
                f"Rby1LeaderArmConfig.leader_arm_model must be one of "
                f"{LEADER_ARM_MODEL_CHOICES}, got {self.leader_arm_model!r}."
            )
        self.leader_arm_model = model
        if self.leader_arm_models_dir is not None and not self.leader_arm_models_dir.strip():
            self.leader_arm_models_dir = None

        if self.torso_target_deg is None:
            self.torso_target_deg = leader_torso_target_for_version(version)
        self._check_len("torso_target_deg", self.torso_target_deg, TORSO_DOF)

        # The rest of the model-dependent values are filled by settings_for() at connect(),
        # once "auto" is resolved.
        for name, expected in (
            ("right_init_q_deg", ARM_DOF),
            ("left_init_q_deg", ARM_DOF),
            ("min_q_deg", _LEADER_DOF),
            ("max_q_deg", _LEADER_DOF),
        ):
            if getattr(self, name) is not None:
                self._check_len(name, getattr(self, name), expected)
        self._check_len("torque_limit", self.torque_limit, _LEADER_DOF)
        self._check_len("viscous_gain", self.viscous_gain, _LEADER_DOF)
        if self.control_frequency <= 0:
            raise ValueError("control_frequency must be > 0")
        if not 0.0 < self.gripper_max_open <= 1.0:
            raise ValueError(f"gripper_max_open must be in (0, 1], got {self.gripper_max_open}.")
        if self.init_duration < 0:
            raise ValueError("init_duration must be >= 0")
        if self.resync_speed_deg_s <= 0:
            raise ValueError("resync_speed_deg_s must be > 0")
        if self.return_speed_deg_s <= 0:
            raise ValueError("return_speed_deg_s must be > 0")
        if self.connect_timeout_sec <= 0:
            raise ValueError("connect_timeout_sec must be > 0")

    def settings_for(self, model: str) -> LeaderArmSettings:
        """The settings for leader arm ``model``: every field left as None gets its default."""
        return leader_arm_settings(
            model,
            self.version,
            right_wrist_offset_deg=self.right_wrist_offset_deg,
            left_wrist_offset_deg=self.left_wrist_offset_deg,
            right_init_q_deg=self.right_init_q_deg,
            left_init_q_deg=self.left_init_q_deg,
            min_q_deg=self.min_q_deg,
            max_q_deg=self.max_q_deg,
        )

    @staticmethod
    def _check_len(name: str, value: List[float], expected: int) -> None:
        if len(value) != expected:
            raise ValueError(
                f"Rby1LeaderArmConfig.{name} must have length {expected}, got {len(value)}."
            )
