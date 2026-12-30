"""LeRobot Robot interface for the Rainbow Robotics RB-Y1.

Implements the :class:`lerobot.robots.robot.Robot` abstract class so the RB-Y1
can be used with the standard LeRobot tools (data collection, teleoperation,
imitation-learning inference).

Joint layout (Model A and Model M; Model M shown, 26-DOF)::

    wheel_fr/fl/rr/rl   mobility            (excluded from obs/action)
    torso_0 .. torso_5  torso, 6 DOF        (obs + action with use_torso)
    right_arm_0 .. _6   right arm, 7 DOF    (obs + action)
    left_arm_0 .. _6    left arm, 7 DOF     (obs + action)
    head_0, head_1      head                (excluded from obs/action)
    + two Dynamixel gripper motors (right=0, left=1) on /dev/rby1_gripper

The two arm grippers are exposed as normalised scalars; see
:class:`~lerobot_robot_rby1.gripper.Rby1Gripper` for the hardware convention
(0.0 = open, 1.0 = closed) and the dataset convention used in observations and
actions (1.0 = open, 0.0 = closed).

Action modes
------------
``action_mode="joint"`` (default): actions are joint positions (radians) for
the enabled arms, executed as joint position / impedance commands.

``action_mode="ee"``: actions are end-effector poses in the base frame
(``torso_ee.* / right_ee.* / left_ee.*``, position in metres plus a rotation
vector in radians — the LeRobot EE convention) executed via the onboard
Cartesian impedance solver.  This is the mode produced by the
``rby1_vr`` teleoperator.

``action_mode="wholebody"``: the three EE poses plus per-tick nullspace joint
targets for the shoulder joints (``<arm>_0..2.null``) and, with ``use_head``,
the head joints (``head_0/1.pos``), executed by a single Cartesian impedance
solver over the torso and both arms. The observation is joint positions only. This is the mode produced by the ``rby1_vr_wholebody``
teleoperator (Meta Quest body + hand tracking).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np

from lerobot.cameras import make_cameras_from_configs
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from . import command_builders as cb
from . import model_probe
from . import profile as rprofile
from . import robot_defaults, theta_vel
from .action_period import ActionPeriodEstimator
from .config_rby1 import (
    READY_HEAD,
    READY_LEFT,
    READY_POSE,
    READY_RIGHT,
    Rby1Config,
    ready_pose_for_version,
)
from .constants import (
    ALL_JOINT_NAMES,
    BASE_VEL_NAMES,
    HEAD_NAMES,
    LEFT_ARM_NAMES,
    LEFT_EE_NAMES,
    LEFT_FT_NAMES,
    LEFT_NULL_NAMES,
    NULL_SUFFIX,
    POS_SUFFIX,
    RIGHT_ARM_NAMES,
    RIGHT_EE_NAMES,
    RIGHT_FT_NAMES,
    RIGHT_NULL_NAMES,
    TORSO_EE_NAMES,
    TORSO_NAMES,
    with_pos_suffix,
)
from .gripper import SIDES as GRIPPER_SIDES
from .gripper import Rby1Gripper
from .record_phase import RECORD, RESET, record_phase

logger = logging.getLogger(__name__)

# Action modes driven by the Cartesian impedance solver (EE observations, FK).
_CARTESIAN_MODES = ("ee", "wholebody")

# Link indices for forward kinematics, matching the order of the link list
# passed to ``make_state`` in connect() (EE-pose observations, EE mode only).
_FK_LINKS = ["base", "link_torso_5", "link_right_arm_6", "link_left_arm_6"]
_IDX_BASE, _IDX_TORSO_5, _IDX_RIGHT_ARM_6, _IDX_LEFT_ARM_6 = range(4)


class Rby1(Robot):
    """LeRobot Robot implementation for the Rainbow Robotics RB-Y1 (Model A and M).

    Observation features
    --------------------
    * Joint positions (radians) for each enabled group: ``torso_0..5.pos``
      (only when ``use_torso``), ``right_arm_0..6.pos``, ``left_arm_0..6.pos``.
      The ``.pos`` suffix follows the LeRobot convention and is what
      ``lerobot-rollout`` filters the policy state on.
    * Gripper positions (normalised, 1.0 = open) for each enabled arm:
      ``right_gripper_0.pos`` / ``left_gripper_0.pos``.
    * Optional ``<joint>.vel`` and ``<joint>.torque`` channels for the 20 body
      joints when ``use_velocity`` / ``use_torque`` are set.
    * Optional wrist F/T readings ``<side>_ft.{fx,fy,fz,tx,ty,tz}`` (N / Nm)
      for each enabled arm when ``use_ft_sensor`` is set.
    * One ``(H, W, 3)`` image per configured camera.

    Action features
    ---------------
    In joint mode, joint positions (radians) for the enabled groups -- the
    torso when ``use_torso`` is set, then the arms -- plus the enabled grippers.
    In EE mode (``action_mode="ee"``), end-effector poses
    (``<group>_ee.x/y/z/wx/wy/wz``) for each enabled group — including the
    torso when ``use_torso`` is set — plus the enabled grippers.

    Example
    -------
    >>> cfg = Rby1Config(address="192.168.30.1:50051")
    >>> robot = Rby1(cfg)
    >>> robot.connect()
    >>> obs = robot.get_observation()
    >>> robot.send_action(obs)   # replicate the current pose
    >>> robot.disconnect()
    """

    config_class = Rby1Config
    name = "rby1"
    # hold() re-sends the last applied targets (base velocity zeroed), so
    # lerobot's rollout can hold the robot in every action mode, including EE
    # and mobile-base configs that the generic position hold rejects.
    supports_command_hold = True
    # lerobot-record (>= 0.7.1) stores what send_action() returns instead of the
    # teleop action: the targets after joint-limit, gripper and base clamping,
    # every action key in the action's units. These are commands, not measurements.
    record_sent_action = True

    def __init__(self, config: Rby1Config) -> None:
        super().__init__(config)
        self._config = config
        theta_vel.set_robot_unit(config.theta_vel_unit)  # for this process's VR teleoperator
        # lerobot rollout (>= 0.7.0) only position-holds robots whose
        # actions are all position targets; the EE and mobile-base modes are not.
        self.supports_position_hold = (
            config.action_mode == "joint" and not config.use_mobile_base
        )
        self._robot = None
        self._model = None
        self._stream = None
        self._gripper: Rby1Gripper | None = None
        self._q_lower: np.ndarray | None = None
        self._q_upper: np.ndarray | None = None
        self._max_qdot: np.ndarray | None = None
        self._max_qddot: np.ndarray | None = None
        self._is_connected: bool = False
        self.cameras = make_cameras_from_configs(config.cameras)
        # Timestamp of the first send_action() call; the startup ramp begins
        # from that moment (None until the first command is sent).
        self._action_start_time: float | None = None
        self._torso_hold: np.ndarray | None = None
        # EE mode: last commanded Cartesian targets (None = next command
        # resets the impedance reference) and nullspace arm targets.
        self._last_ee_targets: cb.CartesianTargets | None = None
        # Measured interval between EE actions (see ee_auto_action_period).
        self._ee_period = ActionPeriodEstimator(config.ee_action_period)
        self._clock = time.monotonic
        # The action send_action() last applied (as returned), for hold().
        self._last_sent: dict[str, float] | None = None
        # lerobot-record phase seen by the last send_action(), and whether the
        # robot is parked at the ready pose for the reset phase
        # (ready_on_record_reset).
        self._record_phase: str | None = None
        self._parked: bool = False
        self._null_right: np.ndarray = np.deg2rad(config.ee_null_right_arm_deg)
        self._null_left: np.ndarray = np.deg2rad(config.ee_null_left_arm_deg)
        # Profile: reference loaded from profile_in, and functions that undo
        # session-only core parameter changes on disconnect.
        self._reference_profile: dict[str, Any] | None = None
        self._pid_gains: dict[str, Any] | None = None
        self._restore_fns: list[Any] = []
        # EE mode: dynamics model + FK state for end-effector observations.
        self._dyn_robot: Any = None
        self._fk_state: Any = None
        # Resolved model / version (set at connect() — possibly via auto-probe)
        # and the version-specific ready pose selected from them.
        self._resolved_model: str | None = None
        self._resolved_version: str | None = None
        self._ready_body: np.ndarray = READY_POSE
        self._ready_right: np.ndarray = READY_RIGHT
        self._ready_left: np.ndarray = READY_LEFT
        self._ready_head: np.ndarray = READY_HEAD

    # ------------------------------------------------------------------ #
    #  Properties                                                          #
    # ------------------------------------------------------------------ #

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @is_connected.setter
    def is_connected(self, value: bool) -> None:
        self._is_connected = value

    @property
    def is_calibrated(self) -> bool:
        # RB-Y1 uses absolute encoders - no calibration required.
        return True

    # ------------------------------------------------------------------ #
    #  Features                                                            #
    # ------------------------------------------------------------------ #

    @property
    def _motors_ft(self) -> dict[str, type]:
        names: list[str] = []
        if self._config.action_mode == "wholebody":
            # Torso + both arms are always on in this mode (config check).
            names = TORSO_EE_NAMES + RIGHT_EE_NAMES + LEFT_EE_NAMES + RIGHT_NULL_NAMES + LEFT_NULL_NAMES
            if self._config.use_head:
                names += [f"{n}{POS_SUFFIX}" for n in HEAD_NAMES]
            return {name: float for name in names}
        if self._config.action_mode == "ee":
            # EE poses for each enabled group (incl. the torso, which is
            # commanded by the Cartesian solver in this mode).
            if self._config.use_torso:
                names += TORSO_EE_NAMES
            if self._config.use_right_arm:
                names += RIGHT_EE_NAMES
            if self._config.use_left_arm:
                names += LEFT_EE_NAMES
            return {name: float for name in names}
        # Joint mode: same order as the observation (torso, right arm, left arm).
        if self._config.use_torso:
            names += TORSO_NAMES
        if self._config.use_right_arm:
            names += RIGHT_ARM_NAMES
        if self._config.use_left_arm:
            names += LEFT_ARM_NAMES
        return {f"{name}{POS_SUFFIX}": float for name in names}

    @property
    def _obs_joint_names(self) -> list[str]:
        """Bare joint names behind the observation channels.

        The ``.pos`` / ``.vel`` / ``.torque`` keys are all built from this list.
        """
        names: list[str] = []
        if self._config.use_torso:
            names += TORSO_NAMES
        if self._config.use_right_arm:
            names += RIGHT_ARM_NAMES
        if self._config.use_left_arm:
            names += LEFT_ARM_NAMES
        return names

    @property
    def _obs_ft(self) -> dict[str, type]:
        names = list(self._obs_joint_names)
        if self._config.use_head:
            names += HEAD_NAMES
        return {f"{name}{POS_SUFFIX}": float for name in names}

    @property
    def _gripper_sides(self) -> tuple[str, ...]:
        """Gripper sides in use: their arm and their switch are on.

        The one rule for both the hardware (flange power, homing, reads and
        commands) and the observation / action keys, so a side not in use may
        have no gripper at all.
        """
        cfg = self._config
        if not cfg.use_gripper:
            return ()
        return tuple(
            side
            for side, arm, gripper in (
                ("right", cfg.use_right_arm, cfg.use_right_gripper),
                ("left", cfg.use_left_arm, cfg.use_left_gripper),
            )
            if arm and gripper
        )

    @property
    def _gripper_ft(self) -> dict[str, type]:
        return {f"{side}_gripper_0{POS_SUFFIX}": float for side in self._gripper_sides}

    @property
    def _base_ft(self) -> dict[str, type]:
        if not self._config.use_mobile_base:
            return {}
        return {name: float for name in BASE_VEL_NAMES}

    @property
    def _ee_obs_ft(self) -> dict[str, type]:
        # In EE mode the observation additionally exposes the end-effector
        # pose of each enabled group (computed via forward kinematics).
        # Whole-body mode keeps the state to the joint positions: the EE poses
        # are their forward kinematics (redundant), and without them the state
        # stays within 32 dimensions (20 body + 2 head + 2 grippers = 24).
        if self._config.action_mode != "ee":
            return {}
        names: list[str] = []
        if self._config.use_torso:
            names += TORSO_EE_NAMES
        if self._config.use_right_arm:
            names += RIGHT_EE_NAMES
        if self._config.use_left_arm:
            names += LEFT_EE_NAMES
        return {name: float for name in names}

    @property
    def _ft_sensor_ft(self) -> dict[str, type]:
        """F/T keys, right arm first: force x, y, z, then torque x, y, z.

        A subclass may rename them (the SpaceMouse plugin's ``rby1_ft`` does);
        the readings are filled in this order.
        """
        if not self._config.use_ft_sensor:
            return {}
        names: list[str] = []
        if self._config.use_right_arm:
            names += RIGHT_FT_NAMES
        if self._config.use_left_arm:
            names += LEFT_FT_NAMES
        return {name: float for name in names}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (
                self._config.cameras[cam].height,
                self._config.cameras[cam].width,
                3,
            )
            for cam in self.cameras
        }

    @property
    def observation_features(self) -> dict[str, Any]:
        features: dict[str, Any] = {**self._obs_ft, **self._gripper_ft}
        if self._config.use_velocity:
            for name in self._obs_joint_names:
                features[f"{name}.vel"] = float
        if self._config.use_torque:
            for name in self._obs_joint_names:
                features[f"{name}.torque"] = float
        features.update(self._ee_obs_ft)
        features.update(self._ft_sensor_ft)
        features.update(self._cameras_ft)
        return features

    @property
    def action_features(self) -> dict[str, Any]:
        return {**self._motors_ft, **self._gripper_ft, **self._base_ft}

    # ------------------------------------------------------------------ #
    #  Connection                                                          #
    # ------------------------------------------------------------------ #

    def connect(self, calibrate: bool = True) -> None:  # noqa: ARG002
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")

        try:
            import rby1_sdk as rby
        except ImportError as e:
            raise ImportError("rby1_sdk is required. Install it from the RB-Y1 SDK.") from e

        logger.info(f"Connecting to RB-Y1 at {self._config.address} ...")
        for line in robot_defaults.describe():
            logger.info(f"Option defaults from {line}")

        for option, keys in (("use_torque", ".torque"), ("use_ft_sensor", "_ft.*")):
            if getattr(self._config, option):
                logger.warning(
                    f"{option}=True: lerobot-rollout keeps only .pos / .vel state "
                    f"features, so the {keys} channels recorded here are dropped at "
                    "rollout time and a policy trained on this dataset will see a "
                    "different state dimension."
                )

        # 0. Resolve the model and firmware version. When either is "auto" this
        #    probes the robot via rby1-sdk; the version selects the ready pose.
        self._resolved_model, self._resolved_version = model_probe.resolve_model_version(
            self._config.model,
            self._config.version,
            self._config.address,
            self._config.connect_timeout_sec,
        )
        (
            self._ready_body,
            self._ready_right,
            self._ready_left,
            self._ready_head,
        ) = ready_pose_for_version(self._resolved_version)
        if self._config.ready_body_deg is not None:
            self._ready_body = np.deg2rad(np.asarray(self._config.ready_body_deg, dtype=np.float64))
        if self._config.ready_head_deg is not None:
            self._ready_head = np.deg2rad(np.asarray(self._config.ready_head_deg, dtype=np.float64))
        if self._resolved_model not in ("a", "m"):
            raise RuntimeError(
                f"RB-Y1 model '{self._resolved_model}' is not supported (only Model A and M)."
            )
        logger.info(
            f"Using RB-Y1 model='{self._resolved_model}' "
            f"version='{self._resolved_version}'."
        )

        # 0b. Compare against the reference profile before touching the robot:
        #     feature / firmware-version mismatches fail here; with
        #     profile_mode="apply" the behaviour settings are adopted.
        self._check_reference_config()

        # Any failure part-way (e.g. the gripper ping) rolls back what was
        # already set up: control manager, tool-flange power, stream, cameras.
        try:
            # 1. Create and connect.
            self._robot = rby.create_robot(self._config.address, self._resolved_model)
            if not self._robot.connect():
                raise ConnectionError(
                    f"Failed to connect to RB-Y1 at {self._config.address}."
                )

            # 2. Power and servo on — skipped when already on.
            #    Only the rails that are off are powered on: power_on(".*")
            #    re-commands every rail, and a power-state change while the
            #    control manager is Enabled (e.g. left enabled by a previous
            #    session) raises a MajorFault that cuts the 48 V / 24 V rails.
            power_names = [p.name for p in self._robot.get_robot_info().power_infos]
            off_rails = [n for n in power_names if not self._robot.is_power_on(f"^{n}$")]
            # Left enabled by an earlier session (see also step 3).
            cm_state = self._robot.get_control_manager_state()
            inherited_enabled = cm_state.state == rby.ControlManagerState.State.Enabled
            if off_rails:
                if inherited_enabled:
                    logger.warning(
                        f"Control manager is Enabled while {off_rails} are off; "
                        "disabling it before power on."
                    )
                    if not self._disable_control_manager(cancel_running=True):
                        raise RuntimeError("Failed to disable the RB-Y1 control manager before power on.")
                logger.info(f"Powering on RB-Y1 rails {off_rails} ...")
                if not self._robot.power_on("|".join(f"^{n}$" for n in off_rails)):
                    raise RuntimeError(f"Failed to power on RB-Y1 rails {off_rails}.")
            else:
                logger.info("RB-Y1 power already on; skipping power_on.")
            if not self._robot.is_servo_on(".*"):
                logger.info("Servo on RB-Y1 joints ...")
                if not self._robot.servo_on(".*"):
                    raise RuntimeError("Failed to servo on RB-Y1 motors.")
            else:
                logger.info("RB-Y1 servos already on; skipping servo_on.")

            # 3. Clear faults and enable the control manager.
            cm_state = self._robot.get_control_manager_state()
            if cm_state.state in (
                rby.ControlManagerState.State.MajorFault,
                rby.ControlManagerState.State.MinorFault,
            ):
                logger.warning(f"Clearing RB-Y1 control manager fault (state={cm_state.state}) ...")
                if not self._robot.reset_fault_control_manager():
                    logger.warning("reset_fault_control_manager() returned False.")
            if cm_state.state == rby.ControlManagerState.State.Enabled:
                # Left enabled by an earlier session: the PID gains below need
                # Idle, and the enable below then applies this session's mode.
                inherited_enabled = True
                logger.info("RB-Y1 control manager is already enabled; disabling it to read the PID gains.")
                self._disable_control_manager(cancel_running=True)
            # The joint drivers' PID gains belong in the profile, and the core
            # serves them only while the control manager is Idle: read them now.
            self._pid_gains = rprofile.read_pid_gains(self._robot)
            # The Cartesian modes run the impedance solver at teleop speeds and
            # need the unlimited mode (as the VR teleoperator previously used).
            unlimited = self._config.unlimited_mode
            if unlimited is None:
                unlimited = self._config.action_mode in _CARTESIAN_MODES
            self._robot.enable_control_manager(unlimited_mode_enabled=unlimited)
            cm_state = self._robot.get_control_manager_state()
            if cm_state.state != rby.ControlManagerState.State.Enabled:
                hint = (
                    " It was left enabled by an earlier session and was re-enabled here; enabling"
                    " without the unlimited mode is refused while a joint is outside its limits"
                    " (an EE-mode session runs unlimited): move it back inside them."
                    if inherited_enabled and not unlimited
                    else ""
                )
                raise RuntimeError(
                    "RB-Y1 control manager is not Enabled after enable_control_manager() "
                    f"(state={cm_state.state}); check the robot's fault log.{hint}"
                )

            # 4. Cache the model (joint index arrays) and the URDF position /
            #    velocity / acceleration limits from the dynamics model.
            self._model = self._robot.model()
            dyn_model = self._robot.get_dynamics()
            dyn_state = dyn_model.make_state([], self._model.robot_joint_names)
            self._q_lower = np.asarray(dyn_model.get_limit_q_lower(dyn_state), dtype=np.float64)
            self._q_upper = np.asarray(dyn_model.get_limit_q_upper(dyn_state), dtype=np.float64)
            self._max_qdot = dyn_model.get_limit_qdot_upper(dyn_state)
            self._max_qddot = dyn_model.get_limit_qddot_upper(dyn_state)
            # The wrist (last arm joint) needs extra velocity headroom in impedance mode.
            if self._config.use_joint_impedance:
                scale = self._config.joint_impedance_wrist_velocity_limit_scale
                self._max_qdot[self._model.right_arm_idx[-1]] *= scale
                self._max_qdot[self._model.left_arm_idx[-1]] *= scale
            logger.info(
                f"URDF limits loaded: max_qdot range=[{self._max_qdot.min():.2f}, "
                f"{self._max_qdot.max():.2f}] rad/s, max_qddot range=["
                f"{self._max_qddot.min():.2f}, {self._max_qddot.max():.2f}] rad/s^2 "
                f"(acc scale={self._config.joint_acceleration_limit_scale}x)"
            )

            # 4b. In EE mode, prepare a forward-kinematics state so the observation
            #     can report the end-effector pose of each group.
            if self._config.action_mode in _CARTESIAN_MODES:
                self._dyn_robot = dyn_model
                self._fk_state = dyn_model.make_state(
                    _FK_LINKS, self._model.robot_joint_names
                )

            # 5. Open the command stream (priority=1). This stream owns the arms,
            #    the gripper and the mobile base for both teleoperation (the
            #    teleoperator only produces actions) and replay / policy inference.
            self._stream = self._robot.create_command_stream(priority=1)
            self._last_ee_targets = None

            # 6. Power the tool flanges and home the Dynamixel grippers of the
            #    sides in use; a side not in use is left unpowered and untouched.
            sides = self._gripper_sides
            if sides:
                for side in sides:
                    self._robot.set_tool_flange_output_voltage(side, 12)
                time.sleep(0.5)  # allow the capacitors to stabilise
                self._gripper = Rby1Gripper(
                    sides,
                    max_open=self._config.gripper_max_open,
                    position_torque=self._config.gripper_position_torque,
                )
                self._gripper.connect()
            else:
                logger.info("No gripper in use - skipping flange power and gripper init.")
            if self._config.use_gripper:
                for side in set(GRIPPER_SIDES) - set(sides):
                    logger.info(f"{side.capitalize()} gripper not in use (its arm or use_{side}_gripper is off).")

            # 7. Connect cameras.
            for cam in self.cameras.values():
                cam.connect()

            self._is_connected = True
            self.configure()
            self._snapshot_profile()
            logger.info(f"{self} connected.")

            # 8. Move to the ready pose before inference begins.
            if self._config.move_to_ready_on_connect:
                self.move_to_ready_pose()
        except BaseException:
            logger.error("RB-Y1 connect failed; releasing what was set up.")
            self._teardown()
            raise

    def disconnect(self) -> None:
        if not self.is_connected:
            return
        self._teardown()
        logger.info(f"{self} disconnected.")

    def _teardown(self) -> None:
        """Release everything connect() set up; each step is best-effort so one
        failure does not leave the control manager enabled or the flanges on."""
        self._record_phase = None
        self._parked = False

        def attempt(step: str, fn) -> None:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"RB-Y1 disconnect: {step} failed: {exc}")

        if self._gripper is not None:
            attempt("gripper disconnect", self._gripper.disconnect)
            self._gripper = None

        for cam in self.cameras.values():
            if cam.is_connected:
                attempt(f"camera {cam} disconnect", cam.disconnect)

        # Undo session-only core parameter changes (profile apply, cutoff).
        for restore in reversed(self._restore_fns):
            attempt("restore core parameters", restore)
        self._restore_fns = []

        if self._robot is not None:
            # Cancel the command stream before disabling the control manager:
            # the core refuses to disable while its command is still active,
            # which it stays for a moment after the cancel (the disable waits).
            if self._stream is not None:
                attempt("cancel command stream", self._stream.cancel)
            attempt("disable control manager", lambda: self._disable_control_manager(cancel_running=False))
            for side in self._gripper_sides:
                attempt(
                    f"{side} tool-flange power off",
                    lambda side=side: self._robot.set_tool_flange_output_voltage(side, 0),
                )
            attempt("robot disconnect", self._robot.disconnect)
            self._robot = None

        self._model = None
        self._stream = None
        self._q_lower = None
        self._q_upper = None
        self._max_qdot = None
        self._max_qddot = None
        self._is_connected = False
        self._action_start_time = None
        self._torso_hold = None
        self._last_ee_targets = None
        self._last_sent = None
        self._dyn_robot = None
        self._fk_state = None
        self._resolved_model = None
        self._resolved_version = None

    def _disable_control_manager(self, *, cancel_running: bool, timeout_sec: float = 2.0) -> bool:
        """Bring an enabled control manager to Idle; True if it is Idle.

        The core refuses to disable while a command is executing (and logs an
        error on the robot), so the disable waits until it has ended.
        ``cancel_running``: at connect a running command belongs to an earlier
        client and is cancelled first, as move_to_ready_pose() would do next
        anyway. At disconnect the command stream was just cancelled, and its
        command ends a moment later on its own.
        """
        import rby1_sdk as rby

        cm = rby.ControlManagerState
        state = self._robot.get_control_manager_state()
        if cancel_running and state.state == cm.State.Enabled and state.control_state != cm.ControlState.Idle:
            logger.warning(f"RB-Y1 control manager is executing a command ({state.control_state}); cancelling it.")
            self._robot.cancel_control()
        deadline = time.monotonic() + timeout_sec
        while (
            state.state == cm.State.Enabled
            and state.control_state != cm.ControlState.Idle
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
            state = self._robot.get_control_manager_state()
        if state.state == cm.State.Idle:
            return True
        if state.state == cm.State.Enabled and state.control_state == cm.ControlState.Idle:
            if self._robot.disable_control_manager():
                return True
            state = self._robot.get_control_manager_state()
        logger.warning(
            "RB-Y1 control manager could not be disabled "
            f"(state={state.state}, control_state={state.control_state})."
        )
        return False

    def move_to_ready_pose(
        self,
        minimum_time: float = 5.0,
        hold_time: float = 1.0,
        body_position: np.ndarray | None = None,
        head_position: np.ndarray | None = None,
    ) -> None:
        """Move the robot to a joint-position pose (the ready pose by default).

        Called automatically at the end of :meth:`connect` when
        ``config.move_to_ready_on_connect`` is True, so the robot is in a safe,
        known configuration before inference begins.

        Parameters
        ----------
        minimum_time : float
            Minimum trajectory duration in seconds.
        hold_time : float
            Control hold time in seconds.
        body_position, head_position : np.ndarray | None
            Override targets; default to the constant ready pose / head pitch.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        try:
            import rby1_sdk as rby
        except ImportError as e:
            raise ImportError("rby1_sdk is required.") from e

        logger.info("Moving to ready pose ...")
        try:
            ctrl_state = self._robot.get_control_manager_state().control_state
            if ctrl_state != rby.ControlManagerState.ControlState.Idle:
                logger.info(f"Ready pose: control state is {ctrl_state}; cancelling the running control.")
                self._robot.cancel_control()
                time.sleep(1.0)

            if not self._robot.wait_for_control_ready(1000):
                raise RuntimeError("wait_for_control_ready timed out")

            target_body = (
                self._ready_body_target() if body_position is None
                else np.asarray(body_position, dtype=np.float64)
            )
            target_head = (
                self._ready_head if head_position is None
                else np.asarray(head_position, dtype=np.float64)
            )

            cbc = cb.build_ready_pose_command(
                rby, target_body, target_head, minimum_time, hold_time
            )
            logger.info(f"Ready pose: sending the joint-position command ({minimum_time:.1f} s).")
            self._robot.send_command(rby.RobotCommandBuilder().set_command(cbc)).get()
            logger.info("Ready pose reached.")

            # Re-create the command stream so inference can start immediately.
            # The next EE command must reset the impedance reference (the
            # robot likely moved away from the previously commanded target).
            self._stream = self._robot.create_command_stream(priority=1)
            self._last_ee_targets = None
            self._last_sent = None
            # Re-arm the startup ramp: the next teleop/policy target can be far
            # from the ready pose.
            if self._config.joint_startup_ramp_after_ready_pose:
                self._action_start_time = None
        except Exception as exc:
            # Callers (connect, scripts) must not carry on as if the robot were
            # at the ready pose.
            raise RuntimeError(f"RB-Y1 move_to_ready_pose failed: {exc}") from exc

    def _ready_body_target(self) -> np.ndarray:
        """The ready pose; with ``ready_pose_enabled_arms_only`` a disabled arm keeps its measured position."""
        target = np.array(self._ready_body, dtype=np.float64)
        if self._config.ready_pose_enabled_arms_only:
            position = np.asarray(self._robot.get_state().position, dtype=np.float64)
            right = len(TORSO_NAMES)
            left = right + len(RIGHT_ARM_NAMES)
            if not self._config.use_right_arm:
                target[right:left] = position[self._model.right_arm_idx]
            if not self._config.use_left_arm:
                target[left:] = position[self._model.left_arm_idx]
        return target

    # ------------------------------------------------------------------ #
    #  Calibration / configuration                                         #
    # ------------------------------------------------------------------ #

    def calibrate(self) -> None:
        # RB-Y1 uses absolute encoders; no software calibration needed.
        pass

    def configure(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        # Low-pass filter on joint position commands to reduce jitter. Set for
        # this session only (write_db=False) and restored on disconnect, so the
        # robot's stored value is left alone.
        name = "joint_position_command.cutoff_frequency"
        cutoff = float(self._config.joint_position_cutoff_frequency)
        previous = self._robot.get_parameter(name)
        if self._robot.set_parameter(name, json.dumps(cutoff), write_db=False):
            self._restore_fns.append(
                lambda: self._robot.set_parameter(name, previous, write_db=False)
            )
            logger.info(f"RB-Y1 configured: {name}={cutoff:g} Hz (was {previous}).")
        else:
            logger.warning(f"RB-Y1 rejected {name}={cutoff:g}.")

    # ------------------------------------------------------------------ #
    #  Robot profile                                                       #
    # ------------------------------------------------------------------ #

    def _check_reference_config(self) -> None:
        """Compare the config with profile_in before connecting (feature errors fail)."""
        cfg = self._config
        self._reference_profile = None
        if not cfg.profile_in or cfg.profile_mode == "off":
            return
        path = rprofile.resolve_profile_source(cfg.profile_in)
        ref = rprofile.load_profile(path)
        self._reference_profile = ref
        current = rprofile.build_profile(
            cfg,
            robot={"model": self._resolved_model, "version": self._resolved_version},
            version=self._resolved_version,
        )
        diffs = [
            d for d in rprofile.diff_profiles(ref, current)
            if d.key.startswith(("robot_config", "robot.model", "robot.version"))
        ]
        errors = [d for d in diffs if d.severity == rprofile.ERROR]
        if errors:
            raise ValueError(
                f"RB-Y1 config does not match the profile {path} (the policy's observation/"
                f"action layout or joint meaning would differ):\n{rprofile.format_diffs(errors)}"
            )
        if cfg.profile_mode == "apply":
            changed = rprofile.apply_robot_config(cfg, ref)
            if changed:
                logger.warning(f"profile apply: config fields taken from {path}: {', '.join(changed)}")
                self._null_right = np.deg2rad(cfg.ee_null_right_arm_deg)
                self._null_left = np.deg2rad(cfg.ee_null_left_arm_deg)
                self._ee_period = ActionPeriodEstimator(cfg.ee_action_period)
        elif diffs:
            logger.warning(f"RB-Y1 config differs from the profile {path}:\n{rprofile.format_diffs(diffs)}")

    def _snapshot_profile(self) -> None:
        """Compare the live robot with profile_in, apply core parameters, write profile_out."""
        cfg = self._config
        live_params = rprofile.read_core_parameters(self._robot)
        ref = self._reference_profile
        if ref is not None and cfg.profile_mode == "apply":
            self._restore_fns.append(rprofile.apply_core_parameters(self._robot, ref, live_params))
            live_params = rprofile.read_core_parameters(self._robot)
        current = rprofile.build_profile(
            cfg,
            robot=rprofile.read_robot_section(
                self._robot, self._resolved_model, self._resolved_version, pid_gains=self._pid_gains
            ),
            core_parameters=live_params,
            version=self._resolved_version,
        )
        if ref is not None:
            diffs = [
                d for d in rprofile.diff_profiles(ref, current)
                if not d.key.startswith("robot_config")
            ]
            if diffs:
                logger.warning(f"RB-Y1 robot differs from the reference profile:\n{rprofile.format_diffs(diffs)}")
            else:
                logger.info("RB-Y1 robot matches the reference profile.")
        out = cfg.profile_out or rprofile.default_profile_path()
        written = rprofile.write_profile(out, current, force=cfg.profile_force)
        logger.info(f"RB-Y1 profile written to {written}.")

    # ------------------------------------------------------------------ #
    #  Observation                                                         #
    # ------------------------------------------------------------------ #

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        state = self._robot.get_state()
        model = self._model
        obs: dict[str, Any] = {}

        # Joint positions (and optional velocities / torques) per enabled group.
        self._read_group(obs, state.position, model, POS_SUFFIX)
        if self._config.use_head:
            head = np.asarray(state.position)[model.head_idx]
            for i, name in enumerate(HEAD_NAMES):
                obs[f"{name}{POS_SUFFIX}"] = float(head[i])
        if self._config.use_velocity:
            self._read_group(obs, state.velocity, model, ".vel")
        if self._config.use_torque:
            self._read_group(obs, state.torque, model, ".torque")

        # End-effector poses (EE mode): forward kinematics of the enabled groups.
        if self._ee_obs_ft:
            obs.update(self._ee_poses(state))

        # Wrist force/torque sensors (raw sensor-frame readings).
        if self._config.use_ft_sensor:
            self._read_ft_sensor(obs, state)

        # Grippers. Dataset convention is 1.0 = open, 0.0 = closed; Rby1Gripper
        # reports 0 = open, 1 = closed, so both sides are flipped here.
        if self._gripper is not None:
            gripper_pos = self._gripper.get_positions()  # [right, left], 0=open 1=closed
            for side in self._gripper_sides:
                obs[f"{side}_gripper_0{POS_SUFFIX}"] = 1.0 - float(gripper_pos[GRIPPER_SIDES.index(side)])

        # Cameras.
        for cam_key, cam in self.cameras.items():
            obs[cam_key] = cam.async_read()

        return obs

    def _read_group(
        self, obs: dict[str, Any], values: np.ndarray, model: Any, suffix: str
    ) -> None:
        """Copy the enabled torso / arm joints of ``values`` into ``obs``.

        ``suffix`` is appended to each key (``".pos"`` for positions, ``".vel"``
        / ``".torque"`` for the optional channels).
        """
        if self._config.use_torso:
            torso = values[model.torso_idx]
            for i, name in enumerate(TORSO_NAMES):
                obs[f"{name}{suffix}"] = float(torso[i])
        if self._config.use_right_arm:
            right = values[model.right_arm_idx]
            for i, name in enumerate(RIGHT_ARM_NAMES):
                obs[f"{name}{suffix}"] = float(right[i])
        if self._config.use_left_arm:
            left = values[model.left_arm_idx]
            for i, name in enumerate(LEFT_ARM_NAMES):
                obs[f"{name}{suffix}"] = float(left[i])

    def _ee_poses(self, state: Any) -> dict[str, float]:
        """End-effector pose of each enabled group, keyed like the EE action.

        Cartesian modes only: runs forward kinematics on the measured joint
        positions and encodes each pose as ``<group>_ee.{x,y,z,wx,wy,wz}`` (the
        same rotvec convention as the EE action). EE mode exposes these in the
        observation; whole-body mode only uses them to hold the measured pose.
        """
        obs: dict[str, float] = {}
        if self._config.action_mode not in _CARTESIAN_MODES or self._fk_state is None:
            return obs
        self._fk_state.set_q(np.asarray(state.position, dtype=np.float64).copy())
        self._dyn_robot.compute_forward_kinematics(self._fk_state)
        if self._config.use_torso:
            torso_T = self._dyn_robot.compute_transformation(
                self._fk_state, _IDX_BASE, _IDX_TORSO_5
            )
            obs.update(cb.action_from_pose(torso_T, "torso_ee"))
        if self._config.use_right_arm:
            right_T = self._dyn_robot.compute_transformation(
                self._fk_state, _IDX_BASE, _IDX_RIGHT_ARM_6
            )
            obs.update(cb.action_from_pose(right_T, "right_ee"))
        if self._config.use_left_arm:
            left_T = self._dyn_robot.compute_transformation(
                self._fk_state, _IDX_BASE, _IDX_LEFT_ARM_6
            )
            obs.update(cb.action_from_pose(left_T, "left_ee"))
        return obs

    def _read_ft_sensor(self, obs: dict[str, Any], state: Any) -> None:
        """Add the wrist F/T readings of each enabled arm to ``obs``.

        Values are raw: no bias or gravity compensation.
        """
        sensors = []
        if self._config.use_right_arm:
            sensors.append(state.ft_sensor_right)
        if self._config.use_left_arm:
            sensors.append(state.ft_sensor_left)
        values = [float(v) for ft in sensors for v in (*ft.force, *ft.torque)]
        obs.update(zip(self._ft_sensor_ft, values, strict=True))

    # ------------------------------------------------------------------ #
    #  Action                                                              #
    # ------------------------------------------------------------------ #

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        try:
            import rby1_sdk as rby
        except ImportError as e:
            raise ImportError("rby1_sdk is required.") from e

        action = with_pos_suffix(action)
        if self._config.ready_on_record_reset:
            phase = record_phase()
            if phase != self._record_phase:
                logger.info(f"lerobot-record phase: {self._record_phase} -> {phase}.")
            if phase == RESET and self._record_phase == RECORD:
                self._park_for_record_reset()
            elif phase != RESET and self._parked:
                logger.info("Recording started: resuming control from the ready pose.")
                self._parked = False
            self._record_phase = phase
            if self._parked:
                # Parked: the control manager stays enabled and idle; actions
                # are dropped until the next episode starts recording.
                return {key: float(action[key]) for key in self.action_features if key in action}

        try:
            sent = self._dispatch_action(rby, action)
        except RuntimeError as e:
            if "expired" not in str(e).lower():
                raise
            # The stream expires when the command it carries has ended on the
            # robot, e.g. the base velocity command finished after its short
            # hold time during a stall in the action stream. Retry once on a
            # fresh stream; a second failure is fatal.
            logger.warning(f"Command stream expired ({e}); re-creating it and retrying once.")
            self._stream = self._robot.create_command_stream(priority=1)
            self._last_ee_targets = None  # force a reference reset on the retry
            sent = self._dispatch_action(rby, action)
        sent.update(self._send_gripper_action(action))
        if self._config.use_mobile_base:
            linear, angular = self._base_velocity_from_action(action)
            sent.update(
                {"x.vel": float(linear[0]), "y.vel": float(linear[1]), "theta.vel": theta_vel.from_rad(angular, self._config.theta_vel_unit)}
            )
        self._last_sent = dict(sent)
        return sent

    def _park_for_record_reset(self) -> None:
        """An episode just ended (lerobot-record): open the grippers, move to
        the ready pose once and leave the robot idle.

        Same sequence and end state as after :meth:`connect`: the motion is one
        blocking joint-position command; afterwards no command is streamed, so
        the control manager is enabled and idle until the next episode. A
        failure is logged, not raised — raising here would discard the episode
        that was just recorded (it is saved after the reset phase).
        """
        logger.info("Episode ended: opening the grippers and moving to the ready pose.")
        self._parked = True
        try:
            if self._config.use_gripper and self._gripper is not None:
                self._gripper.set_positions(np.zeros(2))  # hardware convention: 0 = open
                time.sleep(self._config.record_reset_gripper_wait)
            self.move_to_ready_pose()
            logger.info("Parked at the ready pose until the next episode starts recording.")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Return to the ready pose failed: {exc}. The robot stays where it is "
                         "until the next episode starts recording.")

    def hold(self) -> None:
        """Keep the last commanded pose and stop the base (lerobot command hold).

        Called by lerobot's rollout when no fresh action is available (remote
        inference starvation, RTC hold). Re-sends the targets ``send_action``
        last applied -- joint ``.pos`` / gripper targets, or the EE poses --
        with every base velocity set to zero. Before the first action the
        current joint positions are used, so the robot holds where it is.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self._last_sent is None:
            # No action yet: hold the measured pose. The observation carries
            # the joint .pos keys and, in EE mode, the FK end-effector poses
            # under the same keys as the actions.
            obs = self.get_observation()
            if self._config.action_mode == "wholebody":
                # The whole-body observation has no EE poses: compute them here.
                obs.update(self._ee_poses(self._robot.get_state()))
            target = {k: float(obs[k]) for k in self.action_features if k in obs}
            if self._config.action_mode == "wholebody":
                # Nullspace targets = the measured shoulder joints (hold the elbow).
                for null_key in RIGHT_NULL_NAMES + LEFT_NULL_NAMES:
                    joint = null_key.removesuffix(NULL_SUFFIX)
                    target[null_key] = float(obs[f"{joint}{POS_SUFFIX}"])
        else:
            target = dict(self._last_sent)
        for key in BASE_VEL_NAMES:
            if key in self.action_features:
                target[key] = 0.0
        self.send_action(target)

    def _dispatch_action(self, rby: Any, action: dict[str, Any]) -> dict[str, float]:
        if self._config.action_mode == "wholebody":
            return self._send_wholebody_action(rby, action)
        if self._config.action_mode == "ee":
            self._send_ee_action(rby, action)
            return {key: action[key] for key in self._motors_ft}
        return self._send_joint_action(rby, action)

    def _send_joint_action(self, rby: Any, action: dict[str, Any]) -> dict[str, float]:
        """Execute a joint-position action (``action_mode="joint"``).

        Returns the joint targets actually commanded (clipped to the robot's joint limits).
        """
        # Start the startup ramp on the first command (after connect() and the
        # ready-pose motion are complete).
        now = time.monotonic()
        if self._action_start_time is None:
            self._action_start_time = now
            logger.info(
                f"Startup ramp started: minimum_time decreases from "
                f"{self._config.joint_startup_min_time:.2f}s -> "
                f"{self._config.joint_min_time:.2f}s over "
                f"{self._config.joint_startup_ramp_duration:.1f}s."
            )
            if self._config.joint_impedance_torso_hold:
                position = np.asarray(self._robot.get_state().position, dtype=np.float64)
                self._torso_hold = position[self._model.torso_idx].copy()
                logger.info(f"Torso joint impedance hold at {np.degrees(self._torso_hold).round(1)} deg.")
        minimum_time = self._ramp_minimum_time(now)

        if self._config.use_joint_impedance:
            logger.debug(
                f"[impedance] arm stiffness={self._config.joint_impedance_arm_stiffness}, "
                f"torque_limit={self._config.joint_impedance_arm_torque_limit}, "
                f"torso stiffness={self._config.joint_impedance_torso_stiffness}, "
                f"torque_limit={self._config.joint_impedance_torso_torque_limit}, "
                f"damping={self._config.joint_impedance_damping_ratio}"
            )

        # Compose the per-tick command: enabled groups (held limbs are omitted)
        # plus the optional mobile-base velocity. Both ride the same priority-1
        # stream so they are applied atomically.
        body, has_body, sent = cb.build_body_command(
            rby,
            self._config,
            action,
            self._model,
            self._q_lower,
            self._q_upper,
            self._max_qdot,
            self._max_qddot,
            minimum_time,
            torso_hold=self._torso_hold,
        )
        cbc = rby.ComponentBasedCommandBuilder()
        if has_body:
            cbc.set_body_command(body)
        if self._config.use_mobile_base:
            # The base does not follow the arm startup ramp: a stop must take
            # effect at once, not after up to joint_startup_min_time.
            cbc.set_mobility_command(self._mobility_command(rby, action, self._config.joint_min_time))
        self._stream.send_command(
            rby.RobotCommandBuilder().set_command(cbc)
        )
        return sent

    def _send_ee_action(self, rby: Any, action: dict[str, Any]) -> None:
        """Execute an end-effector pose action (``action_mode="ee"``).

        Decodes the ``<group>_ee.*`` keys into SE3 targets and sends a
        Cartesian impedance command. When a target jumps further than the
        configured thresholds from the previous one (or this is the first
        command after connect / a ready-pose motion), ``set_reset_reference``
        re-references the solver to the robot's actual state.
        """
        cfg = self._config
        targets = cb.CartesianTargets(
            torso=cb.pose_from_action(action, "torso_ee")
            if cfg.use_torso else np.eye(4),
            right_arm=cb.pose_from_action(action, "right_ee")
            if cfg.use_right_arm else np.eye(4),
            left_arm=cb.pose_from_action(action, "left_ee")
            if cfg.use_left_arm else np.eye(4),
        )
        # minimum_time follows the rate the actions really arrive at. A new
        # stream or a ready-pose motion (no previous target) starts over from
        # the configured period.
        if self._last_ee_targets is None:
            self._ee_period.reset()
        period = self._ee_period.update(self._clock())
        if not cfg.ee_auto_action_period:
            period = cfg.ee_action_period
        reset = self._detect_ee_reset(targets)
        if reset.any:
            logger.info(
                f"EE reference reset (torso={reset.torso}, "
                f"right={reset.right_arm}, left={reset.left_arm})."
            )

        body = cb.build_ee_command(
            rby, cfg, targets, reset, self._null_right, self._null_left, period
        )
        cbc = rby.ComponentBasedCommandBuilder().set_body_command(body)
        if cfg.use_mobile_base:
            cbc.set_mobility_command(
                self._mobility_command(rby, action, cfg.joint_min_time)
            )
        self._stream.send_command(
            rby.RobotCommandBuilder().set_command(cbc)
        )
        self._last_ee_targets = targets

    def _send_wholebody_action(self, rby: Any, action: dict[str, Any]) -> dict[str, float]:
        """Execute a whole-body action (``action_mode="wholebody"``).

        Torso and both arm poses go to ONE Cartesian impedance solver, with the
        action's shoulder joint targets (arm_0..2) as its nullspace target (from
        the teleoperator's IK solution; they place the elbow). The head joints, when enabled,
        get a joint-position command clipped to the joint limits. Returns the
        commanded values keyed like ``action_features`` (head after clipping).
        """
        cfg = self._config
        targets = cb.CartesianTargets(
            torso=cb.pose_from_action(action, "torso_ee"),
            right_arm=cb.pose_from_action(action, "right_ee"),
            left_arm=cb.pose_from_action(action, "left_ee"),
        )
        # 20-DOF nullspace target; only the joints named in the action are
        # weighted, the rest (torso, arm_3..6) have weight 0 — value unused.
        null_body = np.array(self._ready_body, dtype=np.float64)
        for key in RIGHT_NULL_NAMES + LEFT_NULL_NAMES:
            null_body[ALL_JOINT_NAMES.index(key.removesuffix(NULL_SUFFIX))] = float(action[key])
        if self._last_ee_targets is None:
            self._ee_period.reset()
        period = self._ee_period.update(self._clock())
        if not cfg.ee_auto_action_period:
            period = cfg.ee_action_period
        reset = self._detect_ee_reset(targets)
        if reset.any:
            logger.info(
                f"Whole-body reference reset (torso={reset.torso}, "
                f"right={reset.right_arm}, left={reset.left_arm})."
            )

        sent = {key: float(action[key]) for key in self._motors_ft}
        body = cb.build_wholebody_command(rby, cfg, targets, reset.any, null_body, period)
        cbc = rby.ComponentBasedCommandBuilder().set_body_command(body)
        if cfg.use_head:
            idx = self._model.head_idx
            head = np.clip(
                [float(action[f"{n}{POS_SUFFIX}"]) for n in HEAD_NAMES],
                self._q_lower[idx], self._q_upper[idx],
            )
            sent.update({f"{n}{POS_SUFFIX}": float(v) for n, v in zip(HEAD_NAMES, head)})
            cbc.set_head_command(
                cb.build_head_command(rby, head, period * cfg.ee_min_time_factor, cfg.wb_hold_time)
            )
        if cfg.use_mobile_base:
            cbc.set_mobility_command(self._mobility_command(rby, action, cfg.joint_min_time))
        self._stream.send_command(rby.RobotCommandBuilder().set_command(cbc))
        self._last_ee_targets = targets
        return sent

    def _detect_ee_reset(self, targets: cb.CartesianTargets) -> cb.ResetFlags:
        """Flag components whose target jumped since the last command."""
        cfg = self._config
        last = self._last_ee_targets
        if last is None:
            return cb.ResetFlags(
                torso=cfg.use_torso,
                right_arm=cfg.use_right_arm,
                left_arm=cfg.use_left_arm,
            )
        return cb.ResetFlags(
            torso=cfg.use_torso and self._target_jumped(last.torso, targets.torso),
            right_arm=cfg.use_right_arm
            and self._target_jumped(last.right_arm, targets.right_arm),
            left_arm=cfg.use_left_arm
            and self._target_jumped(last.left_arm, targets.left_arm),
        )

    def _target_jumped(self, prev: np.ndarray, new: np.ndarray) -> bool:
        """True when two SE3 targets differ beyond the reset thresholds."""
        cfg = self._config
        dpos = float(np.linalg.norm(new[:3, 3] - prev[:3, 3]))
        dR = prev[:3, :3].T @ new[:3, :3]
        angle = float(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
        return (
            dpos > cfg.ee_reset_position_threshold
            or angle > cfg.ee_reset_rotation_threshold
        )

    def _send_gripper_action(self, action: dict[str, Any]) -> dict[str, float]:
        """Drive the Dynamixel grippers from the action dict.

        Action uses the dataset convention (1=open, 0=closed);
        Rby1Gripper.set_positions() expects the hardware convention
        (0=open, 1=closed). A gripper whose key is missing from the action
        holds its current position. Returns the commanded targets in the
        dataset convention, keyed like ``action_features``.
        """
        if self._gripper is None:
            return {}
        keys = {GRIPPER_SIDES.index(side): f"{side}_gripper_0{POS_SUFFIX}" for side in self._gripper_sides}
        if all(key in action for key in keys.values()):
            gripper_target = np.zeros(2)  # no reading needed; a side not in use is ignored
        else:
            gripper_target = np.asarray(self._gripper.get_positions(), dtype=np.float64).copy()
        for idx, key in keys.items():
            if key in action:
                gripper_target[idx] = 1.0 - float(action[key])
        # Clipped here, not only inside set_positions(), so the returned
        # targets are the ones applied (lerobot-record stores them).
        gripper_target = np.clip(gripper_target, 0.0, 1.0)
        self._gripper.set_positions(gripper_target)
        return {key: float(1.0 - gripper_target[idx]) for idx, key in keys.items()}

    def _base_velocity_from_action(self, action: dict[str, Any]) -> tuple[np.ndarray, float]:
        """SE2 base command from an action, clamped to the limits.

        The action has ``x.vel`` / ``y.vel`` in m/s and ``theta.vel`` in
        ``theta_vel_unit`` (deg/s, LeRobot's convention, by default); the result is
        in the SDK's units: linear xy in m/s, yaw rate in rad/s.
        """
        cfg = self._config
        linear = np.array(
            [action.get("x.vel", 0.0), action.get("y.vel", 0.0)], dtype=np.float64
        )
        speed = float(np.linalg.norm(linear))
        if speed > cfg.mobile_base_max_linear_velocity:
            linear *= cfg.mobile_base_max_linear_velocity / speed
        angular = float(
            np.clip(
                theta_vel.to_rad(action.get("theta.vel", 0.0), cfg.theta_vel_unit),
                -cfg.mobile_base_max_angular_velocity,
                cfg.mobile_base_max_angular_velocity,
            )
        )
        return linear, angular

    def _mobility_command(self, rby: Any, action: dict[str, Any], minimum_time: float) -> Any:
        linear, angular = self._base_velocity_from_action(action)
        cfg = self._config
        return cb.build_mobility_command(
            rby, linear, angular, minimum_time, hold_time=cfg.mobile_base_hold_time,
            linear_acceleration_limit=cfg.mobile_base_linear_acceleration_limit,
            angular_acceleration_limit=cfg.mobile_base_angular_acceleration_limit,
        )


    def _ramp_minimum_time(self, now: float) -> float:
        """Interpolate ``minimum_time`` from the startup value down to normal.

        A large per-command ``minimum_time`` slows the robot at the start of a
        session so it converges smoothly to the first target instead of snapping
        to it.  Returns ``joint_min_time`` immediately when the ramp is disabled.
        """
        cfg = self._config
        if cfg.joint_startup_ramp_duration <= 0.0:
            return cfg.joint_min_time
        elapsed = now - self._action_start_time
        progress = min(elapsed / cfg.joint_startup_ramp_duration, 1.0)
        minimum_time = cfg.joint_startup_min_time + progress * (
            cfg.joint_min_time - cfg.joint_startup_min_time
        )
        logger.debug(
            f"[ramp] elapsed={elapsed:.2f}s progress={progress:.3f} "
            f"min_time={minimum_time:.3f}s"
        )
        return minimum_time
