"""Dynamixel gripper driver for the RB-Y1.

:class:`Rby1Gripper` drives the two Dynamixel motors on ``/dev/rby1_gripper``
(ID 0 = right hand, ID 1 = left hand).  Positions are normalised so that
``0.0`` is fully open and ``1.0`` is fully closed; the physical encoder range
is discovered automatically by the homing sweep in :meth:`Rby1Gripper.connect`.

Either side can be left out (``Rby1Gripper(sides=("right",))``): its motor is
then never pinged, homed, read or commanded, so it may be absent or unpowered.
``max_open`` (0..1] narrows the open end: ``0.0`` then means that fraction of
the mechanical opening, measured from the closed limit.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .constants import (
    GRIPPER_BAUD_RATE,
    GRIPPER_HOMING_STEPS,
    GRIPPER_HOMING_TORQUE,
    GRIPPER_IDS,
    GRIPPER_PING_TIMEOUT_S,
    GRIPPER_POSITION_TORQUE,
)

logger = logging.getLogger(__name__)

# Index in the [right, left] position arrays; GRIPPER_IDS uses the same order.
SIDES: tuple[str, ...] = ("right", "left")


class Rby1Gripper:
    """Two Dynamixel gripper motors on ``/dev/rby1_gripper``.

    Motor ID 0 drives the right-hand gripper and ID 1 the left-hand gripper.
    Positions are normalised: ``0.0`` = fully open, ``1.0`` = fully closed.

    ``sides`` selects the motors in use. Position arrays keep the
    ``[right, left]`` shape; a side that is not in use reads ``0.0`` and its
    target is ignored.

    ``max_open`` limits how far the grippers open, as a fraction of the
    mechanical range found by homing (1.0 = the full range, 0.5 = half). The
    homing sweep itself still travels the full range once — that is how the
    range is measured — and then the grippers move to the limited open position.

    ``position_torque`` (Nm) limits the torque used to follow the targets.
    """

    def __init__(
        self,
        sides: tuple[str, ...] = SIDES,
        max_open: float = 1.0,
        position_torque: float = GRIPPER_POSITION_TORQUE,
    ) -> None:
        unknown = set(sides) - set(SIDES)
        if unknown or not sides:
            raise ValueError(f"Rby1Gripper sides must be a non-empty subset of {SIDES}, got {sides}.")
        if not 0.0 < max_open <= 1.0:
            raise ValueError(f"Rby1Gripper max_open must be in (0, 1], got {max_open}.")
        # Motor IDs in use (ID = index in SIDES: 0 = right, 1 = left).
        self._ids: list[int] = [GRIPPER_IDS[SIDES.index(side)] for side in SIDES if side in sides]
        self._max_open = float(max_open)
        self._position_torque = float(position_torque)
        self._bus = None
        # The motors share one serial line and the SDK does not lock it. A client may read the
        # positions in one thread while its control loop sends targets.
        self._bus_lock = threading.Lock()
        # Encoder values (radians) discovered during homing.
        self._open_rad: np.ndarray = np.zeros(2)
        self._close_rad: np.ndarray = np.zeros(2)
        self._homed: bool = False
        # Last successful normalised reading; returned when a bus read fails.
        self._last_positions: np.ndarray = np.zeros(2)
        self._read_failed_logged = False

    # ------------------------------------------------------------------ #
    #  Connection                                                          #
    # ------------------------------------------------------------------ #

    def connect(self) -> None:
        try:
            import rby1_sdk as rby
            import rby1_sdk.upc as upc
        except ImportError as e:
            raise ImportError(
                "rby1_sdk is required for Rby1Gripper. Install it from the RB-Y1 SDK."
            ) from e

        self._bus = rby.DynamixelBus(upc.GripperDeviceName)

        if not self._bus.open_port():
            raise RuntimeError(f"Failed to open gripper port: {upc.GripperDeviceName}")

        # Set the USB latency_timer to 1 ms (the 16 ms default caps the bus at ~20 Hz).
        upc.initialize_device(upc.GripperDeviceName)
        logger.info("Gripper USB latency_timer set to 1ms.")

        if not self._bus.set_baud_rate(GRIPPER_BAUD_RATE):
            raise RuntimeError("Failed to set gripper baud rate.")
        self._bus.set_torque_constant([1.0, 1.0])

        # The motors are powered from the tool-flange 12 V rail that the robot
        # switched on moments ago; a Dynamixel needs up to ~2 s to boot, so
        # retry the ping instead of failing on the first attempt.
        deadline = time.monotonic() + GRIPPER_PING_TIMEOUT_S
        for dev_id in self._ids:
            while not self._bus.ping(dev_id):
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"Gripper motor {dev_id} did not respond to ping within "
                        f"{GRIPPER_PING_TIMEOUT_S:.0f}s (check tool-flange 12 V, cable, motor ID; "
                        "run lerobot-robot-rby1/test_gripper.py)."
                    )
                time.sleep(0.2)

        self._home()
        logger.info(f"Rby1Gripper connected and homed ({', '.join(self._sides())}).")

    def disconnect(self) -> None:
        with self._bus_lock:
            if self._bus is not None:
                try:
                    self._bus.group_sync_write_torque_enable(
                        [(dev_id, 0) for dev_id in self._ids]
                    )
                except Exception:
                    pass
                self._bus = None
                self._homed = False
        logger.info("Rby1Gripper disconnected.")

    def _sides(self) -> list[str]:
        return [SIDES[GRIPPER_IDS.index(dev_id)] for dev_id in self._ids]

    # ------------------------------------------------------------------ #
    #  Homing                                                              #
    # ------------------------------------------------------------------ #

    def _home(self) -> None:
        """Sweep the motors in use to their mechanical limits to map the encoder range.

        direction 0 applies ``+GRIPPER_HOMING_TORQUE`` for ``GRIPPER_HOMING_STEPS``
        steps (~3 s); direction 1 applies the same torque in reverse.  The min /
        max encoder values seen over the full run define the open / closed range.

        This is a fixed-duration sweep (not stall detection): the step counter
        always advances so the motors never stay pressed against the closed limit
        indefinitely.
        """
        import rby1_sdk as rby

        def _set_mode(mode: int) -> None:
            self._bus.group_sync_write_torque_enable(
                [(dev_id, rby.DynamixelBus.TorqueDisable) for dev_id in self._ids]
            )
            self._bus.group_sync_write_operating_mode(
                [(dev_id, mode) for dev_id in self._ids]
            )
            self._bus.group_sync_write_torque_enable(
                [(dev_id, rby.DynamixelBus.TorqueEnable) for dev_id in self._ids]
            )

        logger.info(f"Homing grippers {self._sides()} (3 s per direction) ...")
        _set_mode(rby.DynamixelBus.CurrentControlMode)

        q = np.zeros(2, dtype=np.float64)
        min_q = np.full(2, np.inf)
        max_q = np.full(2, -np.inf)

        for direction in range(2):
            torque = GRIPPER_HOMING_TORQUE if direction == 0 else -GRIPPER_HOMING_TORQUE
            for _ in range(GRIPPER_HOMING_STEPS):
                self._bus.group_sync_write_send_torque(
                    [(dev_id, torque) for dev_id in self._ids]
                )
                rv = self._bus.group_fast_sync_read_encoder(self._ids)
                if rv is not None:
                    for dev_id, enc in rv:
                        q[dev_id] = enc
                min_q = np.minimum(min_q, q)
                max_q = np.maximum(max_q, q)
                time.sleep(0.1)

        # A motor not in use was never read: give it an empty (0, 0) range.
        unused = [i for i in range(len(SIDES)) if GRIPPER_IDS[i] not in self._ids]
        min_q[unused] = 0.0
        max_q[unused] = 0.0

        # Stop the homing current and switch to position control.
        self._bus.group_sync_write_send_torque(
            [(dev_id, 0.0) for dev_id in self._ids]
        )
        _set_mode(rby.DynamixelBus.CurrentBasedPositionControlMode)
        self._bus.group_sync_write_send_torque(
            [(dev_id, self._position_torque) for dev_id in self._ids]
        )

        # Both motors read low encoder = OPEN, high encoder = CLOSED (verified
        # on hardware; encoder direction is per-robot — cf. GRIPPER_DIRECTION
        # in SDK example 35), so no per-side mirroring is applied.
        # max_open < 1 moves the open end towards the closed limit.
        self._close_rad = max_q.copy()
        self._open_rad = max_q - self._max_open * (max_q - min_q)
        self._homed = True
        if self._max_open < 1.0:
            # The sweep ends at the mechanical open limit: go to the limited one.
            self.set_positions(np.zeros(2))

        # Sanity check: warn if a side did not travel a meaningful distance.
        for i, side in enumerate(SIDES):
            if i in unused:
                continue
            span = abs(self._close_rad[i] - self._open_rad[i])
            if span < 0.01:
                logger.warning(
                    f"[Gripper] {side} motor range is very small ({span:.4f} rad). "
                    "Homing may not have reached the physical limits."
                )
            else:
                logger.info(
                    f"[Gripper] {side} (ID={i}): "
                    f"open_rad={self._open_rad[i]:.4f}, "
                    f"close_rad={self._close_rad[i]:.4f}, "
                    f"span={span:.4f} rad"
                    + (f" (limited to {self._max_open:.0%} of the mechanical range)"
                       if self._max_open < 1.0 else "")
                )

    # ------------------------------------------------------------------ #
    #  I/O                                                                 #
    # ------------------------------------------------------------------ #

    def set_positions(self, normalized: np.ndarray) -> None:
        """Send goal positions to the motors in use.

        Parameters
        ----------
        normalized : np.ndarray, shape (2,)
            ``[right, left]`` in ``[0.0 = open, 1.0 = closed]``.
        """
        if not self._homed:
            return
        normalized = np.clip(normalized, 0.0, 1.0)
        target_rad = self._open_rad + normalized * (self._close_rad - self._open_rad)
        logger.debug(
            f"[Gripper] set_positions: normalized={normalized.round(3)}, "
            f"target_rad={target_rad.round(4)}"
        )
        with self._bus_lock:
            if self._bus is None:  # disconnected meanwhile
                return
            self._bus.group_sync_write_send_position(
                [(dev_id, float(target_rad[dev_id])) for dev_id in self._ids]
            )

    def get_positions(self) -> np.ndarray:
        """Read the current normalised positions.

        Returns
        -------
        np.ndarray, shape (2,)
            ``[right, left]`` in ``[0.0 = open, 1.0 = closed]``. When the bus
            read fails (no reply or a missing motor) the last good reading is
            returned, so callers that hold "the current position" do not
            command the grippers open.
        """
        if not self._homed:
            return np.zeros(2)
        with self._bus_lock:
            if self._bus is None:  # disconnected meanwhile
                return self._last_positions.copy()
            result = self._bus.group_fast_sync_read_encoder(self._ids)
        enc_map = {dev_id: enc for dev_id, enc in result} if result is not None else {}
        if any(dev_id not in enc_map for dev_id in self._ids):
            if not self._read_failed_logged:
                logger.warning("Gripper encoder read failed; using the last good position.")
                self._read_failed_logged = True
            return self._last_positions.copy()
        self._read_failed_logged = False
        # A side not in use keeps its open (0.0) encoder value.
        current_rad = self._open_rad.copy()
        for dev_id in self._ids:
            current_rad[dev_id] = enc_map[dev_id]

        span = self._close_rad - self._open_rad
        # Guard against a zero span if homing failed to find a range.
        safe_span = np.where(np.abs(span) > 1e-6, span, 1.0)
        self._last_positions = np.clip((current_rad - self._open_rad) / safe_span, 0.0, 1.0)
        return self._last_positions.copy()
