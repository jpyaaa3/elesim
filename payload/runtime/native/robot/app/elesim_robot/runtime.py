"""Lease-aware physical robot runtime and independent local safety monitor."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from elesim_protocol import (
    ControlU,
    Envelope,
    ImuModelDefinition,
    MotorTuningRequest,
    SimQ,
    motor_deg_to_sim_q,
    sim_q_to_motor_deg,
)
from elesim_protocol.payloads import validate_arm_path, validate_arm_stream
from elesim_robot.arm.dynamixel import (
    DXL_CURRENT_UNIT_MA,
    load_hardware,
    tick_to_deg_0_360,
)
from elesim_robot.config import HardwareConfig, SafetyConfig
from elesim_robot.go2.sport_api import sport_pose_api_id
from elesim_robot.imu.teensy import TeensyReader


@dataclass(frozen=True)
class ArmSnapshot:
    sampled_at: float
    ticks: dict[int, int]
    degrees: dict[int, float]
    currents_ma: dict[int, int]
    q: SimQ
    claw_load_permille: int | None = None


@dataclass
class ArmPath:
    """Lease-local upload metadata. Only the native controller keeps the points."""

    id: str
    count: int
    period_us: int
    received: int = 0
    consumed: int = 0
    state: str = "loading"
    expires_at: float = 0.

    @property
    def active(self) -> bool:
        return self.state in ("loading", "ready", "running")

    def refresh(self, hw, now: float) -> None:
        if not self.active:
            return
        consumed = hw.stream_consumed()
        if consumed < 0:
            self.state = "aborted"
        elif self.state == "running":
            self.consumed = consumed
            if consumed == self.count:
                self.state = "completed"
        elif now >= self.expires_at:
            self.state = "aborted"
            hw.discard_path()

    def progress(self):
        return dict(id=self.id, received=self.received, consumed=self.consumed, state=self.state)


def _encoder_degrees(hw, mapping, ticks):
    result = {}
    for motor_id, tick in ticks.items():
        direction = int(hw.direction.get(motor_id, 1))
        if motor_id == hw.cfg.id_roll and mapping.roll_u_min == -180.:
            result[motor_id] = (4096 - tick if direction < 0 else tick) * 360. / 4096
        else:
            result[motor_id] = tick_to_deg_0_360(tick, direction)
    return result


class RobotRuntime:
    """Own physical actuation state and enforce safety locally."""

    def __init__(
        self,
        *,
        mapping: Any,
        hardware_config: Any,
        safety_config: SafetyConfig | None = None,
        device: str = "",
        imu_device: str = "",
        go2_bridge: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.mapping = mapping
        self.hardware_config = hardware_config
        self.safety = safety_config or SafetyConfig()
        self.device = str(device)
        self.clock = clock
        self.hw: Any = None
        self.go2 = go2_bridge
        self.imu_reader = TeensyReader(imu_device) if imu_device else None

        self.torque_enabled = False
        self._stream_id = ""
        self._stream_received = self._stream_total = 0
        self._path: ArmPath | None = None
        self._arm_profile = "unknown"
        self.active_lease = ""
        self.pilot_id = ""
        self.last_seq = -1
        self._communication_hold = False
        self.safety_fault = ""
        self._imu_model_selection_id = ""

        self._go2_command_at: Optional[float] = None
        self._go2_motion_active = False
        self._last_monitor_at: Optional[float] = None
        self._read_failures = 0
        self._read_error = ""
        self._arm_snapshot: Optional[ArmSnapshot] = None

    def open(self) -> None:
        if self.device:
            self.hw, _direction = load_hardware(
                self.device,
                hardware_cfg=self.hardware_config,
                mapping_cfg=self.mapping,
                safety_cfg=self.safety,
            )
            self.hw.open()
        if self.go2 is not None:
            self.go2.start()
        if self.imu_reader is not None:
            self.imu_reader.start()

    def close(self) -> None:
        failures: list[tuple[str, Exception]] = []
        try:
            self.stop_motion()
        except Exception as exc:
            failures.append(("stop motion", exc))
        if self.imu_reader is not None:
            try:
                self.imu_reader.stop()
            except Exception as exc:
                failures.append(("IMU reader close", exc))
        if self.go2 is not None:
            try:
                self.go2.stop()
            except Exception as exc:
                failures.append(("GO2 bridge close", exc))
        if self.hw is not None:
            try:
                self.hw.close()
            except Exception as exc:
                failures.append(("arm hardware close", exc))
        if failures:
            self._raise_failures("robot runtime close", failures)

    def grant_lease(self, pilot_id: str, lease_id: str) -> None:
        self.revoke_lease()
        self.pilot_id = str(pilot_id)
        self.active_lease = str(lease_id)

    def revoke_lease(self) -> None:
        # Motion admission must be revoked even if a device rejects its stop.
        self._clear_lease()
        self.stop_motion()

    def _clear_lease(self) -> None:
        self._path = None
        self.pilot_id = ""
        self.active_lease = ""
        self.last_seq = -1
        self._imu_model_selection_id = ""

    def _stop_go2(self) -> None:
        if self.go2 is None:
            return
        failures: list[tuple[str, Exception]] = []
        try:
            self.go2.set_velocity(0.0, 0.0, 0.0)
        except Exception as exc:
            failures.append(("set zero velocity", exc))
        try:
            self.go2.tick_cmd()
        except Exception as exc:
            failures.append(("flush command", exc))
        finally:
            self._go2_motion_active = False
            self._go2_command_at = None
        if failures:
            self._raise_failures("GO2 stop", failures)

    def stop_motion(self) -> None:
        self._path = None
        go2_failure: Optional[Exception] = None
        try:
            self._stop_go2()
        except Exception as exc:
            go2_failure = exc
        if self.hw is None or not self.torque_enabled:
            if go2_failure is not None:
                raise go2_failure
            return
        try:
            self.hw.safe_hold_arm()
        except Exception as exc:
            if not self._native_hold_active():
                self._trip_safety_fault(f"arm safe hold failed: {exc!r}")
        if go2_failure is not None:
            raise go2_failure

    def emergency_stop(self) -> None:
        failures = self._stop_safety_components()
        if failures:
            self._raise_failures("emergency stop", failures)

    def _stop_safety_components(self, *, stop_go2: bool = True) -> list[tuple[str, Exception]]:
        """Stop GO2 and disable arm torque while collecting all failures."""

        self._path = None
        failures: list[tuple[str, Exception]] = []
        if stop_go2:
            try:
                self._stop_go2()
            except Exception as exc:
                failures.append(("GO2 stop", exc))
        if self.hw is not None:
            try:
                self.hw.torque_off_all()
            except Exception as exc:
                failures.append(("arm torque disable", exc))
        if self.hw is not None and getattr(self.hw, "native_safety", False) is True:
            try:
                self.torque_enabled = self.hw.snapshot().torque_enabled
            except Exception as exc:
                failures.append(("arm torque verification", exc))
        else:
            self.torque_enabled = False
        return failures

    def _native_hold_active(self) -> bool:
        # A native fault may race a command between two status ticks.
        if getattr(self.hw, "native_safety", False) is True:
            try:
                self._monitor_hardware(self.clock(), force=True)
            except Exception:
                return False
        return self._communication_hold

    def _trip_safety_fault(self, reason: str, *, stop_idle_go2: bool = False) -> None:
        if self.safety_fault and not self._communication_hold:
            return
        self._communication_hold = False
        self.safety_fault = str(reason)
        # Say why, on the way down.  This latch disables arm torque, and until
        # now it did so silently: the operator saw the arm go limp mid-motion
        # with the reason readable only by querying host state, and nothing in
        # any log.  Print before stopping, so a shutdown that itself hangs
        # still leaves the cause behind.
        print(f"[robot] safety fault latched: {self.safety_fault}", flush=True)
        # Unitree StopMove resets posture even at rest. Stop an active drive,
        # or attempt a stop if a GO2 command may have failed after taking effect.
        failures = self._stop_safety_components(
            stop_go2=self._go2_motion_active or stop_idle_go2,
        )
        if failures:
            self.safety_fault += "; safety shutdown incomplete: " + self._format_failures(
                failures
            )
            print(f"[robot] {self.safety_fault}", flush=True)

    @staticmethod
    def _format_failures(failures: Sequence[tuple[str, Exception]]) -> str:
        return "; ".join(f"{operation}: {exc!r}" for operation, exc in failures)

    @classmethod
    def _raise_failures(
        cls,
        context: str,
        failures: Sequence[tuple[str, Exception]],
    ) -> None:
        if not failures:
            return
        message = f"{context} failed: {cls._format_failures(failures)}"
        raise RuntimeError(message) from failures[0][1]

    def tick(self) -> None:
        now = self.clock()
        self._enforce_go2_deadman(now)
        self._monitor_hardware(now)
        if self._path is not None:
            self._path.refresh(self.hw, now)
        if self.go2 is not None:
            self.go2.tick_cmd(now)

    def camera_arm_measurement(self) -> tuple[float, tuple[float, float, float, float]] | None:
        """Latest successful encoder sample, independent of targets and arm commands."""
        sample = self._arm_snapshot
        if sample is None or self._read_failures or self.safety_fault:
            return None
        q = sample.q
        return sample.sampled_at, (q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad)

    def _enforce_go2_deadman(self, now: float) -> None:
        if not self._go2_motion_active or self._go2_command_at is None:
            return
        if now - self._go2_command_at <= float(self.safety.command_deadman_s):
            return
        self._stop_go2()

    def _monitor_hardware(self, now: float, *, force: bool = False) -> None:
        if self.hw is None:
            return
        if getattr(self.hw, "native_safety", False) is True:
            # The C++ monitor samples and trips the arm independently of DDS
            # receive or this Python status loop.
            sample = self.hw.snapshot()
            self.torque_enabled = sample.torque_enabled
            self._read_failures = sample.read_failures
            self._arm_snapshot = self._arm_snapshot_from_native(sample) if sample.valid else None
            if sample.fault and getattr(sample, "communication_hold", False) is True:
                if not self.safety_fault:
                    self._communication_hold = True
                    self.safety_fault = sample.fault
                    print(f"[robot] {sample.fault}", flush=True)
                    if self._go2_motion_active:
                        try:
                            self._stop_go2()
                        except Exception as exc:
                            self.safety_fault += f"; GO2 stop failed: {exc!r}"
                            print(f"[robot] {self.safety_fault}", flush=True)
            elif sample.fault:
                self._trip_safety_fault(sample.fault)
            return
        period = float(self.safety.monitor_period_s)
        if (
            not force
            and self._last_monitor_at is not None
            and now - self._last_monitor_at < period
        ):
            return
        self._last_monitor_at = now
        try:
            snapshot = self._read_arm_snapshot(now)
        except Exception as exc:
            self._read_failures += 1
            self._read_error = repr(exc)
            if self._read_failures >= int(self.safety.read_failure_limit):
                self._trip_safety_fault(
                    f"hardware telemetry unavailable after {self._read_failures} reads: {exc!r}"
                )
            return

        self._arm_snapshot = snapshot
        self._read_failures = 0
        self._read_error = ""
        over_limit = {
            motor_id: current
            for motor_id, current in snapshot.currents_ma.items()
            if abs(current) > self._current_limit_ma(motor_id)
        }
        if over_limit:
            self._trip_safety_fault(f"motor current limit exceeded: {over_limit}")

    def _current_limit_ma(self, motor_id: int) -> int:
        roll_limit = getattr(self.hardware_config, "roll_current_limit_ma", None)
        if motor_id == 2 and roll_limit is not None:
            return int(roll_limit)
        return int(getattr(self.hardware_config, "current_limit_ma", HardwareConfig.current_limit_ma))

    def _arm_snapshot_from_native(self, sample: Any) -> ArmSnapshot:
        ticks = dict(sample.ticks)
        degrees = _encoder_degrees(self.hw, self.mapping, ticks)
        cfg = self.hw.cfg
        motor = ControlU(
            degrees[cfg.id_linear],
            degrees[cfg.id_roll],
            degrees[cfg.id_seg1],
            degrees[cfg.id_seg2],
        )
        return ArmSnapshot(
            sampled_at=sample.sampled_at,
            ticks=ticks,
            degrees=degrees,
            currents_ma=dict(sample.currents_ma),
            q=motor_deg_to_sim_q(motor, self.mapping),
            claw_load_permille=sample.claw_load_permille,
        )

    def _read_arm_snapshot(self, now: float) -> ArmSnapshot:
        ticks = {
            int(motor_id): int(value)
            for motor_id, value in self.hw.get_present_positions().items()
        }
        degrees = _encoder_degrees(self.hw, self.mapping, ticks)
        currents_ma = {
            int(motor_id): int(
                round(self.hw.get_present_current(int(motor_id)) * DXL_CURRENT_UNIT_MA)
            )
            for motor_id in self.hw.ids
            if int(motor_id) != 5
        }
        config = self.hw.cfg
        arm_ids = (
            int(config.id_linear),
            int(config.id_roll),
            int(config.id_seg1),
            int(config.id_seg2),
        )
        missing = [motor_id for motor_id in arm_ids if motor_id not in degrees]
        if missing:
            raise RuntimeError(f"missing arm position samples: {missing}")
        motor = ControlU(*(degrees[motor_id] for motor_id in arm_ids))
        return ArmSnapshot(
            sampled_at=float(now),
            ticks=ticks,
            degrees=degrees,
            currents_ma=currents_ma,
            q=motor_deg_to_sim_q(motor, self.mapping),
            claw_load_permille=None,
        )

    def apply(self, envelope: Envelope) -> tuple[bool, str]:
        payload = envelope.payload or {}
        command = str(payload.get("command", "")).strip()
        if command == "estop":
            self.emergency_stop()
            return True, "estop"
        if (not self.active_lease or not self.pilot_id
                or envelope.lease_id != self.active_lease or envelope.source_id != self.pilot_id):
            return False, "lease_mismatch"
        if envelope.seq <= self.last_seq:
            return False, "stale_sequence"
        self.last_seq = envelope.seq
        if "mock_hug" in payload:
            return False, "mock_hug_is_simulation_only"
        if 'timed_arm' in payload:
            return False, 'timed_arm_is_simulation_only'
        if 'linear_velocity_m_s' in payload:
            return False, 'linear_velocity_is_simulation_only'
        if self.safety_fault and command not in {
            "torque_off", "clear_fault", "reboot_faulted_motor",
        }:
            return False, "safety_fault_latched"

        try:
            return self._dispatch(command, payload)
        except Exception as exc:
            if command in {"clear_fault", "reboot_faulted_motor"}:
                recovery = "safety fault clear" if command == "clear_fault" else "motor reboot"
                reason = f"{self.safety_fault}; {recovery} failed: {exc!r}"
                print(f"[robot] {reason}", flush=True)
                return False, reason
            go2_command = command == "go2_velocity" or (
                command == "target"
                and any(key in payload for key in (
                    "go2_vel", "go2_sport_pose", "go2_obstacles_avoid_enable",
                ))
            )
            if (not go2_command and command in {"target", "torque_on", "set_motor_tuning", "set_arm_profile"}
                    and self._native_hold_active()):
                return False, self.safety_fault
            self._trip_safety_fault(f"hardware command failed: {exc!r}", stop_idle_go2=go2_command)
            return False, self.safety_fault

    def _dispatch(self, command: str, payload: dict[str, Any]) -> tuple[bool, str]:
        if command == "ports":
            # Discovery must never reopen the live Dynamixel bus or probe a second adapter.
            try:
                ports = sorted(str(port) for pattern in ("ttyUSB[0-9]*", "ttyACM[0-9]*")
                               for port in Path("/dev").glob(pattern) if port.is_char_device())
            except OSError:
                return False, "port_listing_failed"
            return True, "ports: " + (", ".join(ports[:16]) or "none")
        if (command in {"set_imu_model", "set_arm_profile", "set_motor_tuning"}
                and ((self._path and self._path.active) or
                     (self._stream_id and 0 <= self.hw.stream_consumed() < self._stream_total))):
            return False, "arm_stream_active"
        if command == "set_imu_model":
            selection_id = payload.get("selection_id")
            if (
                not isinstance(selection_id, str)
                or not 1 <= len(selection_id) <= 128
                or any(character.isspace() for character in selection_id)
            ):
                return False, "bad_imu_model_selection"
            try:
                model = ImuModelDefinition.from_payload(payload.get("model"))
            except (TypeError, ValueError) as exc:
                return False, f"bad_imu_model: {exc}"
            if self.hw is None or getattr(self.hw, "native_safety", False) is not True:
                return False, "native_arm_unavailable"
            try:
                self.hw.select_imu_model(model)
            except RuntimeError as exc:
                return False, f"imu_model_rejected: {exc}"
            self._imu_model_selection_id = selection_id
            return True, "imu_model_applied"
        if command == "set_arm_profile":
            return self._apply_arm_profile(payload)
        if command == "set_motor_tuning":
            return self._apply_motor_tuning(payload)
        if command == "target":
            return self._apply_target(payload)
        if command == "torque_on":
            self._path = None
            if self.hw is not None:
                if getattr(self.hw, "native_safety", False) is not True:
                    self.hw.set_operating_modes()
                    self.hw.set_profiles()
                self.hw.torque_on_all()
                if getattr(self.hw, "native_safety", False) is True:
                    self._arm_profile = "normal"
            self.torque_enabled = True
            return True, "torque_on"
        if command == "torque_off":
            failures = self._stop_safety_components(stop_go2=False)
            self._raise_failures("arm torque off", failures)
            return True, "torque_off"
        if command == "clear_fault":
            if self.torque_enabled:
                return False, "torque_must_be_off"
            if self.hw is not None and getattr(self.hw, "native_safety", False) is True:
                self.hw.clear_fault()
            self._communication_hold = False
            self.safety_fault = ""
            self._read_failures = 0
            self._monitor_hardware(self.clock(), force=True)
            return (
                (False, "unsafe_to_clear")
                if self.safety_fault
                else (True, "fault_cleared")
            )
        if command == "reboot_faulted_motor":
            if not self.safety_fault:
                return False, "no_safety_fault_latched"
            if self.torque_enabled:
                return False, "torque_must_be_off"
            if self.hw is None or getattr(self.hw, "native_safety", False) is not True:
                return False, "native_arm_unavailable"
            motor_id = self.hw.reboot_faulted_motor()
            self._communication_hold = False
            self.safety_fault = ""
            self._read_failures = 0
            self._read_error = ""
            self._monitor_hardware(self.clock(), force=True)
            if self.safety_fault:
                return False, "unsafe_to_clear: " + self.safety_fault
            return True, f"motor_id_{motor_id}_rebooted; torque_off_verified"
        if command == "claw":
            if not self.hardware_config.claw_enabled:
                return False, "claw_not_installed"
            degrees = self._finite_number(payload.get("degrees"), name="claw degrees")
            if not 0.0 <= degrees <= 360.0:
                return False, "claw_out_of_bounds"
            if self.hw is not None:
                self.hw.command_claw_deg(degrees)
            return True, "claw"
        if command == "go2_velocity":
            velocity, reason = self._parse_go2_velocity(
                (payload.get("vx"), payload.get("vy"), payload.get("wz"))
            )
            if velocity is None:
                return False, reason
            self._command_go2_velocity(velocity)
            return True, "go2_velocity"
        return False, "unsupported_command"

    def _apply_arm_profile(self, payload: dict[str, Any]) -> tuple[bool, str]:
        profile = payload.get("profile")
        if set(payload) != {"command", "profile"} or profile not in ("normal", "compliant"):
            return False, "invalid_arm_profile"
        if getattr(self.hw, "native_safety", False) is not True:
            return False, "native_arm_unavailable"
        if not self.torque_enabled:
            return False, "arm_torque_off"
        state = self.hw.snapshot()
        if state.fault or getattr(state, "communication_hold", False):
            return False, "safety_fault_latched"
        axes = getattr(state, "torque_by_id", None) or {}
        if not state.torque_enabled or any(axes.get(i) is not True for i in range(1, 5)):
            return False, "motor_torque_not_confirmed"
        try:
            self.hw.set_arm_profile(profile)
        except ValueError as exc:
            return False, f"arm_profile_rejected: {exc}"[:512]
        except Exception:
            self._arm_profile = "unknown"
            raise
        self._arm_profile = profile
        return True, f"arm_profile_applied: {profile}"

    def _apply_motor_tuning(self, payload: dict[str, Any]) -> tuple[bool, str]:
        if getattr(self.hw, "native_safety", False) is not True:
            return False, "native_arm_unavailable"
        if not self.torque_enabled:
            return False, "arm_torque_off"
        try:
            tuning = MotorTuningRequest.from_payload(payload)
        except ValueError:
            return False, "invalid_motor_tuning"
        if (tuning.goal_current_ma is not None
                and tuning.goal_current_ma > self._current_limit_ma(tuning.motor_id)):
            return False, "goal_current_exceeds_motor_limit"
        # The aggregate flag can be true while only a different axis has torque.
        state = self.hw.snapshot()
        if state.fault or getattr(state, "communication_hold", False):
            return False, "safety_fault_latched"
        observed = getattr(state, "torque_by_id", None)
        if not state.torque_enabled or not observed or observed.get(tuning.motor_id) is not True:
            return False, "motor_torque_not_confirmed"
        try:
            self.hw.set_motor_tuning(
                tuning.motor_id, position=tuning.position, goal_current_ma=tuning.goal_current_ma,
            )
        except ValueError as exc:
            return False, f"motor_tuning_rejected: {exc}"[:512]
        except Exception:
            self._arm_profile = "unknown"
            raise
        self._arm_profile = "custom"
        return True, "motor_tuning_applied"

    def _check_start(self, start_q) -> None:
        # Recheck after upload, including the time spent waiting for the explicit start.
        sample = self.hw.snapshot()
        if (not sample.valid or not sample.torque_enabled or sample.fault or
                not 0 <= self.clock() - sample.sampled_at <= .15 or
                (sample.model_id, sample.model_version) != ("identity", 1)):
            raise ValueError("arm path needs fresh measured feedback and identity correction")
        measured = self._arm_snapshot_from_native(sample).q
        values = (measured.linear_m, measured.roll_rad, measured.theta1_rad, measured.theta2_rad)
        if any(abs(a-b) > limit for a, b, limit in zip(values, start_q, (.001, .015, .015, .015))):
            raise ValueError("arm path start moved")

    def _path_command(self, payload):
        if (not self.torque_enabled or self._arm_profile != "normal" or
                getattr(self.hw, "native_safety", False) is not True):
            return False, "arm_path_requires_normal_native_torque"
        path = self._path
        try:
            data = validate_arm_path(payload)
            if path:
                path.refresh(self.hw, self.clock())
            op, key = data["op"], data["id"]
            if op == "chunk" and data["offset"] == 0:
                if path and (path.active or key == path.id):
                    return False, "arm_path_busy_or_duplicate"
                if self._stream_id and 0 <= self.hw.stream_consumed() < self._stream_total:
                    return False, "arm_stream_active"
                path = ArmPath(key, data["count"], data["period_us"])
            elif not path or path.id != key:
                return False, "arm_path_unknown"
            if op == "chunk":
                if (path.state != "loading" or data["offset"] != path.received or
                        data["count"] != path.count or data["period_us"] != path.period_us):
                    raise ValueError("arm path out of sequence")
                for point in data["points"]:
                    q, reason = self._parse_q(point)
                    if q is None:
                        raise ValueError(reason)
                self.hw.load_path(data["points"], offset=path.received, count=path.count,
                                  period_us=path.period_us)
                path.received += len(data["points"])
                path.expires_at = self.clock() + 5.
                if path.received == path.count:
                    path.state = "ready"
                self._stream_id = ""
                self._path = path
            elif op == "start":
                if path.state != "ready":
                    raise ValueError("arm path not ready")
                self._check_start(data["start_q"])
                self.hw.start_path()
                path.state = "running"
            elif path.state == "running":
                self.hw.keepalive_path()
            elif path.state != "completed":
                raise ValueError("arm path not running")
            return True, f"arm_path_{path.state}"
        except (RuntimeError, ValueError) as exc:
            if path and path.active:
                path.state = "aborted"
                self.hw.discard_path()
            return False, f"arm_path_rejected: {exc}"[:512]

    def _enqueue_target(self, payload):
        if not self.torque_enabled or self._arm_profile != "normal" or not hasattr(self.hw, "enqueue_q"):
            return False, "arm_stream_requires_normal_native_torque"
        try:
            stream = validate_arm_stream(payload)
            q, reason = self._parse_q(payload["q"])
            if q is None:
                raise ValueError(reason)
            first = stream["index"] == 0
            if first and stream["id"] == self._stream_id:
                raise ValueError("duplicate arm stream start")
            if not first and stream["id"] != self._stream_id:
                raise ValueError("unexpected arm stream id")
            self.hw.enqueue_q(payload["q"], index=stream["index"], count=stream["count"],
                              period_us=stream["period_us"])
            self._path = None
            self._stream_id = stream["id"]
            self._stream_received = stream["index"] + 1
            self._stream_total = stream["count"]
            return True, "arm_stream_accepted"
        except (RuntimeError, ValueError) as exc:
            # A delayed continuation cannot replace a newer manual goal with hold.
            if self._stream_id and 0 <= self.hw.stream_consumed() < self._stream_total:
                self.stop_motion()
            return False, f"arm_stream_rejected: {exc}"[:512]

    def _apply_target(self, payload: dict[str, Any]) -> tuple[bool, str]:
        if "arm_path" in payload:
            return self._path_command(payload)
        if (self._path and self._path.active and ("q" in payload or "arm_stream" in payload)
                and payload.get("source") != "manual_arm"):
            return False, "arm_path_active"
        if "arm_stream" in payload:
            return self._enqueue_target(payload)
        if "u" in payload:
            return False, "legacy_u_not_supported"

        q: Optional[SimQ] = None
        if "q" in payload:
            q, reason = self._parse_q(payload["q"])
            if q is None:
                return False, reason

        velocity: Optional[tuple[float, float, float]] = None
        if "go2_vel" in payload:
            velocity, reason = self._parse_go2_velocity(payload["go2_vel"])
            if velocity is None:
                return False, reason

        if "claw_closed" in payload and not isinstance(payload["claw_closed"], bool):
            return False, "bad_claw_state"

        if "claw_closed" in payload and not self.hardware_config.claw_enabled and q is None:
            return False, "claw_not_installed"

        pose = None
        obstacles_avoid = None
        if self.go2 is not None:
            if "go2_sport_pose" in payload:
                pose = str(payload["go2_sport_pose"]).strip()
                if sport_pose_api_id(pose) is None:
                    return False, "bad_go2_sport_pose"
            if "go2_obstacles_avoid_enable" in payload:
                obstacles_avoid = payload["go2_obstacles_avoid_enable"]
                if not isinstance(obstacles_avoid, bool):
                    return False, "bad_go2_obstacles_state"

        if q is not None and self.hw is not None:
            if getattr(self.hw, "native_safety", False) is True:
                if payload.get("source") == "manual_arm":
                    if set(payload) != {"command", "source", "q"}:
                        return False, "invalid_manual_arm_target"
                    if not self.torque_enabled:
                        return False, "arm_torque_off"
                    send_q = self.hw.manual_q
                else:
                    send_q = self.hw.command_q
                send_q((q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad))
                self._path = None
            else:
                motor = sim_q_to_motor_deg(q, self.mapping)
                self.hw.command_4dof_deg(
                    motor.u_linear,
                    motor.u_roll,
                    motor.u_s1,
                    motor.u_s2,
                )
        if "claw_closed" in payload and self.hardware_config.claw_enabled and self.hw is not None:
            self.hw.command_claw_deg(
                self.hardware_config.claw_closed_deg
                if payload["claw_closed"] else self.hardware_config.claw_open_deg
            )
        if pose is not None:
            self.go2.call_sport_pose(pose)
            self._go2_motion_active = False
            self._go2_command_at = None
        if obstacles_avoid is not None:
            self.go2.set_obstacles_avoid(obstacles_avoid)
        if velocity is not None:
            self._command_go2_velocity(velocity)

        return (True, "target") if q is not None else (True, "target_meta")

    def _parse_q(self, raw: object) -> tuple[Optional[SimQ], str]:
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            return None, "bad_q"
        try:
            values = tuple(self._finite_number(value, name="q") for value in raw)
        except ValueError:
            return None, "bad_q"
        bounds = (
            (self.mapping.linear_q_min_m, self.mapping.linear_q_max_m),
            (self.mapping.roll_q_min_rad, self.mapping.roll_q_max_rad),
            (self.mapping.seg1_q_min_rad, self.mapping.seg1_q_max_rad),
            (self.mapping.seg2_q_min_rad, self.mapping.seg2_q_max_rad),
        )
        if any(not min(lower, upper) <= value <= max(lower, upper) for value, (lower, upper) in zip(values, bounds)):
            return None, "q_out_of_bounds"
        return SimQ(*values), ""

    def _parse_go2_velocity(
        self, raw: object
    ) -> tuple[Optional[tuple[float, float, float]], str]:
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            return None, "bad_go2_velocity"
        try:
            velocity = tuple(self._finite_number(value, name="go2 velocity") for value in raw)
        except ValueError:
            return None, "bad_go2_velocity"
        limits = (
            float(self.safety.max_go2_vx_m_s),
            float(self.safety.max_go2_vy_m_s),
            float(self.safety.max_go2_wz_rad_s),
        )
        if any(abs(value) > limit for value, limit in zip(velocity, limits)):
            return None, "go2_velocity_out_of_bounds"
        return (float(velocity[0]), float(velocity[1]), float(velocity[2])), ""

    @staticmethod
    def _finite_number(raw: object, *, name: str) -> float:
        if isinstance(raw, bool) or not isinstance(raw, Real):
            raise ValueError(f"{name} must be numeric")
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    def _command_go2_velocity(self, velocity: Sequence[float]) -> None:
        if self.go2 is not None:
            self.go2.set_velocity(float(velocity[0]), float(velocity[1]), float(velocity[2]))
        self._go2_command_at = self.clock()
        self._go2_motion_active = any(abs(float(value)) > 1e-12 for value in velocity)

    def state(self) -> dict[str, object]:
        now = self.clock()
        if self.hw is not None and self._arm_snapshot is None:
            self._monitor_hardware(now, force=True)
        result: dict[str, object] = {
            "motor_current_limits_ma": {str(i): self._current_limit_ma(i) for i in range(1, 5)},
            "device": self.device,
            "torque_enabled": self.torque_enabled,
            "safety_fault": self.safety_fault,
            "lease_active": bool(self.active_lease),
            "hardware_read_failures": self._read_failures,
            "imu_model": None,
            "imu_feedback_connected": False,
            "imu_model_selection_id": self._imu_model_selection_id,
        }
        if self.hw is not None and getattr(self.hw, "native_safety", False):
            native_state = self.hw.snapshot()
            if self._path is not None:
                self._path.refresh(self.hw, self.clock())
                result["arm_path"] = self._path.progress()
                if native_state.valid:
                    self._arm_snapshot = self._arm_snapshot_from_native(native_state)
            if self._stream_id:
                consumed = self.hw.stream_consumed()
                if consumed >= 0:
                    result["arm_stream"] = dict(id=self._stream_id, consumed=consumed,
                                                received=self._stream_received)
            result["imu_model"] = {"id": native_state.model_id, "version": native_state.model_version}
            result["imu_feedback_connected"] = native_state.imu_valid
            axes = getattr(native_state, "torque_by_id", None)
            if self.torque_enabled and native_state.torque_enabled and not self.safety_fault:
                result["arm_profile"] = self._arm_profile if axes and all(
                    axes.get(i) is True for i in range(1, 5)
                ) else "unknown"
            if axes and self.safety_fault:
                # Preserve the wire schema while disambiguating partial shutdown.
                labels = {True: "ON", False: "OFF", None: "UNKNOWN"}
                states = ", ".join(f"{key}={labels[value]}" for key, value in axes.items())
                result["safety_fault"] = f"{self.safety_fault}; torque [{states}]"
                result["torque_enabled"] = native_state.torque_enabled
        if self._read_error:
            result["read_error"] = self._read_error
        if self.imu_reader is not None:
            result["imu_reader"] = self.imu_reader.snapshot()
        snapshot = self._arm_snapshot
        if snapshot is not None:
            claw_deg = snapshot.degrees.get(5) if self.hardware_config.claw_enabled else None
            if claw_deg is not None:
                result["claw_closed"] = (
                    abs(claw_deg - self.hardware_config.claw_closed_deg)
                    < abs(claw_deg - self.hardware_config.claw_open_deg)
                )
            result.update(
                {
                    "motor_positions_raw": {
                        str(key): value for key, value in snapshot.ticks.items()
                    },
                    "motor_positions_deg": {
                        str(key): value for key, value in snapshot.degrees.items()
                    },
                    "motor_currents_ma": {
                        str(key): value for key, value in snapshot.currents_ma.items()
                    },
                    "q": [
                        snapshot.q.linear_m,
                        snapshot.q.roll_rad,
                        snapshot.q.theta1_rad,
                        snapshot.q.theta2_rad,
                    ],
                    "q_source": "measured",
                    "measurement_monotonic_s": snapshot.sampled_at,
                    # Source-local conversion allows RGB-D/arm alignment even
                    # when the Pilot runs on a different host.
                    "measurement_time_s": time.time() - max(0.0, now-snapshot.sampled_at),
                }
            )
            if snapshot.claw_load_permille is not None:
                result["claw_load_permille"] = int(snapshot.claw_load_permille)
        if self.go2 is not None:
            sample = self.go2.latest_state()
            source = "unavailable" if sample is None else getattr(sample, "pose_source", "measured")
            result["go2_pose_source"] = source
            result["go2_pose_reason"] = getattr(sample, "pose_reason", "")[:512]
            if source in ("last_valid", "configured_default"):
                result["go2_fallback"] = {"position": list(sample.pos), "rpy": list(sample.rpy)}
            elif source == "measured":
                result["go2"] = {
                    "position": list(sample.pos),
                    "rpy": list(sample.rpy),
                    "linear_velocity_body": list(sample.lin_vel_body),
                    "angular_velocity": list(sample.ang_vel_body),
                    "timestamp": sample.timestamp_s,
                }
                if sample.leg_q is not None:
                    result["go2"]["leg_q"] = list(sample.leg_q)
                if sample.leg_dq is not None:
                    result["go2"]["leg_dq"] = list(sample.leg_dq)
                if sample.leg_torque_nm is not None:
                    result["go2"]["leg_torque_nm"] = list(sample.leg_torque_nm)
        return result


__all__ = ["ArmSnapshot", "RobotRuntime"]
