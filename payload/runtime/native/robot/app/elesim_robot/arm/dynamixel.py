"""Thin Robot process binding for the Jetson-local C++ arm controller."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from elesim_protocol import IMU_MODEL_OPCODES, ImuModelDefinition, SimMappingConfig

from elesim_protocol.arm_speed import motor_speed_limits
from elesim_robot.config import validate_goal_current_ma

if TYPE_CHECKING:
    from elesim_robot.config import HardwareConfig, SafetyConfig


DXL_CURRENT_UNIT_MA = 2.69
TICK_MAX = 4095
MOTOR_IDS = (1, 2, 3, 4, 5)


def deg_to_tick_0_360(degrees: float) -> int:
    return max(0, min(TICK_MAX, round(max(0.0, min(360.0, degrees)) * TICK_MAX / 360.0)))


def tick_to_deg_0_360(tick: int, direction: int = 1) -> float:
    limited = max(0, min(TICK_MAX, int(tick)))
    return (TICK_MAX - limited if direction < 0 else limited) * 360.0 / TICK_MAX


class _ArmConfig(ctypes.Structure):
    _fields_ = [
        ("baudrate", ctypes.c_int32),
        ("motor_direction", ctypes.c_int32 * 4),
        ("profile_velocity", ctypes.c_int32 * 5),
        ("profile_acceleration", ctypes.c_int32 * 5),
        ("current_limit_ma", ctypes.c_int32),
        ("claw_contact_load_permille", ctypes.c_int32),
        ("claw_stall_position_ticks", ctypes.c_int32),
        ("read_failure_limit", ctypes.c_int32),
        ("monitor_period_s", ctypes.c_double),
        ("claw_contact_stall_s", ctypes.c_double),
        ("linear_motor_limit_deg", ctypes.c_double),
        ("q_min", ctypes.c_double * 4),
        ("q_max", ctypes.c_double * 4),
        ("motor_min_deg", ctypes.c_double * 4),
        ("motor_max_deg", ctypes.c_double * 4),
        ("max_motor_velocity_deg_s", ctypes.c_double * 4),
    ]


class _ArmSnapshot(ctypes.Structure):
    _fields_ = [
        ("sampled_monotonic_s", ctypes.c_double),
        ("ticks", ctypes.c_int32 * 5),
        ("currents_ma", ctypes.c_int32 * 5),
        ("claw_load_permille", ctypes.c_int32),
        ("torque_enabled", ctypes.c_int32),
        ("read_failures", ctypes.c_int32),
        ("valid", ctypes.c_int32),
        ("model_id", ctypes.c_char * 65),
        ("model_version", ctypes.c_int32),
        ("imu_valid", ctypes.c_int32),
    ]


class _ImuSample(ctypes.Structure):
    _fields_ = [("rpy", ctypes.c_double * 3), ("sampled_monotonic_s", ctypes.c_double)]


class _ArmNode(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_int32), ("a", ctypes.c_int32),
        ("b", ctypes.c_int32), ("value", ctypes.c_double),
    ]


class _ArmProgram(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int32), ("nodes", _ArmNode * 64),
        ("outputs", ctypes.c_int32 * 4),
    ]


def _native_program(model: ImuModelDefinition) -> _ArmProgram:
    program = _ArmProgram()
    program.count = len(model.nodes)
    for index, node in enumerate(model.nodes):
        program.nodes[index] = _ArmNode(
            IMU_MODEL_OPCODES[node["op"]],
            int(node.get("index", node.get("a", 0))),
            int(node.get("b", 0)),
            float(node.get("value", 0.0)),
        )
    program.outputs[:] = model.outputs
    return program


@dataclass(frozen=True)
class NativeArmState:
    sampled_at: float
    ticks: dict[int, int]
    currents_ma: dict[int, int]
    claw_load_permille: int | None
    torque_enabled: bool
    read_failures: int
    fault: str
    valid: bool
    model_id: str
    model_version: int
    imu_valid: bool
    communication_hold: bool = False
    torque_by_id: dict[int, bool | None] | None = None


def _native_config(
    hardware: HardwareConfig,
    mapping: SimMappingConfig,
    safety: SafetyConfig,
) -> _ArmConfig:
    return _ArmConfig(
        int(hardware.baudrate),
        (ctypes.c_int32 * 4)(*hardware.motor_direction),
        (ctypes.c_int32 * 5)(
            hardware.profile_vel_linear,
            hardware.profile_vel_roll,
            hardware.profile_vel_seg1,
            hardware.profile_vel_seg2,
            hardware.profile_vel_claw,
        ),
        (ctypes.c_int32 * 5)(
            hardware.profile_acc_linear,
            hardware.profile_acc_roll,
            hardware.profile_acc_seg1,
            hardware.profile_acc_seg2,
            hardware.profile_acc_claw,
        ),
        int(hardware.current_limit_ma),
        int(hardware.claw_contact_load_permille),
        int(hardware.claw_stall_position_ticks),
        int(safety.read_failure_limit),
        float(safety.monitor_period_s),
        float(hardware.claw_contact_stall_s),
        float(hardware.linear_u_limit_deg),
        (ctypes.c_double * 4)(
            mapping.linear_q_min_m,
            mapping.roll_q_min_rad,
            mapping.seg1_q_min_rad,
            mapping.seg2_q_min_rad,
        ),
        (ctypes.c_double * 4)(
            mapping.linear_q_max_m,
            mapping.roll_q_max_rad,
            mapping.seg1_q_max_rad,
            mapping.seg2_q_max_rad,
        ),
        (ctypes.c_double * 4)(
            mapping.linear_u_min,
            mapping.roll_u_min,
            mapping.seg_u_min,
            mapping.seg_u_min,
        ),
        (ctypes.c_double * 4)(
            mapping.linear_u_max,
            mapping.roll_u_max,
            mapping.seg_u_max,
            mapping.seg_u_max,
        ),
        (ctypes.c_double * 4)(*motor_speed_limits(hardware, mapping)),
    )


def _load_library(path: Path | None = None) -> ctypes.CDLL:
    location = path or Path(sys.prefix).parent / "native/libelesim_arm.so"
    if not location.is_file():
        raise RuntimeError(f"Robot C++ arm controller is missing: {location}")
    library = ctypes.CDLL(str(location))
    abi = getattr(library, "elesim_arm_abi_version", None)
    if abi is None:
        raise RuntimeError("Robot C++ arm ABI mismatch; rebuild the native controller")
    abi.argtypes = []
    abi.restype = ctypes.c_int
    if abi() != 7 or not all(hasattr(library, name) for name in (
        "elesim_arm_set_startup_current", "elesim_arm_set_motor_tuning", "elesim_arm_set_profile",
        "elesim_arm_enqueue", "elesim_arm_consumed",
        "elesim_arm_load_path", "elesim_arm_start_path", "elesim_arm_keepalive_path",
        "elesim_arm_discard_path",
    )):
        raise RuntimeError("Robot C++ arm ABI mismatch; rebuild the native controller")
    pointer = ctypes.c_void_p
    error = ctypes.c_void_p
    size = ctypes.c_size_t
    library.elesim_arm_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(_ArmConfig), error, size]
    library.elesim_arm_create.restype = pointer
    for name in (
        "elesim_arm_open",
        "elesim_arm_torque_on",
        "elesim_arm_torque_off",
        "elesim_arm_safe_hold",
        "elesim_arm_clear_fault",
        "elesim_arm_close",
        "elesim_arm_start_path",
        "elesim_arm_keepalive_path",
        "elesim_arm_discard_path",
    ):
        function = getattr(library, name)
        function.argtypes = [pointer, error, size]
        function.restype = ctypes.c_int
    for function in (library.elesim_arm_command_q, library.elesim_arm_manual_q):
        function.argtypes = [pointer, ctypes.POINTER(ctypes.c_double), error, size]
        function.restype = ctypes.c_int
    library.elesim_arm_enqueue.argtypes = [
        pointer, ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, error, size,
    ]
    library.elesim_arm_enqueue.restype = ctypes.c_int
    library.elesim_arm_load_path.argtypes = [
        pointer, ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, error, size,
    ]
    library.elesim_arm_load_path.restype = ctypes.c_int
    library.elesim_arm_consumed.argtypes = [pointer]
    library.elesim_arm_consumed.restype = ctypes.c_int
    library.elesim_arm_select_model.argtypes = [
        pointer, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(_ArmProgram), error, size,
    ]
    library.elesim_arm_select_model.restype = ctypes.c_int
    library.elesim_arm_submit_imu.argtypes = [pointer, ctypes.POINTER(_ImuSample), error, size]
    library.elesim_arm_submit_imu.restype = ctypes.c_int
    library.elesim_arm_command_claw.argtypes = [pointer, ctypes.c_double, error, size]
    library.elesim_arm_command_claw.restype = ctypes.c_int
    library.elesim_arm_snapshot.argtypes = [pointer, ctypes.POINTER(_ArmSnapshot), error, size]
    library.elesim_arm_snapshot.restype = ctypes.c_int
    if not hasattr(library, "elesim_arm_take_current_log"):
        raise RuntimeError("current logging requires rebuilding the native controller")
    library.elesim_arm_take_current_log.argtypes = [pointer, pointer, size, error, size]
    library.elesim_arm_take_current_log.restype = ctypes.c_int
    if hasattr(library, "elesim_arm_snapshot_axes"):
        library.elesim_arm_snapshot_axes.argtypes = [
            *library.elesim_arm_snapshot.argtypes, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        library.elesim_arm_snapshot_axes.restype = ctypes.c_int
    if hasattr(library, "elesim_arm_snapshot_with_hold"):
        library.elesim_arm_snapshot_with_hold.argtypes = [
            *library.elesim_arm_snapshot.argtypes, ctypes.POINTER(ctypes.c_int32),
        ]
        library.elesim_arm_snapshot_with_hold.restype = ctypes.c_int
    library.elesim_arm_reboot_faulted_motor.argtypes = [
        pointer, ctypes.POINTER(ctypes.c_int32), error, size,
    ]
    library.elesim_arm_reboot_faulted_motor.restype = ctypes.c_int
    library.elesim_arm_destroy.argtypes = [pointer]
    library.elesim_arm_destroy.restype = None
    library.elesim_arm_map_q.argtypes = [
        ctypes.POINTER(_ArmConfig),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    library.elesim_arm_map_q.restype = ctypes.c_int
    library.elesim_arm_eval_model.argtypes = [
        ctypes.POINTER(_ArmProgram), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    library.elesim_arm_eval_model.restype = ctypes.c_int
    library.elesim_arm_set_startup_current.argtypes = [
        pointer, ctypes.c_int32, ctypes.c_int32, error, size,
    ]
    library.elesim_arm_set_startup_current.restype = ctypes.c_int
    library.elesim_arm_set_profile.argtypes = [pointer, ctypes.c_int32, error, size]
    library.elesim_arm_set_profile.restype = ctypes.c_int
    library.elesim_arm_set_motor_tuning.argtypes = [
        pointer, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, error, size,
    ]
    library.elesim_arm_set_motor_tuning.restype = ctypes.c_int
    if hasattr(library, "elesim_arm_set_motor_gains"):
        library.elesim_arm_set_motor_gains.argtypes = [
            pointer, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), error, size,
        ]
        library.elesim_arm_set_motor_gains.restype = ctypes.c_int
    for name in ("elesim_arm_set_claw_enabled", "elesim_arm_set_roll_current_limit_ma"):
        option = getattr(library, name, None)
        if option is not None:
            option.argtypes = [pointer, ctypes.c_int32, error, size]
            option.restype = ctypes.c_int
    return library


class NativeArm:
    """No Python motor packets: only target/status calls cross this boundary."""

    native_safety = True

    def __init__(
        self,
        device: str,
        *,
        hardware: HardwareConfig,
        mapping: SimMappingConfig,
        safety: SafetyConfig,
        library_path: Path | None = None,
    ) -> None:
        self._library = _load_library(library_path)
        self._log_thread: threading.Thread | None = None
        self._log_stop = threading.Event()
        self._log_lock = threading.Lock()
        self._config = _native_config(hardware, mapping, safety)
        error = ctypes.create_string_buffer(512)
        self._handle = self._library.elesim_arm_create(
            device.encode("utf-8"), ctypes.byref(self._config), error, len(error)
        )
        if not self._handle:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        self.claw_enabled = bool(getattr(hardware, "claw_enabled", True))
        try:
            if not hasattr(self._library, "elesim_arm_set_motor_gains"):
                raise RuntimeError("motor_gains requires rebuilding the native controller")
            for motor_id, gain in enumerate(hardware.motor_gains, start=1):
                # Consecutive 16-bit registers at addresses 76 through 84.
                values = (ctypes.c_int32 * 5)(
                    gain.velocity_i, gain.velocity_p, gain.position_d, gain.position_i, gain.position_p,
                )
                self._call("elesim_arm_set_motor_gains", motor_id, values)
                if gain.goal_current_ma is not None:
                    self._call("elesim_arm_set_startup_current", motor_id, gain.goal_current_ma)
            if not self.claw_enabled:
                if not hasattr(self._library, "elesim_arm_set_claw_enabled"):
                    raise RuntimeError("claw_enabled=false requires rebuilding the native controller")
                self._call("elesim_arm_set_claw_enabled", 0)
            roll_limit = getattr(hardware, "roll_current_limit_ma", None)
            if roll_limit is not None:
                if not hasattr(self._library, "elesim_arm_set_roll_current_limit_ma"):
                    raise RuntimeError("roll_current_limit_ma requires rebuilding the native controller")
                self._call("elesim_arm_set_roll_current_limit_ma", roll_limit)
        except Exception:
            self._library.elesim_arm_destroy(self._handle)
            self._handle = None
            raise
        self.ids = list(MOTOR_IDS if self.claw_enabled else MOTOR_IDS[:4])
        self.direction = {
            motor_id: int(hardware.motor_direction[index])
            for index, motor_id in enumerate(MOTOR_IDS[:4])
        }
        self.direction[5] = 1
        self.cfg = type("ArmIds", (), dict(id_linear=1, id_roll=2, id_seg1=3, id_seg2=4, id_claw=5))()

    def _call(self, name: str, *args: Any) -> None:
        if not self._handle:
            raise RuntimeError("Robot C++ arm controller is closed")
        error = ctypes.create_string_buffer(512)
        result = getattr(self._library, name)(self._handle, *args, error, len(error))
        if result == -2 and name in {"elesim_arm_set_motor_tuning", "elesim_arm_set_profile"}:
            raise ValueError(error.value.decode("utf-8", errors="replace"))
        if result != 0:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))

    def open(self) -> None:
        self._call("elesim_arm_open")
        if self._log_thread is None:
            worker = threading.Thread(target=self._log_currents, name="arm-current-log", daemon=True)
            worker.start()
            self._log_thread = worker

    def _log_currents(self) -> None:
        output = ctypes.create_string_buffer(32 * 1024)
        while True:
            # Five replies per 10 ms scan. Drain before the 256-entry ring wraps.
            self._log_stop.wait(0.4)
            with self._log_lock:
                if not self._handle:
                    return
                final = self._log_stop.is_set()
                self._call("elesim_arm_take_current_log", output, len(output))
            # Journal backpressure must never hold the controller or block torque-off.
            if output.value:
                try:
                    pending = output.value + b"\n"
                    while pending:
                        written = os.write(2, pending)
                        if not written:
                            break
                        pending = pending[written:]
                except OSError:
                    pass
            if final:
                return

    def close(self) -> None:
        if not self._handle:
            return
        try:
            self._call("elesim_arm_close")
        finally:
            # Drain the partial second after the monitor stops if the sink is responsive.
            if self._log_thread is not None:
                self._log_stop.set()
                self._log_thread.join(timeout=0.25)
            with self._log_lock:
                self._library.elesim_arm_destroy(self._handle)
                self._handle = None

    def command_q(self, q: tuple[float, float, float, float]) -> None:
        values = (ctypes.c_double * 4)(*q)
        self._call("elesim_arm_command_q", values)

    def enqueue_q(self, q, *, index: int, count: int, period_us: int) -> None:
        self._call("elesim_arm_enqueue", (ctypes.c_double * 4)(*q), index, count, period_us)

    def load_path(self, points, *, offset: int, count: int, period_us: int) -> None:
        if (not all(type(i) is int for i in (offset, count, period_us))
                or not 1 <= len(points) <= 128 or not 1 <= count <= 100000
                or not 0 <= offset <= count-len(points) or not 10000 <= period_us <= 100000
                or any(len(row) != 4 for row in points)):
            raise ValueError("invalid arm path chunk")
        values = (ctypes.c_double * (4 * len(points)))(*(v for row in points for v in row))
        self._call("elesim_arm_load_path", values, len(points), offset, count, period_us)

    def start_path(self) -> None:
        self._call("elesim_arm_start_path")

    def keepalive_path(self) -> None:
        self._call("elesim_arm_keepalive_path")

    def discard_path(self) -> None:
        self._call("elesim_arm_discard_path")

    def stream_consumed(self) -> int:
        return self._library.elesim_arm_consumed(self._handle)

    def manual_q(self, q: tuple[float, float, float, float]) -> None:
        values = (ctypes.c_double * 4)(*q)
        self._call("elesim_arm_manual_q", values)

    def select_imu_model(self, model: ImuModelDefinition) -> None:
        program = _native_program(model)
        self._call(
            "elesim_arm_select_model", model.model_id.encode("ascii"),
            int(model.version), ctypes.byref(program),
        )

    def submit_imu(self, rpy: tuple[float, float, float], sampled_monotonic_s: float) -> None:
        sample = _ImuSample((ctypes.c_double * 3)(*rpy), float(sampled_monotonic_s))
        self._call("elesim_arm_submit_imu", ctypes.byref(sample))

    def command_claw_deg(self, degrees: float) -> None:
        self._call("elesim_arm_command_claw", float(degrees))

    def set_arm_profile(self, profile: str) -> None:
        if profile not in ("normal", "compliant"):
            raise ValueError("invalid arm profile")
        self._call("elesim_arm_set_profile", int(profile == "compliant"))

    def set_motor_tuning(
        self, motor_id: int, *, position: tuple[int, int, int] | None = None,
        goal_current_ma: int | None = None,
    ) -> None:
        """Verify a live position PID (P,I,D) and/or current cap for this torque cycle."""
        if type(motor_id) is not int or not 1 <= motor_id <= 4:
            raise ValueError("motor_id must be an integer in 1..4")
        if position is None and goal_current_ma is None:
            raise ValueError("position PID or goal_current_ma is required")
        pid = None
        if position is not None:
            if (not isinstance(position, (tuple, list)) or len(position) != 3 or
                    any(type(v) is not int or not 0 <= v <= 16383 for v in position)):
                raise ValueError("position PID requires three integers in 0..16383")
            pid = (ctypes.c_int32 * 3)(*position)
        if goal_current_ma is not None:
            validate_goal_current_ma(goal_current_ma)
        self._call("elesim_arm_set_motor_tuning", motor_id, pid,
                   -1 if goal_current_ma is None else goal_current_ma)

    def torque_on_all(self) -> None:
        self._call("elesim_arm_torque_on")

    def torque_off_all(self) -> None:
        self._call("elesim_arm_torque_off")

    def safe_hold_arm(self) -> None:
        self._call("elesim_arm_safe_hold")

    def clear_fault(self) -> None:
        self._call("elesim_arm_clear_fault")

    def reboot_faulted_motor(self) -> int:
        motor_id = ctypes.c_int32()
        self._call("elesim_arm_reboot_faulted_motor", ctypes.byref(motor_id))
        return int(motor_id.value)

    def snapshot(self) -> NativeArmState:
        if not self._handle:
            raise RuntimeError("Robot C++ arm controller is closed")
        result = _ArmSnapshot()
        fault = ctypes.create_string_buffer(512)
        holding = ctypes.c_int32()
        args = (self._handle, ctypes.byref(result), fault, len(fault))
        extended = getattr(self._library, "elesim_arm_snapshot_with_hold", None)
        axes = getattr(self._library, "elesim_arm_snapshot_axes", None)
        torque = None
        if axes is not None:
            values = (ctypes.c_int32 * 5)()
            rc = axes(*args, ctypes.byref(holding), values)
            torque = {key: None if value < 0 else bool(value)
                      for key, value in zip(self.ids, values)}
        elif extended is not None:
            rc = extended(*args, ctypes.byref(holding))
        else:
            rc = self._library.elesim_arm_snapshot(*args)
        if rc != 0:
            raise RuntimeError(fault.value.decode("utf-8", errors="replace"))
        return NativeArmState(
            sampled_at=float(result.sampled_monotonic_s),
            ticks={key: int(result.ticks[index]) for index, key in enumerate(self.ids)},
            currents_ma={key: int(result.currents_ma[index]) for index, key in enumerate(MOTOR_IDS[:4])},
            claw_load_permille=int(result.claw_load_permille) if self.claw_enabled else None,
            torque_enabled=bool(result.torque_enabled),
            read_failures=int(result.read_failures),
            fault=fault.value.decode("utf-8", errors="replace"),
            valid=bool(result.valid),
            communication_hold=bool(holding.value),
            torque_by_id=torque,
            model_id=result.model_id.decode("ascii", errors="replace"),
            model_version=int(result.model_version),
            imu_valid=bool(result.imu_valid),
        )


def load_hardware(
    device: str,
    *,
    hardware_cfg: HardwareConfig,
    mapping_cfg: SimMappingConfig,
    safety_cfg: SafetyConfig,
) -> tuple[NativeArm, dict[int, int]]:
    hardware = NativeArm(
        device,
        hardware=hardware_cfg,
        mapping=mapping_cfg,
        safety=safety_cfg,
    )
    return hardware, dict(hardware.direction)


__all__ = [
    "DXL_CURRENT_UNIT_MA",
    "NativeArm",
    "NativeArmState",
    "deg_to_tick_0_360",
    "tick_to_deg_0_360",
    "load_hardware",
]
