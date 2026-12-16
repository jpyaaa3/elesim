"""Diagnostic estimator lifecycle and bounded asynchronous JSONL recording.

No motion path consumes these estimates. The CLI calibrates/replays saved samples.
"""
from __future__ import annotations

import argparse
import copy
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from elesim_pilot.arm_residual import Calibration, ResidualEstimator, calibrate_mounts


_CONTEXT_KEYS = ("n_seg", "bend_joint_names", "linear_joint_name", "roll_joint_name",
                 "part_pose_root", "part_rot_root", "fk_root_link", "fk_joint_chain",
                 "terminal_link_name", "old_tip_local_offset", "grasp_offset_node_local",
                 "spawn_xyz", "spawn_euler_deg", "base_world_T")
_TELEMETRY_KEYS = ("q", "q_source", "measurement_monotonic_s", "measurement_time_s", "imu_reader",
                   "motor_currents_ma", "go2")


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported residual record value: {type(value).__name__}")


class ResidualRecorder:
    """At most 128 queued records and 64 MiB on disk; never blocks DDS on I/O."""
    MAX_BYTES = 64 * 1024 * 1024

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        # Exclusive creation prevents an accidental restart from destroying evidence.
        self._file = self.path.open("x", encoding="utf-8")
        self._queue: queue.Queue = queue.Queue(maxsize=128)
        self._stop = threading.Event()
        self.error = ""
        self.dropped = 0
        self.records = 0
        self._thread = threading.Thread(target=self._run, name="residual-log", daemon=True)
        self._thread.start()

    def submit(self, record: dict) -> None:
        if self.error:
            return
        # Clone only, serialization and disk writes belong to the worker.
        try:
            self._queue.put_nowait(copy.deepcopy(record))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        total = 0
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    record = self._queue.get(timeout=.1)
                except queue.Empty:
                    continue
                line = json.dumps(record, default=_json_value, allow_nan=False) + "\n"
                total += len(line.encode())
                if total > self.MAX_BYTES:
                    raise ValueError("64 MiB recording limit reached; start a new recording file")
                self._file.write(line)
                self._file.flush()
                self.records += 1
        except Exception as exc:
            self.error = str(exc)[:256]
        finally:
            self._file.close()

    def status(self) -> dict:
        return {"records": self.records, "dropped": self.dropped, "error": self.error}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            self.error = "recorder did not stop within 2 seconds"


class ResidualMonitor:
    def __init__(self, calibration: Calibration | None = None, *, recorder=None, clock=time.monotonic):
        self.estimator = ResidualEstimator(calibration) if calibration is not None else None
        self.recorder = recorder
        self.clock = clock
        self._lock = threading.RLock()
        self._route = ("", "")
        self._received = None
        self._motor_stamp = None
        self._motor_changed_at = None
        self._input_age = 0.0
        self._last_record = -float("inf")
        self._status = self._invalid("residual calibration not configured")

    @staticmethod
    def _invalid(reason):
        return {"schema_version": 1, "valid": False, "reason": reason}

    def clear(self, reason="selected Robot changed"):
        with self._lock:
            self._route = ("", "")
            self._received = None
            self._motor_stamp = None
            self._motor_changed_at = None
            self._input_age = 0.0
            self._status = self._invalid(reason)
            if self.estimator:
                self.estimator.reset()

    def update(self, payload: dict, context: dict, *, source_id: str, source_boot_id: str):
        with self._lock:
            now = self.clock()
            route = (source_id, source_boot_id)
            if not all(route):
                self.clear("exact Robot endpoint and boot required")
                return
            if route != self._route or (self._received is not None and now-self._received > 1):
                self.clear()
            self._route, self._received = route, now
            stamp = payload.get("measurement_monotonic_s")
            if stamp != self._motor_stamp:
                if self._motor_stamp is not None and isinstance(stamp, (int, float)) and stamp < self._motor_stamp:
                    self.clear("motor sample time moved backwards")
                    return
                self._motor_stamp, self._motor_changed_at = stamp, now
            sensors = (payload.get("imu_reader") or {}).get("sensors") or {}
            ages = [s.get("received_age_s", 0) for s in sensors.values() if isinstance(s, dict)]
            self._input_age = max((v for v in ages if isinstance(v, (int, float))), default=0.0)
            if self.estimator:
                self._status = self.estimator.estimate(payload, context)
            else:
                self._status = self._invalid("residual calibration not configured; raw recording available")
            self._status.update(source_id=source_id, source_boot_id=source_boot_id)
            if self.recorder is not None and now-self._last_record >= .1:
                self._last_record = now
                record = {"schema_version": 1, "pilot_monotonic_s": now, "pilot_time_s": time.time(),
                          "source_id": source_id, "source_boot_id": source_boot_id,
                          "telemetry": {k: payload[k] for k in _TELEMETRY_KEYS if k in payload},
                          "context": {k: context[k] for k in _CONTEXT_KEYS if k in context},
                          "estimate": self._status}
                self.recorder.submit(record)

    def unavailable(self, reason: str):
        self.clear(reason)

    def snapshot(self) -> dict:
        with self._lock:
            age = None if self._received is None else self.clock()-self._received
            max_age = self.estimator.calibration.raw["max_age_s"] if self.estimator else .2
            motor_age = None if self._motor_changed_at is None else self.clock()-self._motor_changed_at
            if age is not None and (age+self._input_age > max_age or (motor_age is not None and motor_age > max_age)):
                status = self._invalid("selected Robot telemetry is stale")
            else:
                status = copy.deepcopy(self._status)
                # Sensor age was measured at Robot publication; also include time since reception.
                if age is not None and age < 0:
                    status = self._invalid("Pilot clock moved backwards")
            if self.recorder:
                status["recorder"] = self.recorder.status()
            return status


def attach_residual_monitor(connection, service, *, calibration=None, recorder=None):
    """Add read-only diagnostics to existing telemetry/target callbacks.

    Wrapping preserves each deployment's existing workflows. No motion callback
    is installed or replaced, and only the selected exact Robot boot is used.
    """
    if getattr(connection, "residual_monitor", None) is not None:
        raise ValueError("residual monitor is already attached")
    monitor = ResidualMonitor(calibration, recorder=recorder)
    previous_telemetry = connection.telemetry_observer
    previous_target = connection.on_target_changed

    def telemetry(payload, **source):
        try:
            if previous_telemetry is not None:
                previous_telemetry(payload, **source)
        finally:
            descriptor = next((d for d in connection.endpoints
                               if d.get("endpoint_id") == connection.active_target), {})
            if (descriptor.get("role") != "robot" or source.get("source_id") != connection.active_target
                    or source.get("source_boot_id") != descriptor.get("instance_id")):
                monitor.unavailable("select an exact Robot boot for residual estimation")
            else:
                try:
                    context = service._ik_context_for_host(service.current_host_state())
                    monitor.update(payload, context, **source)
                except Exception as exc:
                    monitor.unavailable(f"residual input unavailable: {str(exc)[:256]}")

    def target_changed(target):
        try:
            if previous_target is not None:
                previous_target(target)
        finally:
            monitor.clear()

    connection.residual_monitor = monitor
    connection.telemetry_observer = telemetry
    connection.on_target_changed = target_changed
    return monitor


def records(path):
    with Path(path).open() as stream:
        for line in stream:
            if len(line) > 256*1024:
                raise ValueError("residual record exceeds 256 KiB")
            record = json.loads(line)
            if record.get("schema_version") != 1:
                raise ValueError("unsupported residual recording schema")
            yield record


def main():
    parser = argparse.ArgumentParser(description="Offline residual calibration/replay (no hardware commands)")
    sub = parser.add_subparsers(dest="operation", required=True)
    calibration = sub.add_parser("calibrate", help="use one externally verified straight-arm pose")
    calibration.add_argument("--recording", required=True)
    calibration.add_argument("--sample", type=int, required=True, help="zero-based JSONL sample index")
    calibration.add_argument("--reference-q", type=float, nargs=4, required=True,
                             metavar=("LINEAR_M", "ROLL_RAD", "BEND1_RAD", "BEND2_RAD"))
    calibration.add_argument("--output", required=True)
    calibration.add_argument("--allow-unverified", action="store_true",
                             help="diagnostic reference only; estimates remain provisional/invalid")
    replay = sub.add_parser("replay")
    replay.add_argument("--recording", required=True)
    replay.add_argument("--calibration", required=True)
    args = parser.parse_args()
    if args.operation == "calibrate":
        if args.sample < 0:
            parser.error("--sample must be nonnegative")
        record = next((r for i, r in enumerate(records(args.recording)) if i == args.sample), None)
        if record is None:
            parser.error("sample index not present in recording")
        result = calibrate_mounts(record["telemetry"], record["context"], args.reference_q,
                                  allow_unverified=args.allow_unverified)
        with Path(args.output).open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
        print(f"Wrote IMU-only mounting calibration: {args.output}. Beta/C are not identified.")
    else:
        monitor = ResidualMonitor(Calibration.load(args.calibration))
        # Replay estimates are source-time diagnostics; no local wall-clock age comparison.
        route = None
        for record in records(args.recording):
            current_route = (record["source_id"], record["source_boot_id"])
            if current_route != route:
                monitor.estimator.reset()
                route = current_route
            result = monitor.estimator.estimate(record["telemetry"], record["context"])
            print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
