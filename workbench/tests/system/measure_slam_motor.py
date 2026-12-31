"""Fixed-base motor transfer experiment using the r63 SLAM step workload.

Run baseline and packed in separate processes, using fresh output directories.
The production actuator computes every command and force envelope. Only this
probe defers the two public writes to allow a single, blocking CUDA transfer.
The verify variant reads the entire packet back every tick and is untimed for
comparison purposes. Packed performs device readback during warmup only.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from workbench.tests.system import measure_slam_step as step


def _require(valid, reason):
    if not valid:
        raise AssertionError(reason)


def _stage(slots, values):
    """Check exact bytes, including signed zeros, in the real solver precision."""
    _require(len(slots) == len(values) == 4, "expected lo, hi, position and velocity")
    for slot, value in zip(slots, values):
        original = np.asarray(value)
        _require(original.shape == slot.shape and np.isfinite(original).all(), "invalid control field")
        slot[:] = original
    for slot, value in zip(slots, values):
        _require(np.isfinite(slot).all() and slot.tobytes() == np.asarray(value, dtype=slot.dtype).tobytes(),
                 "packed command differs from original control")


class _PackedEntity:
    """Intercept only the fixed-scene actuator's public API, never solver fields."""

    def __init__(self, servo, timing):
        self.entity = servo.entity
        self.servo, self.timing = servo, timing
        self._solver = self.entity._solver
        _require(self._solver.n_envs == 0 and not getattr(self._solver, "_requires_grad", False)
                 and not getattr(self._solver, "_subscribers", None)
                 and getattr(self._solver, "_prescribed_view", None) is None,
                 "expected an unbatched physical solver without subscribers or prescribed motion")
        _require(isinstance(servo.dofs, range) and servo.dofs.step == 1 and len(servo.dofs) == 14
                 and servo.motors is not None and not servo.integrating
                 and servo.motors.settings.profile == "normal" and not np.any(servo.ki),
                 "requires the normal 10-node arm, both claws and zero Ki")
        self.dofs = tuple(servo.dofs)
        self.axes = tuple(servo.motor_dofs)
        _require(len(set(self.axes)) == 4 and self.axes == tuple(self.dofs[i] for i in servo.drivers),
                 "invalid four-driver layout")
        self.packet = self.limits = None
        self.reads = self.writes = self.checked = 0

    def _allocate(self, speed):
        import torch

        _require(speed.dtype in (torch.float32, torch.float64), "unsupported solver precision")
        sizes = (4, 4, len(self.dofs), len(self.dofs))
        self.packet = speed.new_empty((sum(sizes),))
        self.host = torch.empty(sum(sizes), dtype=speed.dtype, device="cpu", pin_memory=True)
        self.slots = tuple(v.numpy() for v in self.host.split(sizes))
        self.views = self.packet.split(sizes)

    def get_dofs_velocity(self, *, dofs_idx_local):
        _require(self.timing.in_command and self.reads == self.writes and tuple(dofs_idx_local) == self.axes,
                 "unexpected velocity query or incomplete prior write")
        speed = self.entity.get_dofs_velocity(dofs_idx_local=dofs_idx_local)
        _require(speed.is_cuda and not speed.requires_grad and tuple(speed.shape) == (4,),
                 "expected four measured CUDA motor velocities")
        if self.packet is None:
            self._allocate(speed)
        _require(speed.device == self.packet.device and speed.dtype == self.packet.dtype,
                 "solver binding changed")
        self.reads += 1
        self.read_at = time.perf_counter()
        return speed

    def set_dofs_force_range(self, lo, hi, *, dofs_idx_local):
        _require(self.limits is None and self.reads == self.writes + 1
                 and tuple(dofs_idx_local) == self.axes, "unexpected force-limit write")
        self.timing.current["velocity_readback_and_bounds"] = (time.perf_counter()-self.read_at)*1000.
        self.limits = lo, hi, dofs_idx_local

    def control_dofs_position_velocity(self, position, velocity, *, dofs_idx_local):
        started = time.perf_counter()
        _require(self.limits is not None and tuple(dofs_idx_local) == self.dofs
                 and self.entity is self.timing.scene.mover.entity, "unexpected arm write or rebind")
        lo, hi, drivers = self.limits
        _require(tuple(drivers) == self.axes and np.array_equal(lo, self.servo.lo[self.servo.drivers])
                 and np.array_equal(hi, self.servo.hi[self.servo.drivers]), "force envelope changed")
        _stage(self.slots, (lo, hi, position, velocity))
        copying = time.perf_counter()
        # One blocking copy. All views and writes use the current simulation
        # stream, and the host slot cannot be reused before DMA completes.
        self.packet.copy_(self.host, non_blocking=False)
        copied = time.perf_counter()
        verify = self.timing.phase == "warmup" or self.timing.args.mode == "verify"
        if verify:
            _require(self.packet.cpu().numpy().tobytes() == self.host.numpy().tobytes(),
                     "CUDA packet differs from original control")
        else:
            _require(self.checked >= self.timing.args.warmup, "incomplete CUDA preflight")
        low, high, q, dq = self.views
        sending = time.perf_counter()
        # No fallback after either call. A partial write must abort the probe.
        self.entity.set_dofs_force_range(low, high, dofs_idx_local=drivers)
        self.entity.control_dofs_position_velocity(q, dq, dofs_idx_local=dofs_idx_local)
        if verify:
            actual = self.entity.get_dofs_force_range(dofs_idx_local=drivers)
            _require(len(actual) == 2, "missing force-range readback")
            for received, expected in zip(actual, self.slots[:2]):
                if hasattr(received, "detach"):
                    received = received.detach().cpu().numpy()
                _require(np.array_equal(np.asarray(received).reshape(-1), expected),
                         "Genesis applied different force limits")
            self.checked += 1
        self.limits = None
        self.writes += 1
        self.timing.current.update(motor_stage=(copying-started)*1000., motor_h2d=(copied-copying)*1000.,
                                   motor_check=(sending-copied)*1000., motor_readback=verify)


class _PackedTiming(step._Timing):
    def _time_actuation(self):
        super()._time_actuation()
        servo = self.scene.mover._actuator
        _require(servo is not None and self.scene.go2 is None and self.scene.go2_entity is not None,
                 "fixed Go2 with real position actuator required")
        self.proxy = _PackedEntity(servo, self)
        self.probes.enter_context(patch.object(servo, "entity", self.proxy))

    def report_if_due(self):
        _require(self.proxy.writes == self.proxy.reads == len(self.rows) + 1
                 and self.proxy.limits is None, "expected one measured motor command per tick")
        super().report_if_due()


def _run(args):
    report = dict(mode=args.mode, complete=False, comparable=args.mode != "verify",
                  output=str(args.output), phases={})
    factory = step._Timing if args.mode == "baseline" else _PackedTiming
    instances = []

    def timing(*values):
        instance = factory(*values)
        instances.append(instance)
        return instance

    try:
        with patch.object(step, "_Timing", timing):
            step.run(args)
        measured, = instances
        if args.mode != "baseline":
            proxy = measured.proxy
            report.update(arm_dofs=proxy.dofs, motor_dofs=proxy.axes, dtype=str(proxy.packet.dtype),
                          writes=proxy.writes, cuda_checks=proxy.checked)
        for phase in measured.stamps:
            rows = [row for row in measured.rows if row["phase"] == phase]
            _require(len(rows) == args.steps, "missing measurement ticks")
            if args.mode != "baseline":
                _require(all(row["motor_readback"] == (args.mode == "verify") for row in rows),
                         "unexpected readback policy")
            totals = [row["set_dofs_force_range"] + row["control_dofs_position_velocity"]
                      + sum(row.get(key, 0.) for key in ("motor_stage", "motor_h2d", "motor_check"))
                      for row in rows]
            metrics = {name: step._stats([row[name] for row in rows])
                       for name in ("interval", "command", "get_dofs_velocity", "set_dofs_force_range",
                                    "control_dofs_position_velocity", "velocity_readback_and_bounds",
                                    "motor_stage", "motor_h2d", "motor_check") if name in rows[0]}
            metrics["writes_including_stage"] = step._stats(totals)
            report["phases"][phase] = metrics
        report["complete"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if args.output.is_dir():
            step._save(args.output/"motor.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "packed", "verify"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", type=int, default=187)
    parser.add_argument("--quiet", action="store_true", help="also measure without new sensor requests")
    parser.set_defaults(fixed=True, profile_arm=True, fence=False, steps=500, warmup=200,
                        icp_points=1536, rgb_only=True, small_observer=True, lidar_hz=10.,
                        startup_timeout=None)
    args = parser.parse_args()
    args.output = args.output.absolute()
    if args.output.exists():
        parser.error("a fresh output directory is required")
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    _run(args)


if __name__ == "__main__":
    main()
