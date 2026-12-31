"""CPU-only input staging experiment for the Sim SLAM step probe.

Enter after the normal arm API timers are installed, before the first step.
Use separate processes for baseline, verify and timed runs. Verification adds
one reference speed read and one force-range readback to every checked step.
The timed variant runs those comparisons during warmup only.
"""
from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np


MOTOR_FIELDS = ("motor_gather", "motor_stage", "motor_check", "motor_total")


def _require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def _match(actual, reference, name):
    # Preserve the solver precision, including negative zeros.
    _require(actual.shape == reference.shape and actual.dtype == reference.dtype
             and actual.tobytes() == reference.tobytes(), f"different {name}")


class _CpuEntity:
    """Adapt only the existing position actuator's three public API calls."""

    def __init__(self, timing, verify):
        import torch

        self.torch, self.timing, self.verify = torch, timing, verify
        self.mover = timing.scene.mover
        self.entity = self.mover.entity
        self.servo = self.mover._actuator
        servo = self.servo
        _require(self.mover.control_mode == "position" and servo is not None
                 and servo.entity is self.entity and servo.motors is not None
                 and not servo.integrating and not np.any(servo.ki),
                 "expected position mode with four motors and zero Ki")
        self._solver = self.entity._solver
        _require(self._solver.n_envs == 0 and not getattr(self._solver, "_requires_grad", False),
                 "expected an unbatched non-differentiable solver")
        self.dofs = servo.dofs
        self.axes = tuple(servo.motor_dofs)
        self.drivers = np.asarray(servo.drivers, dtype=np.intp)
        _require(isinstance(self.dofs, range) and self.dofs.step == 1 and len(self.dofs) == 14
                 and 0 <= self.dofs.start and self.dofs.stop <= self.entity.n_dofs
                 and len(self.axes) == len(set(self.axes)) == 4 and self.drivers.shape == (4,)
                 and np.all((self.drivers >= 0) & (self.drivers < len(self.dofs)))
                 and self.axes == tuple(self.dofs[i] for i in self.drivers),
                 "expected contiguous arm and claw DOFs with four ordered drivers")
        self.reads = self.bounds = self.writes = self.checked = 0
        self.buffers = None

    def __getattr__(self, name):
        # Leave all unrelated API calls, in particular the actuator's force
        # disable path, on the original entity even inside the probe.
        return getattr(self.entity, name)

    def _cpu(self, tensor, count):
        _require(isinstance(tensor, self.torch.Tensor) and tensor.device.type == "cpu"
                 and tensor.dtype in (self.torch.float32, self.torch.float64)
                 and not tensor.requires_grad and tuple(tensor.shape) == (count,),
                 "expected an unbatched CPU float tensor")
        if self.buffers is not None:
            _require(tensor.dtype == self.dtype, "changed solver precision")
        return tensor.detach().numpy()

    def get_dofs_velocity(self, *, dofs_idx_local):
        self.begin = perf_counter()
        timing = self.timing
        _require(timing.in_command and timing.scene.mover is self.mover
                 and self.mover._actuator is self.servo and self.mover.entity is self.entity
                 and self.entity._solver is self._solver and tuple(dofs_idx_local) == self.axes
                 and self.reads == self.writes == len(timing.rows), "unexpected motor read or binding")
        self.row = timing.current
        self.check = self.verify or timing.phase == "warmup"
        # Genesis can use a slice for a range. Select just the same four
        # drivers on the host, owning their values before any setter runs.
        speed = self.entity.get_dofs_velocity(dofs_idx_local=self.dofs)
        start = perf_counter()
        measured = self._cpu(speed, len(self.dofs))[self.drivers]
        if self.buffers is None:
            self.dtype = speed.dtype
            self.buffers = tuple(speed.new_empty((n,)) for n in (4, 4, 14, 14))
            self.slots = tuple(t.numpy() for t in self.buffers)
        _require(np.isfinite(measured).all(), "non-finite measured motor speed")
        self.row["motor_gather"] = 1000.*(perf_counter()-start)
        self.row["motor_stage"] = self.row["motor_check"] = 0.
        if self.check:
            start = perf_counter()
            original = self.entity.get_dofs_velocity(dofs_idx_local=dofs_idx_local)
            _match(measured, self._cpu(original, 4), "measured driver speeds")
            self.row["motor_check"] += 1000.*(perf_counter()-start)
        self.reads += 1
        return measured

    def _stage(self, offset, a, b):
        # Submit Torch inputs in the destination dtype to avoid Genesis'
        # generic list/NumPy assignment and subsequent broadcast conversion.
        start = perf_counter()
        for i, value in enumerate((a, b), offset):
            slot = self.slots[i]
            raw = np.asarray(value)
            _require(raw.shape == slot.shape and raw.dtype.kind == "f", "invalid motor input shape")
            slot[:] = raw
            _require(np.isfinite(slot).all(), "non-finite motor input")
        self.row["motor_stage"] += 1000.*(perf_counter()-start)
        if self.check:
            start = perf_counter()
            for i, value in enumerate((a, b), offset):
                expected = self.torch.as_tensor(value, dtype=self.dtype, device="cpu").numpy()
                _match(self.buffers[i].numpy(), expected, ("lo", "hi", "position", "velocity")[i])
            self.row["motor_check"] += 1000.*(perf_counter()-start)

    def set_dofs_force_range(self, lo, hi, *, dofs_idx_local):
        _require(self.timing.in_command and self.reads == self.bounds+1
                 and self.timing.current is self.row and tuple(dofs_idx_local) == self.axes,
                 "unexpected motor force write")
        self._stage(0, lo, hi)
        self.entity.set_dofs_force_range(self.buffers[0], self.buffers[1], dofs_idx_local=dofs_idx_local)
        self.bounds += 1
        if self.check:
            start = perf_counter()
            applied = self.entity.get_dofs_force_range(dofs_idx_local=dofs_idx_local)
            for actual, expected in zip(applied, (lo, hi), strict=True):
                _match(self._cpu(actual, 4), np.asarray(expected, dtype=self.slots[0].dtype),
                       "applied motor force range")
            self.row["motor_check"] += 1000.*(perf_counter()-start)

    def control_dofs_position_velocity(self, position, velocity, *, dofs_idx_local):
        _require(self.timing.in_command and self.bounds == self.writes+1
                 and self.timing.current is self.row and dofs_idx_local == self.dofs,
                 "unexpected motor target write")
        self._stage(2, position, velocity)
        self.entity.control_dofs_position_velocity(self.buffers[2], self.buffers[3],
                                                   dofs_idx_local=dofs_idx_local)
        self.writes += 1
        self.checked += int(self.check)
        self.row["motor_verified"] = self.check
        self.row["motor_total"] = 1000.*(perf_counter()-self.begin)

    def report(self):
        rows = self.timing.rows
        _require(rows and self.reads == self.bounds == self.writes == len(rows)
                 and all(row["motor_verified"] == (self.verify or row["phase"] == "warmup") for row in rows)
                 and self.checked == sum(row["motor_verified"] for row in rows) > 0,
                 "incomplete arm writes or verification")
        return dict(mode="verify" if self.verify else "fast", dtype=str(self.dtype),
                    arm_dofs=list(self.dofs), motor_dofs=self.axes, reads=self.reads,
                    force_writes=self.bounds, target_writes=self.writes, verified=self.checked)


@contextmanager
def efficient_actuation(timing, verify=False):
    """Patch this trial's servo only. All command and motor calculations stay live."""
    proxy = _CpuEntity(timing, verify)
    with patch.object(proxy.servo, "entity", proxy):
        yield proxy
