"""Compare implicit and explicit JAX packet transfers for the CPU Sim walk trial.

Enter before profile_solver and run verification separately from timing. The
existing jitted function still owns GPU placement. Both paths require a host
upload, but the direct path hands the fresh packet straight to that function.
"""
from contextlib import contextmanager
from threading import get_ident
from time import perf_counter
from unittest.mock import patch

import numpy as np

from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver


def _example(backend):
    """Dense equivalent of the solver's 18 kg warmup, in body-relative coordinates."""
    horizon = backend.horizon
    feet = np.array([[.2, .12, -.3], [.2, -.12, -.3], [-.2, .12, -.3], [-.2, -.12, -.3]])
    support = np.ones((horizon, 4))
    inertia = np.diag([.2, .5, .5]).astype(np.float32)
    return backend._input_layout.pack((
        np.zeros(12), np.zeros(12), np.broadcast_to(feet, (horizon, 4, 3)),
        support, support, 18., inertia, np.linalg.inv(inertia), False, 0.,
        np.zeros((4, 3)), 0., 0., np.zeros(4), np.zeros((horizon, 4, 6, 3)),
        np.zeros((horizon, 4, 6)), np.ones((horizon, 4, 6))))


def _compare(actual, expected, horizon):
    fields = (("solution", (horizon, 4, 3), np.float32),
              ("key", (2,), np.uint32), ("feedback", (13,), np.float32))
    for (name, shape, dtype), direct, original in zip(fields, actual, expected, strict=True):
        a, b = np.asarray(direct), np.asarray(original)
        if a.shape != b.shape or a.shape != shape or a.dtype != b.dtype or a.dtype != dtype:
            raise AssertionError(f"unexpected MPPI {name} layout")
        if a.tobytes() != b.tobytes():
            raise AssertionError(f"MPPI {name} bytes differ")


class _PacketTrial:
    def __init__(self, backend, verify):
        self.owner = get_ident()
        self.backend = backend
        self.device = backend.device
        self.layout = backend._input_layout
        self.jax = backend._jax
        self.original = backend._optimize
        self.verify = verify
        self.pending = None
        self.failed = False
        self.calls = self.verified = 0
        # The walking probe can stand still for its entire warmup. Exercise
        # both JIT signatures here without dispatching a control, accepting
        # feedback or advancing the live PRNG and warm start.
        start = perf_counter()
        packet = _example(backend)
        self.shape, self.packet_bytes = packet.shape, packet.nbytes
        self._both(packet, backend._zero_mean, backend._key)
        self.preflight_ms = (perf_counter()-start)*1000.

    def _both(self, packet, mean, key):
        actual = self.original(packet, mean, key)
        original = self.original(self.jax.device_put(packet, self.device), mean, key)
        _compare(actual, original, self.backend.horizon)
        return actual

    def __getattr__(self, name):
        return getattr(self.layout, name)

    def pack(self, *args, **kwargs):
        return self._observe(self.layout.pack(*args, **kwargs))

    def pack_compact(self, *args, **kwargs):
        return self._observe(self.layout.pack_compact(*args, **kwargs))

    def _observe(self, value):
        # The solver submits the owned host array straight to its bound JIT.
        # Capture identity at the producer, before any optimizer wrapper.
        if get_ident() != self.owner:
            return value
        if (self.pending is not None or self.failed or type(value) is not np.ndarray
                or value.shape != self.shape or value.dtype != np.float32
                or not value.flags.owndata or not value.flags.c_contiguous):
            raise AssertionError("unexpected MPPI host packet")
        self.pending = value
        return value

    def optimize(self, packet, mean, key):
        if get_ident() != self.owner:
            return self.original(packet, mean, key)
        if self.failed or self.pending is None or packet is not self.pending:
            raise AssertionError("MPPI optimizer did not receive the fresh host packet")
        self.pending = None
        self.failed = True
        if self.verify:
            result = self._both(packet, mean, key)
            self.verified += 1
        else:
            # Keep the production async result and the caller's commit point.
            result = self.original(packet, mean, key)
        self.calls += 1
        self.failed = False
        return result

    def report(self):
        if self.failed or self.pending is not None:
            raise AssertionError("incomplete MPPI packet trial")
        return dict(mode="verify" if self.verify else "fast", calls=self.calls, verified=self.verified,
                    preflight_verified=1, preflight_ms=self.preflight_ms, packet_bytes=self.packet_bytes)


@contextmanager
def direct_packet(timing, verify: bool):
    """Override only the selected controller's JAX dispatch attributes."""
    solver = timing.scene.go2._controller._solver
    if (solver.backend != "jax_mppi" or not isinstance(solver._solver, JaxMppiSolver)
            or type(verify) is not bool):
        raise ValueError("direct packet trial needs the Sim JaxMppiSolver and a boolean verify flag")
    backend = solver._solver
    trial = _PacketTrial(backend, verify)
    with patch.object(backend, "_input_layout", trial), patch.object(backend, "_optimize", trial.optimize):
        yield trial
