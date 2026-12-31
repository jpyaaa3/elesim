"""Isolated Sim experiment for reading MPPI forces through DLPack."""
from contextlib import contextmanager
from threading import get_ident
from unittest.mock import patch

import numpy as np

from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver


class _Readback:
    def __init__(self, source, transfer):
        self.source = source
        self.transfer = transfer
        self.view = self.value = None

    def copy_to_host_async(self):
        # Import on the consumer stream. Delay CPU materialization until
        # the original controller has finished the swing calculation.
        self.view = self.transfer(self.source)

    def block_until_ready(self):
        return self.source.block_until_ready()

    def __array__(self, dtype=None, copy=None):
        if self.value is None:
            value = self.view.cpu().numpy()
            if value.shape != (13,) or value.dtype != np.float32:
                raise ValueError("expected 12 MPPI forces and one cost in float32")
            self.value = value
        return np.array(self.value, dtype=dtype, copy=True) if copy else np.asarray(self.value, dtype=dtype)

    def verify(self):
        if self.value is None:
            raise AssertionError("MPPI feedback was never consumed")
        original = np.asarray(self.source)
        if (original.shape != self.value.shape or original.dtype != self.value.dtype or
                original.tobytes() != self.value.tobytes()):
            raise AssertionError("MPPI feedback bytes differ")


@contextmanager
def readback_trial(timing, mode):
    """Audit the selected feedback after the loop, without re-running the solve."""
    import torch

    solver = timing.scene.go2._controller._solver
    if (mode not in ("alternate", "dlpack") or solver.backend != "jax_mppi"
            or not isinstance(solver._solver, JaxMppiSolver)):
        raise ValueError("feedback trial requires Sim JAX MPPI")
    backend = solver._solver
    transfer = torch.utils.dlpack.from_dlpack
    transfer(backend._key).cpu()
    submit = backend._optimize
    owner = get_ident()
    pending = []
    limit = timing.args.warmup + timing.args.steps * (3 if timing.args.quiet else 2)
    calls = 0

    def optimize(*args, **kwargs):
        nonlocal calls
        if get_ident() != owner:
            return submit(*args, **kwargs)
        if calls >= limit or "readback_dlpack" in timing.current:
            raise AssertionError("expected at most one MPPI solve per step")
        use_bridge = mode == "dlpack" or calls % 4 in (1, 2)
        timing.current["readback_dlpack"] = use_bridge
        calls += 1
        solution, key, feedback = submit(*args, **kwargs)
        if use_bridge:
            feedback = _Readback(feedback, transfer)
            pending.append(feedback)
        return solution, key, feedback

    def report():
        if not pending:
            raise AssertionError("no MPPI feedback to verify")
        for feedback in pending:
            feedback.verify()
        return dict(mode=mode, solves=calls, verified=len(pending))

    with patch.object(backend, "_optimize", optimize):
        yield report
