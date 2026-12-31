"""Optional Linux CPU masks inherited by Sim workers from their owner."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class _Placement:
    core: int
    workers: frozenset[int]


_placement = ContextVar("sim_worker_placement", default=None)


def _allowed():
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("simulation.runtime.physics_core requires Linux CPU affinity")
    return os.sched_getaffinity(0)


@contextmanager
def _use(cpus, previous):
    # PID 0 changes only the calling thread. Existing threads and sibling
    # applications keep their masks. Children inherit the mask at creation.
    os.sched_setaffinity(0, cpus)
    try:
        yield
    finally:
        os.sched_setaffinity(0, previous)


@contextmanager
def worker_affinity(core, *, isolate_workers):
    """Scope startup before DDS, media and sensor workers are created."""
    placement = _placement.get()
    if placement is not None:
        # Both the distributed entry point and the standalone runtime can
        # own startup. Never expand the mask by nesting their scopes.
        if not isolate_workers or core != placement.core:
            raise RuntimeError("physics worker placement changed during startup")
        yield
        return
    if not isolate_workers:
        yield
        return
    allowed = _allowed()
    if core not in allowed:
        raise RuntimeError(f"simulation.runtime.physics_core {core} is outside the allowed CPU set")
    placement = _Placement(core, frozenset(allowed - {core}))
    if not placement.workers:
        raise RuntimeError("physics_isolate_workers requires at least two allowed logical CPUs")
    with _use(placement.workers, allowed):
        token = _placement.set(placement)
        try:
            yield
        finally:
            _placement.reset(token)


@contextmanager
def restarting_workers():
    """Scene rebuild and rollback can spawn replacements from the pinned loop."""
    placement = _placement.get()
    if placement is None:
        yield
        return
    with _use(placement.workers, _allowed()):
        yield


@contextmanager
def physics_affinity(core):
    placement = _placement.get()
    if placement is not None and core != placement.core:
        raise RuntimeError("physics core changed after Sim workers started")
    if core == -1:
        yield
        return
    previous = _allowed()
    if placement is None and core not in previous:
        raise RuntimeError(f"simulation.runtime.physics_core {core} is outside the allowed CPU set")
    with _use({core}, previous):
        print(f"[runtime] simulation thread on logical CPU {core}", flush=True)
        yield
