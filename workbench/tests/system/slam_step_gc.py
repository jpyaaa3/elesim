"""Observe this Sim interpreter's cyclic GC on the steps.json wall clock.

An overlapping collection is a timing correlation. The interval can include
time the collecting thread spent descheduled or blocked by other work.
"""
from contextlib import contextmanager
import gc
from threading import get_ident
from time import perf_counter


_LIMIT = 2048


class _GcLog:
    def __init__(self):
        self.owner = get_ident()
        self.events = []
        self.dropped = self.incomplete = 0
        self.pending = None

    def observe(self, phase, info):
        now = perf_counter()
        generation = info["generation"]
        thread = get_ident()
        # CPython serializes cyclic collections within an interpreter.
        if phase == "start":
            if self.pending is not None:
                self.incomplete += 1
            self.pending = (now, generation, thread)
        elif phase == "stop":
            pending, self.pending = self.pending, None
            if pending is None or pending[1:] != (generation, thread):
                self.incomplete += 1
            elif len(self.events) >= _LIMIT:
                self.dropped += 1
            else:
                start = pending[0]
                self.events.append(dict(t_start=start, t_end=now, generation=generation,
                                        duration_ms=(now-start)*1000., thread_id=thread,
                                        on_sim_thread=thread == self.owner))

    def report(self):
        return dict(clock="perf_counter", sim_thread_id=self.owner, events=self.events.copy(),
                    dropped=self.dropped, incomplete=self.incomplete + int(self.pending is not None))


@contextmanager
def observe_gc(timing):
    """Attach inside reset_loop and leave all existing collectors and callbacks intact."""
    log = _GcLog()
    callback = log.observe
    gc.callbacks.append(callback)
    try:
        yield log
    finally:
        for i, registered in enumerate(gc.callbacks):
            if registered is callback:
                del gc.callbacks[i]
                break
