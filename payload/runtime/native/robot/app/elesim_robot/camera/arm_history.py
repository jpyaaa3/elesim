"""One Robot process and its camera child share a small measured encoder history."""
from __future__ import annotations

import math
import time


class CameraArmHistory:
    """Neither writer nor reader waits on a lock held by the other process.

    Native arm samples use CLOCK_MONOTONIC. The camera IMAGE stamp must be
    on the same host's wall clock. Keep both times to detect a clock step.
    """

    _CAPACITY = 16
    _STRIDE = 6  # sample monotonic, wall offset, linear, roll, bend1, bend2
    _MAX_GAP_S = .05
    _MAX_AGE_S = .15
    _MAX_CLOCK_STEP_S = .002
    _WAIT_S = .025

    def __init__(self, context):
        self._lock = context.Lock()
        self._samples = context.RawArray("d", self._CAPACITY * self._STRIDE)
        self._size = context.RawValue("i", 0)

    def submit(self, measurement) -> None:
        """Called after a control tick. Never trigger another hardware read."""
        if not self._lock.acquire(False):
            return
        try:
            if measurement is None:
                self._size.value = 0
                return
            stamp, q = measurement
            now = time.monotonic()
            offset = time.time() - now
            if (not 0 <= now - stamp <= self._MAX_AGE_S or len(q) != 4
                    or not all(math.isfinite(v) for v in q)):
                self._size.value = 0
                return
            size = self._size.value
            if size:
                last = (size - 1) * self._STRIDE
                previous = self._samples[last]
                if (stamp < previous or stamp - previous > self._MAX_GAP_S
                        or abs(offset - self._samples[last+1]) > self._MAX_CLOCK_STEP_S):
                    size = 0
                elif stamp == previous:
                    return
            if size == self._CAPACITY:
                self._samples[:-self._STRIDE] = self._samples[self._STRIDE:]
                size -= 1
            start = size * self._STRIDE
            self._samples[start:start+self._STRIDE] = (stamp, offset, *q)
            self._size.value = size + 1
        finally:
            self._lock.release()

    def _snapshot(self):
        if not self._lock.acquire(False):
            return []
        try:
            return self._samples[:self._size.value*self._STRIDE]
        finally:
            self._lock.release()

    def at(self, image_time: float):
        """Use a bracketing pair only. A short wait is confined to the camera child."""
        deadline = time.monotonic() + self._WAIT_S
        while True:
            data = self._snapshot()
            now = time.monotonic()
            wall = time.time()
            if not data or not 0 <= wall - image_time <= self._MAX_AGE_S:
                return None
            offset = wall - now
            target = image_time - offset
            before = None
            for i in range(0, len(data), self._STRIDE):
                stamp, sample_offset, *q = data[i:i+self._STRIDE]
                if abs(offset - sample_offset) > self._MAX_CLOCK_STEP_S:
                    before = None
                    continue
                if stamp == target:
                    return tuple(q)
                if stamp > target:
                    if before is None or stamp - before[0] > self._MAX_GAP_S:
                        return None
                    t0, q0 = before
                    alpha = (target - t0) / (stamp - t0)
                    delta = [b-a for a, b in zip(q0, q)]
                    # Linear is in metres. Only the three angular axes wrap.
                    delta[1:] = [math.atan2(math.sin(d), math.cos(d)) for d in delta[1:]]
                    return tuple(v + alpha*d for v, d in zip(q0, delta))
                before = stamp, q
            if before is None or target-before[0] > self._MAX_GAP_S or now >= deadline:
                return None
            time.sleep(min(.001, deadline-now))
