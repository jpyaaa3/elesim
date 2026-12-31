"""Short, source-clock encoder history for LiDAR returns between camera images."""
from __future__ import annotations

import time
from collections import deque
from numbers import Real

from elesim_protocol.messages import ProtocolError
from elesim_protocol.payloads import validate_slam_arm_samples


class LidarJoints:
    """Only the Robot tick owns this history. Never poll the arm or wait for a scan."""

    _MAX_AGE_S = .15  # same freshness as camera encoder samples

    def __init__(self) -> None:
        self._rows: deque[tuple[float, ...]] = deque(maxlen=16)
        self._last_stamp = 0.

    def clear(self) -> None:
        # The last encoder sample may still be cached after a transient fault.
        # Keep the watermark so a subsequent tick cannot re-date that sample.
        self._rows.clear()

    def _prune(self, now: float, wall: float) -> None:
        if not (0 < now < 1e12 and 0 < wall < 1e12):
            self.clear()
            return
        while self._rows and (now - self._rows[0][1] > .5 or wall - self._rows[0][0] > .5):
            self._rows.popleft()
        if not self._rows:
            return
        low = high = wall - now
        for row in self._rows:
            offset = row[0] - row[1]
            low, high = min(low, offset), max(high, offset)
        if high >= low + .002 or not 0 <= now - self._last_stamp <= self._MAX_AGE_S:
            self.clear()

    def submit(self, measurement: tuple[float, tuple[float, float, float, float]] | None) -> None:
        if not isinstance(measurement, (tuple, list)) or len(measurement) != 2:
            self.clear()
            return
        stamp, q = measurement
        now, wall = time.monotonic(), time.time()
        if (isinstance(stamp, bool) or not isinstance(stamp, Real)
                or not isinstance(q, (list, tuple)) or len(q) != 4):
            self.clear()
            return
        try:
            age = now - stamp
            row, = validate_slam_arm_samples({
                "q_source": "measured", "slam_arm_samples": [(wall - age, stamp, *q)],
            })
        except (OverflowError, ProtocolError):
            self.clear()
            return
        if not 0 <= age <= self._MAX_AGE_S or row[1] < self._last_stamp:
            self.clear()
            return
        # Compare exactly the transmitted times, including float rounding.
        self._prune(row[1], row[0])
        if row[1] == self._last_stamp:
            if self._rows and row[2:] != self._rows[-1][2:]:
                self.clear()
            return
        if self._rows and row[0] <= self._rows[-1][0]:
            self.clear()
        self._last_stamp = row[1]
        self._rows.append(row)

    def attach(self, state: dict[str, object]) -> None:
        if (state.get("q_source") != "measured" or state.get("safety_fault")
                or state.get("hardware_read_failures") or state.get("read_error")):
            self.clear()
            return
        self._prune(time.monotonic(), time.time())
        if self._rows:
            state["slam_arm_samples"] = list(self._rows)
