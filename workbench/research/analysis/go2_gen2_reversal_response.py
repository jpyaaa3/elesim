"""Physical-clock diagnostics for a reversal. These do not award a motion pass."""
from dataclasses import dataclass

import numpy as np

from .go2_compound_score import commanded, velocity


@dataclass(frozen=True)
class Response:
    axis: int
    duration_ms: int
    sustained_ms: int | None
    last_100ms_ratio: float
    pulse_ratio: float
    peak_deg: float
    peak_from_release_ms: int
    first_excess_from_release_ms: int | None
    left_unloaded_ms: int
    right_unloaded_ms: int


def _longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return int((edges[:, 1] - edges[:, 0]).max(initial=0)) * 10


def measure(case, rows):
    """Use measured intervals [switch, release), then inspect the 240 ms CTS ramp."""
    (tick, final), = case["switch"]
    end = case["n"]
    stop = end + 24
    if (rows.ndim != 2 or rows.shape[1] != 59 or len(rows) <= stop
            or not 0 < tick <= end - 10 or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0], np.arange(len(rows)))
            or not np.array_equal(rows[:, 56:], commanded(case, len(rows)-1))):
        raise ValueError("incomplete or mismatched reversal clock")
    initial = np.asarray(case["cmd"])
    axis, = np.flatnonzero(initial != final)
    if initial[axis] != -final[axis]:
        raise ValueError("expected one sign reversal")
    ratio = velocity(rows)[tick:end, axis] / final[axis]
    sustained = np.flatnonzero(np.convolve(ratio > 0, np.ones(5), "valid") == 5)
    tilt = abs(rows[tick:stop+1, 4:6]).max(axis=1)
    excess = np.flatnonzero(tilt > 15)
    # State k describes the contact at the start of interval k. Both feet
    # on one side must be below or at 5 N, irrespective of the opposite pair.
    unloaded = rows[tick:stop, 10:14] <= 5
    return Response(
        int(axis), (end-tick)*10, int(sustained[0])*10 if sustained.size else None,
        float(ratio[-10:].mean()), float(ratio.mean()), float(tilt.max()),
        (int(tilt.argmax())+tick-end)*10,
        (int(excess[0])+tick-end)*10 if excess.size else None,
        _longest(unloaded[:, 0] & unloaded[:, 2]),
        _longest(unloaded[:, 1] & unloaded[:, 3]))
