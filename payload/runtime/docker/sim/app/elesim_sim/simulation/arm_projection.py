"""Shared decoding of the ordered arm joints in a measured state."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


def _segment_mean(values):
    # Five joints per segment on the ZED Mini assembly. Keep the original
    # reduction order without constructing a NumPy array for five floats.
    if len(values) == 5:
        a, b, c, d, e = values
        total = 0. + a + b + c + d + e
        if isfinite(total):
            return total / 5.
    return float(np.mean(values)) if values else 0.


@dataclass(frozen=True)
class ArmProjection:
    linear: int | None
    roll: int | None
    bending: tuple[int, ...]
    nodes_per_segment: int

    def angles(self, values):
        q = np.asarray(values, dtype=float).reshape(-1)

        def read(index):
            return float(q[index]) if index is not None and 0 <= index < q.size else 0.

        bends = [read(i) for i in self.bending if i < q.size]
        split = max(0, min(self.nodes_per_segment, len(bends)))
        first, second = bends[:split], bends[split:]
        return (read(self.linear), read(self.roll),
                _segment_mean(first), _segment_mean(second))
