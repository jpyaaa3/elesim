"""Shared decoding of the ordered arm joints in a measured state."""
from dataclasses import dataclass

import numpy as np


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
                float(np.mean(first)) if first else 0.,
                float(np.mean(second)) if second else 0.)
