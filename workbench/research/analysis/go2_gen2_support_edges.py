"""Offline signed distances to loaded perimeter edges of a Go2 footprint.

Order FL, FR, RL, RR. Only the ground plane is modelled. This is a diagnostic,
not a support polygon test or a replacement for observed faults.
"""
import numpy as np

EDGES = {"front": (0, 1), "right": (1, 3), "rear": (3, 2), "left": (2, 0)}


def margins(center, velocity, feet, loads):
    """Return static and constant-height capture margins in metres, positive inside.

    Invalid contact pairs, reversed edges and ambiguous footprints are unobserved.
    Require both remaining feet on the inner side before interpreting a line.
    """
    c, v, f, w = (np.asarray(a, dtype=float) for a in (center, velocity, feet, loads))
    if (c.ndim != 2 or c.shape[1] != 3 or v.shape != (len(c), 2)
            or f.shape != (len(c), 4, 3) or w.shape != (len(c), 4)
            or not all(np.isfinite(a).all() for a in (c, v, f, w))):
        raise ValueError("missing or invalid support history")
    out = {}
    for key, (i, j) in EDGES.items():
        origin = f[:, i, :2]
        edge = f[:, j, :2]-origin
        width = np.linalg.norm(edge, axis=1)
        inward = edge[:, ::-1]*[1., -1.] / np.maximum(width, .001)[:, None]
        height = c[:, 2]
        valid = (width > .001) & (w[:, i] > 5.) & (w[:, j] > 5.) & (height > 0.)
        for k in range(4):
            if k not in (i, j):
                valid &= np.sum((f[:, k, :2]-origin)*inward, axis=1) > 0.
        static = np.sum((c[:, :2]-origin)*inward, axis=1)
        projected = static + np.sqrt(np.maximum(height, 0.)/9.81)*np.sum(v*inward, axis=1)
        out[key] = np.where(valid[:, None], np.column_stack((static, projected)), np.nan)
    return out


class ForeEdge:
    """Causal flat-ground preview using only delivered state, metres and radians."""

    def __init__(self, origin, yaw, feet, loads, velocity, omega):
        self.valid = (np.min(loads) > 5. and np.linalg.norm(velocity) < .025
                      and np.linalg.norm(omega) < .12)
        self.yaw = yaw
        self.bias = ((loads/loads.sum()) @ feet[:, :2] - origin[:2]
                     if self.valid else np.zeros(2))
        self.previous = None

    def observe(self, tick, origin, yaw, feet, loads, velocity):
        """Call on each brake sample. Skips or a new stop break consecutive evidence."""
        previous, self.previous = self.previous, None
        if not self.valid or not np.all(loads[:2] > 5.) or not origin[2] > 0.:
            return None
        line = feet[1, :2]-feet[0, :2]
        length = np.linalg.norm(line)
        if not length > .001:
            return None
        normal = np.array([line[1], -line[0]])/length
        if not np.all((feet[2:, :2]-feet[0, :2]) @ normal > 0.):
            return None
        c, s = np.cos(yaw-self.yaw), np.sin(yaw-self.yaw)
        offset = np.array([[c, -s], [s, c]]) @ self.bias
        center = origin[:2] + offset
        predicted = center + np.sqrt(origin[2]/9.81)*velocity[:2]
        margin = float((predicted-feet[0, :2]) @ normal)
        if not margin < 0.:
            return None
        self.previous = tick
        return margin if previous == tick-1 else None
