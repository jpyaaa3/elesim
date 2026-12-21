"""Display-only IK goal geometry, owned by each Genesis scene process."""
from __future__ import annotations

import numpy as np


class IkTargetMarker:
    def __init__(self):
        self.handles = []
        self.signature = None
        self._last_input = None

    def update(self, scene, position, direction=None, *, visible=True):
        pos = None if position is None else np.asarray(position, dtype=float).reshape(3)
        vec = np.zeros(3) if direction is None else np.asarray(direction, dtype=float).reshape(3)
        # Snapshot values, since callers can mutate their pose arrays in place.
        current = (*pos, *vec) if visible and pos is not None else None
        if current == self._last_input:
            return
        valid = current is not None and np.isfinite(pos).all() and np.isfinite(vec).all()
        norm = float(np.linalg.norm(vec))
        vec = vec/norm if norm > 1e-9 else np.zeros(3)
        signature = (*pos, *vec) if valid else None
        if signature == self.signature:
            self._last_input = current if valid else None
            return
        for handle in self.handles:
            scene.clear_debug_object(handle)
        self.handles.clear()
        self.signature = None
        self._last_input = None
        if not valid:
            return
        color = (0.1, 1.0, 0.2, 0.95)
        # Match the 20 mm diameter keep-out sphere used by cuRobo planning.
        self.handles.append(scene.draw_debug_sphere(pos=pos, radius=0.01, color=color))
        if norm > 1e-9:
            self.handles.append(scene.draw_debug_arrow(pos=pos, vec=vec*.09, radius=.003, color=color))
        self.signature = signature
        self._last_input = current
