"""Opt-in fixed-scene CPU terrain witnesses for the walk timing probe."""
from importlib.metadata import version
import time

import numpy as np


_FIELDS = ("geom_a", "geom_b", "link_a", "link_b", "position", "force")


def _ordered(fields, count, order):
    """Match Genesis live prefix and permutation. No padded contacts are evidence."""
    capacity = len(fields["geom_a"])
    if not 0 <= count <= capacity:
        raise ValueError("invalid contact count")
    if order is None:
        index = slice(count)
    else:
        index = order[:count]
        if (index.shape != (count,) or index.dtype.kind not in "iu"
                or (count and (index.min() < 0 or index.max() >= capacity))):
            raise ValueError("invalid contact permutation")
    return {name: field[index] for name, field in fields.items()}


class TerrainRead:
    """Read contacts and pose synchronously after physics, before the next command."""

    def __init__(self, robot, *, verify):
        from elesim_sim.simulation.genesis.control_state import _CpuControlViews
        from genesis.utils.misc import qd_to_torch

        if (version("genesis-world"), version("quadrants")) != ("1.4.5", "1.3.3"):
            raise ValueError("terrain views require Genesis 1.4.5 and Quadrants 1.3.3")
        self.robot = robot
        self.links = _CpuControlViews.create(robot)
        self.collider = collider = robot._solver.collider
        if self.links is None or collider._contact_data is None:
            raise ValueError("terrain views require unbatched, zero-copy CPU fields")
        self.state = state = collider.collider_state
        self.count_source = state.n_contacts
        self.count = qd_to_torch(self.count_source, copy=False).numpy()
        config = collider.collider_config
        self.sorted = config.has_prunable_contacts or config.has_non_box_plane_convex_convex
        self.order = None
        if self.sorted:
            self.order_source = state.contact_sort_idx
            self.order = qd_to_torch(self.order_source, transpose=True, copy=False)[0].numpy()
        self.sources = {name: collider._contact_data[name] for name in _FIELDS}
        self.fields = {name: data[0].numpy() for name, data in self.sources.items()}
        self.base = int(robot.base_link_idx) - robot.link_start
        if not 0 <= self.base < robot.n_links:
            raise ValueError("invalid base link")
        self.verify = verify
        self.steps = 0

    def _read(self):
        collider = self.collider
        if (self.robot._solver.collider is not collider or not self.links.matches(self.robot)
                or collider.collider_state is not self.state or self.state.n_contacts is not self.count_source
                or (self.sorted and self.state.contact_sort_idx is not self.order_source)
                or any(collider._contact_data[k] is not v for k, v in self.sources.items())):
            raise RuntimeError("terrain buffers changed within fixed scene")
        contacts = _ordered(self.fields, int(self.count.item()), self.order)
        positions = self.links._pos
        return contacts, positions[self.base], positions, self.links._quat[self.base]

    def _public(self):
        raw = self.collider.get_contacts(as_tensor=True, to_torch=True, is_padded=False)
        return raw, self.robot.get_pos(), self.robot.get_links_pos(), self.robot.get_quat()

    def read(self, row):
        if not self.verify:
            return self._read()
        pairs = (("views", self._read), ("public", self._public))
        values = {}
        for label, read in (reversed(pairs) if self.steps % 2 else pairs):
            start = time.perf_counter_ns()
            values[label] = read()
            row["terrain_" + label] = (time.perf_counter_ns() - start) / 1e6
        new, old = values["views"], values["public"]
        for key in (*_FIELDS, 1, 2, 3):
            a, b = (np.asarray(x[0][key] if isinstance(key, str) else x[key]) for x in (new, old))
            if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                raise AssertionError(f"terrain witness mismatch at step {self.steps}, field {key}")
        self.steps += 1
        return new
