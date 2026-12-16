"""Owned, current-tick state shared by the GO2 bridge and payload estimator."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EntityControlState:
    entity: object
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    ang: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    contact_force: np.ndarray

    def base_fields(self, entity):
        if entity is not self.entity:
            raise ValueError("base and control snapshot belong to different entities")
        idx = entity.get_link("base").idx_local
        return self.pos[idx], self.quat[idx], self.vel[idx], self.ang[idx]


class EntityControlStateReader:
    """Read public authored-frame getters, then synchronize with the host once.

    All entity links/DOFs are contiguous in Genesis. Reading that small range
    avoids rebuilding GPU index arrays for each field. Select body/payload/leg
    rows on the CPU after the single transfer. Pose and velocity stay current.
    Contacts come from the latest completed physics step: Genesis clears them
    even when a position setter only moves the arm. Explicit reset discards
    that sample. Never use the solver's uncorrected internal link frames.
    """

    _GETTERS = ('get_links_pos', 'get_links_quat', 'get_links_vel', 'get_links_ang',
                'get_dofs_position', 'get_dofs_velocity', 'get_links_net_contact_force')

    def __init__(self, entity) -> None:
        self.entity = entity
        self._read_graph = self._force_slot = None
        self._physics_contact_force = None
        self._device_packet = None
        self._host_packet = None
        links, dofs = int(entity.n_links), int(entity.n_dofs)
        if links <= 0 or dofs <= 0:
            raise ValueError('control state requires a built entity with links and DOFs')
        shapes = ((links, 3), (links, 4), (links, 3), (links, 3), (dofs,), (dofs,), (links, 3))
        offset, fields = 0, []
        for name, getter, shape in zip(tuple(EntityControlState.__dataclass_fields__)[1:], self._GETTERS, shapes):
            end = offset + int(np.prod(shape))
            fields.append((name, getter, shape, slice(offset, end)))
            offset = end
        self._fields = tuple(fields)

    def capture_physics_contacts(self) -> None:
        """Own the completed contact solve before any kinematic pose writes."""
        if self._force_slot is not None:
            solver = self.entity._solver
            if self._binding[0] is not solver.dyn_state or solver._subscribers:
                self._read_graph = self._force_graph = self._force_slot = None
                self.capture_physics_contacts()
                return
            self._force_graph.replay()
            self._physics_contact_force = self._force_slot
            return
        value = self.entity.get_links_net_contact_force()
        if tuple(value.shape) != (int(self.entity.n_links), 3):
            raise ValueError('physics contact forces must have shape (n_links, 3)')
        self._physics_contact_force = (value.detach().clone() if hasattr(value, 'detach')
                                       else np.array(value, copy=True))

    def clear_physics_contacts(self) -> None:
        self._physics_contact_force = None

    def contact_forces(self):
        if self._physics_contact_force is not None:
            return self._physics_contact_force
        return self.entity.get_links_net_contact_force()

    @classmethod
    def for_entity(cls, entity):
        # Minimal entities used by other integrations retain their individual
        # getter path. A supported entity's malformed readback must still fail.
        if not all(callable(getattr(entity, name, None)) for name in cls._GETTERS):
            return None
        if not hasattr(entity, 'n_links') or not hasattr(entity, 'n_dofs'):
            return None
        return cls(entity)

    def _capture_cuda_read(self):
        """Record only public authored-frame getters on an immutable scene.

        The solver owns stable backing arrays. A new entity/reader is made
        for each scene rebuild. The foot-force slot is deliberately separate:
        a preceding arm setter may already have invalidated the live contacts.
        """
        import torch

        entity = self.entity
        solver = entity._solver
        device = self._device_packet.device
        self._binding = (solver.dyn_state, solver._links_offset_pos, solver._links_offset_quat)
        self._force_slot = torch.empty_like(self._physics_contact_force)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # A single strided copy. Bind the live contact view once instead of
            # rebuilding a DLPack view on the host after every physics step.
            self._force_graph = torch.cuda.CUDAGraph()
            view = self._contact_view()
            self._force_graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._force_slot.copy_(view)
            finally:
                self._force_graph.capture_end()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                fields = [getattr(entity, getter)().reshape(-1) for _, getter, _, _ in self._fields[:-1]]
                fields.append(self._force_slot.reshape(-1))
                torch.cat(fields, out=self._device_packet)
            finally:
                graph.capture_end()
        current.wait_stream(stream)
        self._read_graph = graph

    def _snapshot(self, packet):
        packet = np.asarray(packet, dtype=float)
        packet.setflags(write=False)
        return EntityControlState(self.entity, *(packet[span].reshape(shape)
            for _, _, shape, span in self._fields))

    def _contact_view(self):
        from genesis.utils.misc import qd_to_torch
        forces = self.entity._solver.dyn_state.links.contact_force
        return qd_to_torch(forces, transpose=True, copy=False)[0, self.entity.link_start:self.entity.link_end]

    def read(self) -> EntityControlState:
        if self._read_graph is not None and self._physics_contact_force is self._force_slot:
            solver = self.entity._solver
            if not solver._subscribers and all(a is b for a, b in zip(self._binding, (
                    solver.dyn_state, solver._links_offset_pos, solver._links_offset_quat))):
                self._read_graph.replay()
                self._host_packet.copy_(self._device_packet)
                return self._snapshot(self._host_packet.numpy().astype(float, copy=True))
            self._read_graph = self._force_graph = self._force_slot = None
        values = []
        for name, getter, shape, _ in self._fields:
            value = self.contact_forces() if name == 'contact_force' else getattr(self.entity, getter)()
            if tuple(value.shape) != shape:
                raise ValueError(f'control state {name} must have shape {shape}, got {tuple(value.shape)}')
            values.append(value)
        if hasattr(values[0], 'detach'):
            import torch

            # cat owns storage even when a public getter is a zero-copy view.
            # The blocking host transfer completes all seven state reads.
            parts = [value.detach().reshape(-1) for value in values]
            first = parts[0]
            if first.is_cuda and all(v.dtype == first.dtype and v.device == first.device for v in parts):
                if (self._device_packet is None or self._device_packet.dtype != first.dtype
                        or self._device_packet.device != first.device):
                    size = self._fields[-1][-1].stop
                    self._device_packet = first.new_empty((size,))
                    self._host_packet = torch.empty(size, dtype=first.dtype, pin_memory=True)
                solver = getattr(self.entity, "_solver", None)
                if (self._read_graph is None and self._physics_contact_force is not None
                        and getattr(solver, "_prescribed_packet", None) is not None
                        and not solver._requires_grad and not solver._subscribers):
                    self._capture_cuda_read()
                torch.cat(parts, out=self._device_packet)
                self._host_packet.copy_(self._device_packet)
                # The next tick overwrites staging. Snapshots may outlive it,
                # including when the source already has double precision.
                packet = self._host_packet.numpy().astype(float, copy=True)
            else:
                packet = torch.cat(parts).cpu().numpy()
        else:
            packet = np.concatenate([np.asarray(value).reshape(-1) for value in values])
        return self._snapshot(packet)
