"""Owned, current-tick state shared by the GO2 bridge and payload estimator."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class EntityFeedback:
    """Current pre-step pose and twist in the authored link frames."""
    entity: object
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    ang: np.ndarray
    position: np.ndarray

    def base_fields(self, entity):
        if entity is not self.entity:
            raise ValueError("base and control snapshot belong to different entities")
        idx = entity.get_link("base").idx_local
        return self.pos[idx], self.quat[idx], self.vel[idx], self.ang[idx]

    @staticmethod
    def read_cpu(entity):
        # Read contiguous fields once for the tip, joints and base. The CPU
        # solver can return views into mutable storage, so own every field.
        links, dofs = int(entity.n_links), int(entity.n_dofs)
        if links <= 0 or dofs <= 0:
            raise ValueError("feedback requires a built robot")
        values = []
        for getter, shape in ((entity.get_links_pos, (links, 3)),
                              (entity.get_links_quat, (links, 4)),
                              (entity.get_links_vel, (links, 3)),
                              (entity.get_links_ang, (links, 3)),
                              (entity.get_dofs_position, (dofs,))):
            value = getter()
            if hasattr(value, "detach"):
                value = value.detach().numpy()
            field = np.array(value, dtype=float, copy=True)
            if field.shape != shape:
                raise ValueError(f"feedback must have shape {shape}, got {field.shape}")
            field.setflags(write=False)
            values.append(field)
        return EntityFeedback(entity, *values)


@dataclass(frozen=True)
class EntityControlState(EntityFeedback):
    velocity: np.ndarray
    contact_force: np.ndarray


def _cross_rows(angular, offset):
    result = np.empty_like(angular)
    for i in range(len(angular)):
        x, y, z = angular[i]
        dx, dy, dz = offset[i]
        result[i, 0] = y * dz - z * dy
        result[i, 1] = z * dx - x * dz
        result[i, 2] = x * dy - y * dx
    return result


@lru_cache(maxsize=2)
def _cpu_cross(dtype):
    """Compile during scene binding and check the local Torch rounding convention."""
    try:
        import torch
        from numba import njit
        from numba.core.errors import NumbaError
    except ImportError:
        return None
    # Some CPU builds fuse one product into the subtraction. Plain NumPy
    # rounds both products first. Never reassociate the velocity addition.
    cross = njit(fastmath={"contract"}, boundscheck=True)(_cross_rows)
    rng = np.random.default_rng(78)
    angular, offset = rng.normal(size=(2, 256, 3)).astype(dtype)
    expected = torch.from_numpy(angular).cross(torch.from_numpy(offset), dim=-1)
    try:
        actual = cross(angular, offset)
    except NumbaError:
        return None
    return cross if actual.tobytes() == expected.numpy().tobytes() else None


class _CpuControlViews:
    """Borrow live CPU fields only when solver and authored link frames coincide."""

    @staticmethod
    def _sources(entity):
        solver = entity._solver
        state = solver.dyn_state
        links = state.links
        return (state, solver._links_offset_pos, solver._links_offset_quat,
                links.pos, links.quat, links.cd_vel, links.cd_ang, links.root_COM,
                state.dofs.pos, state.dofs.vel, links.contact_force)

    @staticmethod
    def _eligible(solver):
        return (solver.n_envs == 0 and not solver._requires_grad and not solver._subscribers
                and solver._links_offset_pos_is_identity.all()
                and solver._links_offset_quat_is_identity.all())

    @classmethod
    def create(cls, entity):
        from importlib.metadata import version
        import genesis
        if (genesis.device.type != "cpu" or not genesis.use_zerocopy
                or (version("genesis-world"), version("quadrants")) not in {("1.4.1", "1.3.0"), ("1.4.5", "1.3.3")}
                or not cls._eligible(entity._solver)):
            return None
        from genesis.utils.misc import qd_to_torch
        return cls(entity, qd_to_torch)

    def __init__(self, entity, convert):
        self.sources = self._sources(entity)
        self.spans = (entity.link_start, entity.link_end, entity.dof_start, entity.dof_end)
        links = slice(*self.spans[:2])
        dofs = slice(*self.spans[2:])
        self.pos, self.quat, self.vel, self.ang, self.com, self.q, self.dq, self.force = (
            convert(field, transpose=True, copy=False)[0, span]
            for field, span in zip(self.sources[3:], (links,)*5 + (dofs, dofs, links), strict=True))

        # Retain NumPy views only for tensors tied to this verified binding.
        # The derived velocity and completed contact snapshot change storage.
        self._pos, self._quat, self._ang, self._q, self._dq, self._force = (
            field.detach().numpy() for field in (self.pos, self.quat, self.ang, self.q, self.dq, self.force)
        )

        self._vel = self.vel.detach().numpy()
        self._com = self.com.detach().numpy()
        self._cross = None
        if (self._ang.dtype in (np.float32, np.float64) and self._ang.ndim == 2
                and self._ang.shape[1] == 3 and all(
                    a.shape == self._ang.shape and a.dtype == self._ang.dtype
                    and a.flags.c_contiguous and a.flags.writeable
                    for a in (self._ang, self._vel, self._pos, self._com))):
            self._cross = _cpu_cross(self._ang.dtype)

    def matches(self, entity):
        return (self._eligible(entity._solver)
                and self.spans == (entity.link_start, entity.link_end, entity.dof_start, entity.dof_end)
                and all(x is y for x, y in zip(self.sources, self._sources(entity), strict=True)))

    def read(self, reader):
        # Match Genesis link_origin velocity, including rigid rotation about the root COM.
        if self._cross is None:
            velocity = (self.vel + self.ang.cross(self.pos - self.com, dim=-1)).detach().numpy()
        else:
            velocity = self._vel + self._cross(self._ang, self._pos - self._com)
        force = reader._physics_contact_force if reader._cpu_tensor_pending else None
        if force is None:
            force = reader.contact_forces().detach().numpy()
        fields = (self._pos, self._quat, velocity, self._ang,
                  self._q, self._dq, force)
        values = []
        for value, (name, _, shape, _) in zip(fields, reader._fields, strict=True):
            field = value.astype(float, copy=True)
            if field.shape != shape:
                raise ValueError(f"control state {name} must have shape {shape}, got {field.shape}")
            field.setflags(write=False)
            values.append(field)
        return EntityControlState(reader.entity, *values)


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
        self._cpu_views = None
        self._read_graph = self._force_slot = None
        self._physics_contact_force = None
        self._cpu_tensor_pending = False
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
            self._cpu_tensor_pending = False
            return
        views = self._current_cpu_views()
        value = views.force if views is not None else self.entity.get_links_net_contact_force()
        if tuple(value.shape) != (int(self.entity.n_links), 3):
            raise ValueError('physics contact forces must have shape (n_links, 3)')
        if views is not None:
            # Keep each completed solve independent of live setter writes.
            # CPU control consumes NumPy directly, so defer the tensor wrapper.
            self._physics_contact_force = views._force.copy()
            self._cpu_tensor_pending = True
            return
        self._cpu_tensor_pending = False
        self._physics_contact_force = (value.detach().clone() if hasattr(value, 'detach')
                                       else np.array(value, copy=True))

    def clear_physics_contacts(self) -> None:
        self._physics_contact_force = None
        self._cpu_tensor_pending = False

    def contact_forces(self):
        if self._cpu_tensor_pending:
            import torch

            self._physics_contact_force = torch.from_numpy(self._physics_contact_force)
            self._cpu_tensor_pending = False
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
        reader = cls(entity)
        if type(entity).__module__.startswith("genesis.engine.entities."):
            reader._cpu_views = _CpuControlViews.create(entity)
        return reader

    def read_camera_pose(self, entity):
        """Own the current base and all joints before another physics write."""
        if entity is not self.entity:
            return None
        views = self._current_cpu_views()
        if views is None:
            return None
        base = int(entity.base_link_idx) - entity.link_start
        if not 0 <= base < entity.n_links:
            return None
        return (views._pos[base].astype(float, copy=True),
                views._quat[base].astype(float, copy=True),
                views._q.astype(float, copy=True))

    def _current_cpu_views(self):
        if self._cpu_views is not None and not self._cpu_views.matches(self.entity):
            self._cpu_views = None
        return self._cpu_views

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
        views = self._current_cpu_views()
        if views is not None:
            return views.read(self)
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
