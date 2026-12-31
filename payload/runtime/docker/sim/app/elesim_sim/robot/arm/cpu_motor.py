"""Bound outputs for the single-environment CPU Genesis position actuator."""
from importlib.metadata import version

import numpy as np


def _outputs(solver):
    dofs = solver.dyn_state.dofs
    return solver.dyn_info.dofs.force_range, dofs.ctrl_mode, dofs.ctrl_pos, dofs.ctrl_vel


class CpuMotorOutputs:
    """Mirror the pinned solver's two zero-copy setters for a staged arm packet."""

    @classmethod
    def bind(cls, actuator):
        entity = actuator.entity
        if (actuator._speed_view is None or actuator.integrating
                or not getattr(entity, "is_built", False)
                or not isinstance(actuator.dofs, range) or actuator.dofs.step != 1
                or len(actuator.dofs) != 14
                or (version("genesis-world"), version("quadrants")) != ("1.4.5", "1.3.3")):
            return None
        import genesis as gs
        from genesis.engine.couplers import IPCCoupler
        from genesis.utils.misc import qd_to_torch

        if (gs.device.type != "cpu" or not gs.use_zerocopy
                or isinstance(entity.sim.coupler, IPCCoupler)
                or entity._solver._options.batch_dofs_info):
            return None
        try:
            return cls(actuator, gs, qd_to_torch)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # A different buffer layout must leave the public setters in charge.
            return None

    def __init__(self, actuator, gs, convert):
        entity = self.entity = actuator.entity
        solver = self.solver = entity._solver
        self.gs, self.coupler = gs, entity.sim.coupler
        self.value = int(gs.CTRL_MODE.POSITION)
        self.start, self.count = entity.dof_start, entity.n_dofs
        self.dofs, self.axes = actuator.dofs, tuple(actuator.motor_dofs)
        n = solver.n_dofs
        if (not 0 <= self.start < self.start + self.count <= n
                or not 0 <= self.dofs.start < self.dofs.stop <= self.count
                or len(self.axes) != 4 or len(set(self.axes)) != 4
                or not set(self.axes).issubset(self.dofs)):
            raise ValueError("invalid arm span")
        self.indices = self.start + np.asarray(self.axes, dtype=np.intp)
        self.span = slice(self.start + self.dofs.start, self.start + self.dofs.stop)
        self.setters = self._setters()
        if not all(getattr(f, "__module__", "").startswith("genesis.engine.") for f in self.setters):
            raise ValueError("custom motor setters")
        self.sources = _outputs(solver)
        buffers = tuple(convert(x, transpose=True, copy=False).numpy() for x in self.sources)
        self.force, self.mode, self.pos, self.vel = buffers
        if (self.force.shape != (n, 2) or self.mode.shape != (1, n)
                or self.pos.shape != (1, n) or self.vel.shape != (1, n)
                or self.mode.dtype != np.int32 or self.force.dtype not in (np.float32, np.float64)
                or self.pos.dtype != self.force.dtype or self.vel.dtype != self.force.dtype
                or any(not a.flags.writeable for a in buffers)):
            raise ValueError("unsupported control buffers")

    def _setters(self):
        return (self.entity.set_dofs_force_range, self.entity.control_dofs_position_velocity,
                self.solver.set_dofs_force_range, self.solver.control_dofs_position_velocity)

    def write(self, actuator):
        entity, solver = self.entity, self.solver
        # _motor_speed checked the live read views this tick. Recheck the output
        # fields separately, before changing even the first motor limit.
        if (actuator._speed_view is None or actuator.entity is not entity
                or entity._solver is not solver or not entity.is_built
                or self.setters != self._setters() or solver.n_dofs != len(self.force)
                or not self.gs.use_zerocopy or self.gs.device.type != "cpu"
                or entity.sim.coupler is not self.coupler or solver._options.batch_dofs_info
                or solver.n_envs or solver._requires_grad or solver._subscribers
                or entity.dof_start != self.start or entity.n_dofs != self.count
                or actuator.dofs != self.dofs or tuple(actuator.motor_dofs) != self.axes
                or actuator._cpu_slots[0].dtype != self.force.dtype
                or any(a is not b for a, b in zip(self.sources, _outputs(solver), strict=True))):
            return False
        lower, upper, position, velocity = actuator._cpu_slots
        self.force[self.indices, 0] = lower
        self.force[self.indices, 1] = upper
        self.mode[0, self.span] = self.value
        self.pos[0, self.span] = position
        self.vel[0, self.span] = velocity
        return True
