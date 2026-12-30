"""Genesis position-actuator adapter shared by runtime and research."""
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class PositionGains:
    kp: float = 200.
    kv: float = 20.
    linear_kp: float = 2000.
    linear_kv: float = 200.
    force_limit: float = 100.
    ki: float = 0.
    linear_ki: float = 0.

    def __post_init__(self):
        if any(not math.isfinite(v) or (v < 0 if k.endswith("ki") else v <= 0)
               for k,v in asdict(self).items()):
            raise ValueError('position actuator gains must be finite, positive (Ki may be zero)')


def configure_position_gains(entity, dofs, linear_dof, gains=PositionGains(), *, groups=()):
    dofs=list(dofs)
    linear_dofs=[linear_dof] if isinstance(linear_dof,int) else list(linear_dof)
    if len(set(dofs)) != len(dofs) or not linear_dofs or not set(linear_dofs)<=set(dofs):
        raise ValueError('invalid arm actuator DOF layout')
    kp=np.full(len(dofs),gains.kp,dtype=float)
    kv=np.full(len(dofs),gains.kv,dtype=float)
    for index in linear_dofs:
        kp[dofs.index(index)]=gains.linear_kp
        kv[dofs.index(index)]=gains.linear_kv
    ki=np.full(len(dofs),float(gains.ki))
    for index in linear_dofs:
        ki[dofs.index(index)] = gains.linear_ki
    limits=np.full(len(dofs),float(gains.force_limit))
    # Preserve the previous common-mode stiffness. A single driver now
    # supplies all five nodes' work. Followers receive no servo effort.
    for group in groups:
        master,*followers = group
        for values in (kp,kv,ki,limits):
            values[master] *= len(group)
            values[followers] = 0.
    entity.set_dofs_kp(kp,dofs_idx_local=dofs)
    entity.set_dofs_kv(kv,dofs_idx_local=dofs)
    entity.set_dofs_force_range(-limits,limits,dofs_idx_local=dofs)
    return kp,kv,ki,limits


class PositionActuator:
    def __init__(self,entity,dofs,linear_dof,gains=PositionGains(), *, roll_dof=None, groups=(), dt=.01, motors=None):
        self.entity=entity;self.dofs=list(dofs);self.linear_dof=linear_dof;self.gains=gains
        if self.dofs and self.dofs == list(range(self.dofs[0], self.dofs[0]+len(self.dofs))):
            self.dofs = range(self.dofs[0], self.dofs[0]+len(self.dofs))
        slider = linear_dof if isinstance(linear_dof, int) else linear_dof[0]
        self.roll_index = self.dofs.index(roll_dof) if roll_dof is not None else None
        self.slider_index = self.dofs.index(slider)
        self.transport_hold = False
        self._write_packet = None
        self.dt = dt
        self.groups = tuple(groups)
        self.kp,self.kv,self.ki,self.limits = configure_position_gains(
            entity,self.dofs,linear_dof,gains,groups=self.groups)
        self.motors = motors
        if motors is not None:
            motors.reset()
            self.drivers = [self.slider_index,self.roll_index,*(group[0] for group in groups)]
            self.motor_dofs = [self.dofs[j] for j in self.drivers]
            self.kp[self.drivers] = motors.kp
            self.ki[self.drivers] = motors.ki
            self.kv[self.drivers] = motors.kv
            self.limits[self.drivers] = motors.limit
            entity.set_dofs_kp(motors.kp,dofs_idx_local=self.motor_dofs)
            entity.set_dofs_kv(motors.kv,dofs_idx_local=self.motor_dofs)
            entity.set_dofs_force_range(-motors.limit,motors.limit,dofs_idx_local=self.motor_dofs)
        self.lo, self.hi = -self.limits, self.limits.copy()
        self.integral = np.zeros(len(self.dofs))
        self.integrating = bool(self.ki.any())

    def set_transport_hold(self, active: bool):
        if self.motors is not None or active == self.transport_hold:
            return
        # Increase rail stiffness during foot exchanges. Scale damping with
        # the square root of stiffness to preserve the slide damping ratio.
        rail = [self.dofs[self.slider_index]]
        self.entity.set_dofs_kp([self.gains.linear_kp * (4 if active else 1)], dofs_idx_local=rail)
        self.entity.set_dofs_kv([self.gains.linear_kv * (2 if active else 1)], dofs_idx_local=rail)
        self.kp[self.slider_index] = self.gains.linear_kp * (4 if active else 1)
        self.kv[self.slider_index] = self.gains.linear_kv * (2 if active else 1)
        self.transport_hold = active

    def _write(self, target, velocity=None):
        if self.motors is not None:
            speed = self.entity.get_dofs_velocity(dofs_idx_local=self.motor_dofs)
            if hasattr(speed, "detach"):
                speed = speed.detach().cpu().numpy()
            lo,hi = self.motors.force_bounds(np.asarray(speed).reshape(4))
            self.lo[self.drivers], self.hi[self.drivers] = lo, hi
            self.entity.set_dofs_force_range(lo,hi,dofs_idx_local=self.motor_dofs)
        if self.integrating:
            target = self._integrate(target, velocity)
        # The pinned, unbatched CUDA solver stores these targets in one
        # precision. Stage both together; retain all public setter semantics.
        solver = getattr(self.entity, "_solver", None)
        view = getattr(solver, "_prescribed_view", None)
        if view is not None and isinstance(self.dofs, range) and view.is_cuda:
            import torch

            if self._write_packet is None:
                self._write_packet = view.new_empty((2, len(self.dofs)))
                self._host = np.empty((2, len(self.dofs)), dtype=(
                    np.float32 if view.dtype == torch.float32 else np.float64))
            self._host[0] = target
            self._host[1] = 0 if velocity is None else velocity
            self._write_packet.copy_(torch.from_numpy(self._host))
            target, velocity = self._write_packet.unbind()
        if velocity is None:
            self.entity.control_dofs_position(target, dofs_idx_local=self.dofs)
        else:
            self.entity.control_dofs_position_velocity(target, velocity, dofs_idx_local=self.dofs)

    def _integrate(self, target, velocity):
        def read(getter):
            values = getter(dofs_idx_local=self.dofs)
            if hasattr(values, "detach"):
                values = values.detach().cpu().numpy()
            return np.asarray(values, dtype=float).reshape(-1)

        error = np.asarray(target) - read(self.entity.get_dofs_position)
        speed_error = (0. if velocity is None else np.asarray(velocity)) - read(self.entity.get_dofs_velocity)
        increment = self.dt*self.ki*error
        effort = self.kp*error + self.kv*speed_error + self.integral
        # Stop integrating into saturation. Allow an existing bias to unwind.
        blocked = ((effort >= self.hi) & (increment > 0)) | ((effort <= self.lo) & (increment < 0))
        increment = np.where(blocked, 0., increment)
        self.integral = np.clip(self.integral+increment, -self.limits, self.limits)
        return np.asarray(target) + np.divide(self.integral, self.kp,
            out=np.zeros_like(self.integral), where=self.kp>0)

    def command(self, target, *, linear_velocity_m_s=0.0, roll_velocity_rad_s=0.0):
        q=np.asarray(target,float)
        if q.shape!=(len(self.dofs),) or not np.isfinite(q).all():
            raise ValueError('invalid arm position target')
        axes = []
        if linear_velocity_m_s:
            axes.append((self.slider_index, linear_velocity_m_s, .001, self.gains.linear_kp/self.gains.linear_kv))
        if roll_velocity_rad_s and self.roll_index is not None:
            axes.append((self.roll_index, roll_velocity_rad_s, .015, self.gains.kp/self.gains.kv))
        if axes:
            actual = self.entity.get_dofs_position(dofs_idx_local=[self.dofs[i] for i, *_ in axes])
            velocities = np.zeros_like(q)
            for measured, (index, requested, tolerance, ratio) in zip(actual, axes):
                error = q[index] - measured.item()
                if error * requested > 0 and abs(error) <= tolerance:
                    velocities[index] = math.copysign(min(abs(requested), abs(error)*ratio), error)
            if velocities.any():
                self._write(q, velocities)
                return
        self._write(q)

    def command_trajectory(self, target, velocity):
        """Track the locally admitted position and its bounded derivative."""
        self._write(target, velocity)

    def disable(self):
        if self.motors is not None:
            self.motors.reset()
        self.integral.fill(0.)
        self.entity.control_dofs_force(np.zeros(len(self.dofs)),dofs_idx_local=self.dofs)


