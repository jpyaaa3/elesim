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

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('position actuator gains must be finite and positive')


def configure_position_gains(entity, dofs, linear_dof, gains=PositionGains()):
    print("[trial-arm-gains]", gains, flush=True)
    dofs=list(dofs)
    linear_dofs=[linear_dof] if isinstance(linear_dof,int) else list(linear_dof)
    if len(set(dofs)) != len(dofs) or not linear_dofs or not set(linear_dofs)<=set(dofs):
        raise ValueError('invalid arm actuator DOF layout')
    kp=np.full(len(dofs),gains.kp);kv=np.full(len(dofs),gains.kv)
    for index in linear_dofs:
        kp[dofs.index(index)]=gains.linear_kp
        kv[dofs.index(index)]=gains.linear_kv
    entity.set_dofs_kp(kp,dofs_idx_local=dofs)
    entity.set_dofs_kv(kv,dofs_idx_local=dofs)
    entity.set_dofs_force_range(np.full(len(dofs),-gains.force_limit),
                                np.full(len(dofs),gains.force_limit),dofs_idx_local=dofs)


class PositionActuator:
    def __init__(self,entity,dofs,linear_dof,gains=PositionGains()):
        self.entity=entity;self.dofs=list(dofs);self.linear_dof=linear_dof;self.gains=gains
        slider = linear_dof if isinstance(linear_dof, int) else linear_dof[0]
        self.slider_index = self.dofs.index(slider)
        configure_position_gains(entity,self.dofs,linear_dof,gains)

    def command(self, target, *, linear_velocity_m_s=0.0):
        q=np.asarray(target,float)
        if q.shape!=(len(self.dofs),) or not np.isfinite(q).all():
            raise ValueError('invalid arm position target')
        if linear_velocity_m_s:
            # Follow the latest position, never integrate/extrapolate it. Taper
            # velocity support to zero as the slider reaches that position.
            slider = self.slider_index
            actual = self.entity.get_dofs_position(dofs_idx_local=[self.dofs[slider]]).item()
            error = q[slider] - actual
            if error * linear_velocity_m_s > 0 and abs(error) <= .001:
                speed = min(abs(linear_velocity_m_s), abs(error) * self.gains.linear_kp / self.gains.linear_kv)
                velocities = np.zeros_like(q)
                velocities[slider] = math.copysign(speed, error)
                self.entity.control_dofs_position_velocity(q, velocities, dofs_idx_local=self.dofs)
                return
        self.entity.control_dofs_position(q,dofs_idx_local=self.dofs)

    def disable(self):
        self.entity.control_dofs_force(np.zeros(len(self.dofs)),dofs_idx_local=self.dofs)


