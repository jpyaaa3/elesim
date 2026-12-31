"""Public forward-turn probe. Front stance shear during rear unloading."""
import numpy as np

if __package__:
    from .go2_robust_control import RobustControl, LEG_ORDER, JOINT_ORDER
    from .go2_repair_finish import _reaction_torque
else:
    from go2_robust_control import RobustControl, LEG_ORDER, JOINT_ORDER
    from go2_repair_finish import _reaction_torque


def eligible(loads, pitch, rate):
    return (loads[:2].min() > 5. and loads[2:].max() <= 5.
            and pitch > np.deg2rad(3.) and rate > .20)


class PitchRelief(RobustControl):
    """Diagnostic base addition with an unchanged actor and zero after decel."""

    def __init__(self, spec, reference, *, intervention, sign):
        super().__init__(spec, reference, intervention=intervention)
        if type(sign) is not int or sign not in (-1, 0, 1) or spec["mode"] != "context":
            raise ValueError("Invalid shear intervention")
        self.sign = sign
        self.trace = []
        self.offset = np.zeros(12)

    def _support(self, k, sample, command, position, phase):
        if (not self.sign or position or phase != "decel" or not k or np.any(command)
                or self.phases[-1] != "decel"):
            return np.zeros(12)
        stamp = self.actor.clocks[k]
        if not (np.all(stamp == self.actor.clocks[k-1] + 1)
                and np.all((stamp >= k-2) & (stamp <= k))):
            return np.zeros(12)
        prior = self.feedback[-1]
        loads = sample.loads[0].astype(float)
        rate = sample.omega[0, 1]
        if not (eligible(prior[12:16], prior[4], prior[10]) and
                eligible(loads, sample.rpy[0, 1], rate)):
            return np.zeros(12)
        # Reserve shear on both front legs. Project a declining load over
        # sensor age, but do not extrapolate any increase in support.
        front = loads[:2]
        previous = prior[12:14]
        floor = np.minimum(previous, front + (k-stamp[1])*np.minimum(0., front-previous))
        strength = min(2., 5.*(rate-.20), .06*max(0., floor.min()-5.))
        yaw = sample.rpy[0, 2]
        forces = np.zeros((4, 3))
        forces[:2, :2] = -self.sign*strength*np.array([np.cos(yaw), np.sin(yaw)])
        q = sample.q[0, LEG_ORDER].reshape(4, 3)
        dq = _reaction_torque(q, sample.rot[0].apply(forces)).ravel()[JOINT_ORDER]/20.
        # Scale both feet together. Immediate withdrawal also stays within slew.
        limit = np.full(12, .009)
        for last in self.trace[-2:]:
            limit = np.minimum(limit, .01+np.sign(dq)*last[12:])
        return dq*min(1., np.min(limit/np.maximum(abs(dq), 1.e-12)))

    def target(self, k, sample, command, base, position, phase):
        self.offset = self._support(k, sample, command, position, phase)
        self.trace.append(np.r_[base, self.offset])
        adjusted = np.asarray(base)+self.offset if self.offset.any() else base
        return super().target(k, sample, command, adjusted, position, phase)

    def export(self):
        return dict(super().export(), pitch_relief_log=np.asarray(self.trace).reshape(-1, 24))
