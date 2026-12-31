"""Public diagnostic only: horizontal reaction on a confirmed support diagonal."""
import numpy as np

if __package__:
    from .go2_repair_finish import _reaction_torque
    from .go2_robust_control import RobustControl, LEG_ORDER, JOINT_ORDER
else:
    from go2_repair_finish import _reaction_torque
    from go2_robust_control import RobustControl, LEG_ORDER, JOINT_ORDER


class SwingBrake(RobustControl):
    """Add a fixed support term to the base, separate from learned offsets."""

    def __init__(self, spec, reference, *, intervention, sign):
        if type(sign) is not int or sign not in (-1, 0, 1) or spec["mode"] != "context":
            raise ValueError("Invalid swing diagnostic")
        super().__init__(spec, reference, intervention=intervention)
        self.sign = sign
        self.side = 0
        self.first = False
        self.offset = np.zeros(12)
        self.trace = []

    def _support(self, k, sample, command, phase, position):
        if np.any(command):
            x, y, yaw = command
            self.side = int(np.sign(y)) if not x and y*yaw > 0 else 0
            self.first = False
            return None
        if not self.side or not k:
            return None
        front, rear, swing = (1, 2, 3) if self.side > 0 else (0, 3, 2)
        expected = "place_RR" if swing == 3 else "place_RL"
        if phase == expected:
            self.first = True
        elif self.first or phase not in ("decel", "transfer"):
            self.side = 0
            return None
        stamp = self.actor.clocks[k][1]
        if stamp != self.actor.clocks[k-1][1]+1 or not 0 <= k-stamp <= 2:
            return None
        loads = sample.loads[0].astype(float)
        old = self.feedback[-1][12:16]
        support = [front, rear]
        floor = np.minimum(old, loads+(k-stamp)*np.minimum(0., loads-old))[support]
        if min(floor) <= 5. or max(old[swing], loads[swing]) > 5.:
            return None
        yaw = sample.rpy[0, 2]
        lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        speed = self.side*(sample.world_velocity[0] @ lateral)
        if speed <= .05:
            return None
        q = sample.q[0, LEG_ORDER].astype(float).reshape(4, 3)
        # The two foot moment arms must straddle the trunk. Use only
        # measured joint angles, without the scene origin or model truth.
        arms = np.array([.1934, -.1934])-.213*(
            np.sin(q[support, 1])+np.sin(q[support, 1]+q[support, 2]))
        if not arms[0] > 0 > arms[1]:
            return None
        shares = np.array([-arms[1], arms[0]])/(arms[0]-arms[1])
        strength = min(20.*(speed-.05), 5., np.min(.06*(floor-5.)/shares))
        forces = np.zeros((4, 3))
        forces[support] = (self.side*strength*shares[:, None])*lateral
        torque = _reaction_torque(q, sample.rot[0].apply(forces))
        dq = torque.ravel()[JOINT_ORDER]/(90. if position else 20.)
        dq *= self.sign
        # The fixed servo follows contact at 100 Hz. Scale the whole wrench
        # to permit immediate withdrawal and at most .01 rad over 20 ms.
        limit = np.full(12, .009)
        for prior in self.trace[-2:]:
            limit = np.minimum(limit, .01+np.sign(dq)*prior[12:])
        return dq*min(1., np.min(limit/np.maximum(abs(dq), 1.e-12)))

    def target(self, k, sample, command, base, position, phase):
        dq = self._support(k, sample, command, phase, position)
        self.offset = np.zeros(12) if dq is None else dq
        applied = self.offset[LEG_ORDER] if position else self.offset
        self.trace.append(np.r_[base, self.offset])
        adjusted = np.asarray(base)+applied if applied.any() else base
        return super().target(k, sample, command, adjusted, position, phase)

    def export(self):
        return dict(super().export(), swing_brake_log=np.asarray(self.trace).reshape(-1, 24))
