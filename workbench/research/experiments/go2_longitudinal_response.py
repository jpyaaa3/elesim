"""Offline forward-turn trim and late tripod capture for the measured CTS gait.

The 50 Hz trim observes only delivered samples and the external request.
The 100 Hz brake keeps the original support, torque and Stand checks.
"""
from collections import deque

import numpy as np

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER

if __package__:
    from .go2_repair_response import JointResponse
    from .go2_repair_finish import RepairFinish, _reaction_torque
else:
    from go2_repair_response import JointResponse
    from go2_repair_finish import RepairFinish, _reaction_torque


class LongitudinalResponse(JointResponse):
    """Use measured, complete strides to remove sustained excess turning."""

    def __init__(self, config, reflected):
        super().__init__(config, reflected)
        self.gain = float(config.get('trim_yaw', 0.))
        if not 0. <= self.gain <= 1.5:
            raise ValueError('Yaw response gain must be in [0, 1.5]')
        self.edges = deque(maxlen=7)
        self.request = None
        self.trim = 0.
        self.rate = None

    def _observe(self, sample, u):
        vx, vy, yaw = u
        current = (vx, yaw) if self.gain and vx > .55 and not vy and abs(yaw) >= .66 else None
        if current != self.request or (self.edges and self.age-self.edges[-1][0] > 50):
            self.edges.clear()
            self.trim = 0.
            self.rate = None
            self.request = current
        if current is None:
            return
        loads = sample.loads[0]
        side = int(loads[1]+loads[2] > loads[0]+loads[3])
        if self.edges and self.edges[-1][1] == side:
            return
        pair = loads[side], loads[3-side]
        if min(pair) <= 5. or sum(pair) < .70*loads.sum():
            return
        self.edges.append((self.age, side, sample.rpy[0, 2]))
        if len(self.edges) < 7:
            return
        # Skip the first complete stride after a request change. Compare
        # equal support events two strides apart, through the +/-pi seam.
        t, _, heading = self.edges[-5]
        dt = .02*(self.age-t)
        delta = self.edges[-1][2]-heading
        speed = np.sign(yaw)*np.arctan2(np.sin(delta), np.cos(delta))/dt
        self.rate = speed
        # The existing inward actor probe changes the normalized yaw input
        # by .01, equivalent to .04 rad/s. Use at most one such difference.
        target = abs(yaw)
        if speed <= 1.05*target:
            self.trim = 0.
        elif self.trim or speed > 1.08*target:
            goal = np.clip(self.gain*(speed-1.06*target)/.04, 0., 1.)
            self.trim += .35*(goal-self.trim)

    def step(self, sample, gait, u, baseline):
        self._observe(sample, u)
        if self.trim:
            baseline = baseline-self.trim*self.direction(gait, 2)
        # Apply the original single joint and slew limiter to the sum.
        return super().step(sample, gait, u, baseline)


class LongitudinalFinish(RepairFinish):
    """Relieve a short forefoot after a two-forefoot catch.

    In a late catch both rear feet can still be airborne when the velocity
    ramp ends. Moving both rear feet in sequence then leaves an entire extra
    swing on the short forefoot. First free its diagonal mate when feasible.
    """

    def __init__(self, ref, stand, variant='transfer'):
        super().__init__(ref, stand, variant)
        self.front_pair = isinstance(variant, dict) and bool(variant.get('front_pair'))
        self.front = None
        self.both_front = 0
        self.shift_ticks = 0

    def command(self, s, tau):
        if self.age < 0 and self.front_pair and self.swing_speed and self.guarded:
            loads = s.loads[0]
            if min(loads[:2]) > 5. and max(loads[2:]) <= 5.:
                self.both_front += 1
            elif np.count_nonzero(loads > 5.) < 3:
                self.both_front = 0
        return super().command(s, tau)

    def _begin(self, s, tau):
        super()._begin(s, tau)
        if self.both_front < 2:
            return
        yaw = self.attitude[2]
        lag = (self.targets[:2, :2]-s.feet[0, :2, :2]) @ [np.cos(yaw), np.sin(yaw)]
        fore = int(np.argmax(lag))
        # Reuse the far-foot geometry in LoadedFinish. A slow approach alone
        # is insufficient evidence to bias the receiving diagonal.
        if lag[fore] > .10 and lag[fore] > lag[fore ^ 1]+.04:
            self.front = fore

    def _transfer(self, s):
        super()._transfer(s)
        if self.front is None or self.leg is None or self.step or len(self.done) >= 2:
            return
        partner = 3-self.front
        if self.done and self.done[0] != partner:
            self.front = None
            return
        preferred = self.front if self.done else partner
        if self.leg == preferred or self.leg == self.front:
            return
        if self._support(s, preferred) >= 0.:
            self.leg = preferred
            self.lift = s.feet[0, preferred].copy()
            self.swing_ticks = self.front_ticks if preferred < 2 else 12
            self.phase = 'place_'+('FL', 'FR', 'RL', 'RR')[preferred]
            self.reordered += 1
        elif not self.done and self.shift_ticks < 4:
            # Redistribute load while all anchors remain in place. A pending
            # preference cannot force a lift or extend the trial deadline.
            self.shift_ticks += 1
            self.held_transfers += 1
            self.leg = None
            self.phase = 'transfer'
        else:
            self.front = None

    def _place(self, s):
        goal = super()._place(s)
        if self.front is None or self.done or self.leg is not None or self.age == 0:
            return goal
        # A vertical load change in the null space of [1, x, y] preserves
        # net weight, roll moment and pitch moment about the base. Never
        # remove load from the pair below the support reserve.
        xy = s.feet[0, :, :2]-s.pos[0, :2]
        basis = np.column_stack((np.ones(4), xy))
        weights = np.linalg.svd(basis, full_matrices=True)[0][:, -1]
        weights *= np.sign(weights[self.front])/max(abs(weights).max(), 1.e-9)
        desired = [self.front, 3-self.front]
        receiver = [self.front ^ 1, (3-self.front) ^ 1]
        if min(weights[desired]) <= 0. or max(weights[receiver]) >= 0.:
            return goal
        amount = min(10., .25*max(0., min(s.loads[0, desired])-5.))
        force = np.zeros((4, 3))
        force[:, 2] = amount*weights
        q = s.q[0, LEG_ORDER].reshape(4, 3)
        change = _reaction_torque(q, s.rot[0].apply(force))/self.kp
        return goal + change*min(1., .01/max(1.e-9, abs(change).max()))
