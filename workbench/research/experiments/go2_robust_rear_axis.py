"""Isolate the effect of retaining the rear swing offset until contact."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_brake_swap import SwingAxis, SwapRegression
    from .go2_repair_home_landing import leg_jacobians
else:
    from go2_robust_brake_swap import SwingAxis, SwapRegression
    from go2_repair_home_landing import leg_jacobians


class RearAxis(SwingAxis):
    extending = False

    def goals(self, *args):
        goal, active, hold = super().goals(*args)
        t, q, _, _, _, loads, body, heading = args[:8]
        tick = int(round(t[0]*100))
        if tick == 79:
            self.extending = bool(self.trace[-1][6::4].any())
        elif tick >= 80 and self.extending:
            # Front contact terminates the paired correction, but should
            # not retract the still airborne rear toe.
            self.extending = bool(tick <= 90 and active[0] and not hold[0]
                                  and loads[0,2] <= 1.)
            if self.extending:
                jac = leg_jacobians(q[0])[2]
                if abs(np.linalg.det(jac)) > 1.e-5:
                    side = np.array([-np.sin(heading[0]), np.cos(heading[0]), 0.])
                    rotation = Rotation.from_quat(body[0,[4,5,6,3]]).inv()
                    vector = rotation.apply(side)*self.shift*self.direction
                    delta = np.clip(np.linalg.solve(jac, vector), -.035, .035)
                    self.trace[-1][6::4] = delta
                    goal[0,2::4] += delta
        return goal, active, hold


class RearRegression(SwapRegression):
    def __init__(self, case, gait):
        c = dict(case)
        if c.pop('r_axis_direction') != 1 or c['r_swap'] != 'both' or c['n'] != 1452:
            raise ValueError('unexpected rear extension')
        self.adjustment = None
        super().__init__(c, gait)

    def step(self, k, s):
        if k == self.case['n']+69:
            policy = self.gait.policy
            self.adjustment = RearAxis(policy.stand, 1)
            policy.stand = self.adjustment
        return super().step(k, s)

    def export(self):
        return dict(super().export(), r_swing_axis=np.asarray(
            self.adjustment.trace if self.adjustment else []))
