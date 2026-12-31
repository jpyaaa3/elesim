"""Small stance effort offsets during the first W diagonal, development only."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_brake_swap import SwapRegression
    from .go2_repair_home_landing import leg_jacobians
else:
    from go2_robust_brake_swap import SwapRegression
    from go2_repair_home_landing import leg_jacobians


MODES = ("zero", "coast", "spread", "joint")


def offset(mode, tick, q, loads, orientation, heading):
    """Return an equivalent PD target increment in joint-major order."""
    if mode not in MODES:
        raise ValueError("unknown effort correction")
    result = np.zeros(12)
    if not 21 <= tick <= 39 or mode == "zero":
        return result
    # Leave both contacts alone if the diagonal is unloading. Preserve
    # the stored 20-tick entry and ramp down before the first planned lift.
    authority = np.clip((min(loads[0], loads[3])-10.)/20., 0., 1.)
    ramp = min(1., (tick-20)/5., (40-tick)/5.) * authority
    if not ramp:
        return result
    basis = orientation.inv() * Rotation.from_euler("z", heading)
    jac = leg_jacobians(q)
    for leg, side in ((0, 1.), (3, -1.)):
        # Reduce forward toe drive to retain more forward body momentum.
        # Opposed lateral increments resist observed FL/RR inward motion.
        force = [-1.8 if mode in ("coast", "joint") else 0.,
                 1.5*side if mode in ("spread", "joint") else 0., 0.]
        result[leg::4] = ramp * (jac[leg].T @ basis.apply(force)) / 90.
    return np.clip(result, -.010, .010)


class CatchGoals:
    def __init__(self, base, mode):
        self.base = base
        self.start = base.start
        self.mode = mode
        self.trace = []

    def goals(self, *args):
        target, active, hold = self.base.goals(*args)
        age, q, _, _, _, loads, body, heading = args[:8]
        tick = int(round(age[0]*100))
        delta = np.zeros(12)
        if active[0] and not hold[0]:
            rot = Rotation.from_quat(body[0, [4, 5, 6, 3]])
            delta = offset(self.mode, tick, q[0], loads[0], rot, heading[0])
        self.trace.append(np.r_[tick, delta])
        return target + delta[None], active, hold


class CatchRegression(SwapRegression):
    def __init__(self, case, gait):
        config = dict(case)
        self.catch_mode = config.pop("r_catch")
        if (self.catch_mode not in MODES or config["r_swap"] != "both"
                or config["n"] != 1452 or config["phase"] != 6):
            raise ValueError("unregistered W intervention")
        self.catch_goals = None
        super().__init__(config, gait)

    def step(self, k, s):
        if k == self.case["n"] + 20:
            np.testing.assert_array_equal(self.gait.ref["kp"], np.full(12, 90.))
            policy = self.gait.policy
            self.catch_goals = CatchGoals(policy.stand, self.catch_mode)
            policy.stand = self.catch_goals
        return super().step(k, s)

    def export(self):
        trace = self.catch_goals.trace if self.catch_goals else []
        return dict(super().export(), r_catch_trace=np.asarray(trace))
