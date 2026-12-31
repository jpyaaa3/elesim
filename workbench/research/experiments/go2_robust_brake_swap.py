"""Development counterfactual. Swap stored lead and/or realignment at selection only."""
import numpy as np

if __package__:
    from .go2_repair_home import RepairRegression
else:
    from go2_repair_home import RepairRegression


def swap(bank, chosen, mode):
    if mode not in ("base", "lead", "stand", "both"):
        raise ValueError("unknown transfer")
    lead = 113 if mode in ("lead", "both") else chosen
    stand = 113 if mode in ("stand", "both") else chosen
    # Rows stored by the gait are shared between trials. Only private copies
    # can be edited. The nearest-neighbour signature itself stays untouched.
    result = dict(bank)
    for key, donor in (("lead_records", lead), ("coeff", stand), ("feedback", stand)):
        result[key] = bank[key].copy()
        result[key][chosen] = bank[key][donor]
    result["coeff"][chosen, :3] = bank["coeff"][lead, :3]
    return result, (chosen, lead, stand)


class SwapRegression(RepairRegression):
    def __init__(self, case, gait):
        c = dict(case)
        self.mode = c.pop("r_swap")
        self.swap_indices = ()
        super().__init__(c, gait)

    def step(self, k, s):
        if k != self.case["n"]+7:
            return super().step(k, s)
        policy = self.gait.policy
        bank = policy.finish
        if self.key != "W" or policy.stand is not None or float(bank["lead_begin"]) != .07:
            raise ValueError("unexpected selection boundary")
        sig = np.column_stack((s.q, .08*s.dq))
        chosen = int(np.linalg.norm(bank["signatures"]-sig, axis=1).argmin())
        policy.finish, self.swap_indices = swap(bank, chosen, self.mode)
        try:
            super().step(k, s)
        finally:
            policy.finish = bank

    def export(self):
        return dict(super().export(), r_swap_indices=np.asarray(self.swap_indices))


class SwingAxis:
    """Change the final diagonal only while the two toes are unloaded."""
    def __init__(self, base, direction):
        self.base = base
        self.start = base.start
        self.direction = direction
        self.previous = self.shift = None
        self.trace = []
        self.finished = False

    def goals(self, *args):
        if __package__:
            from .go2_repair_home_landing import leg_jacobians
        else:
            from go2_repair_home_landing import leg_jacobians
        from scipy.spatial.transform import Rotation
        goal, active, hold = self.base.goals(*args)
        t, q, _, _, feet, loads, body, heading = args[:8]
        tick = int(round(t[0]*100))
        side = np.array([-np.sin(heading[0]), np.cos(heading[0]), 0.])
        axis = (feet[0,:2].mean(0)-feet[0,2:].mean(0)) @ side
        free = bool(active[0] and not hold[0] and max(loads[0,1:3]) <= 1.)
        if self.shift is not None and not free:
            self.finished = True
        delta = np.zeros(12)
        if free and not self.finished and 71 <= tick <= 79:
            if self.shift is None:
                # Six-tick extrapolation from delivered samples, never the
                # measured post-landing yaw. Bound the change to one cm.
                self.shift = float(np.clip(axis + 6*(axis-self.previous), -.010, .010))
            rotation = Rotation.from_quat(body[0,[4,5,6,3]]).inv()
            ramp = min(1.,(tick-70)/4.)
            vector = rotation.apply(side)*self.shift*self.direction*ramp
            jac = leg_jacobians(q[0])
            for leg, sign in ((1,-1.),(2,1.)):
                if abs(np.linalg.det(jac[leg])) > 1.e-5:
                    delta[leg::4] = np.clip(np.linalg.solve(jac[leg],sign*vector),-.035,.035)
        self.previous = axis
        self.trace.append(np.r_[tick,axis,free,self.shift or 0.,delta])
        return goal + delta[None], active, hold


class SwingRegression(SwapRegression):
    def __init__(self, case, gait):
        c = dict(case)
        self.direction = c.pop('r_axis_direction')
        if self.direction not in (-1,0,1) or c['r_swap'] != 'both' or c['n'] != 1452:
            raise ValueError('unregistered swing intervention')
        self.adjustment = None
        super().__init__(c,gait)

    def step(self, k, s):
        if k == self.case['n'] + 69:
            policy = self.gait.policy
            self.adjustment = SwingAxis(policy.stand, self.direction)
            policy.stand = self.adjustment
        return super().step(k,s)

    def export(self):
        return dict(super().export(),r_swing_axis=np.asarray(
            self.adjustment.trace if self.adjustment else []))
