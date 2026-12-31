"""Check the achieved descent of a swinging rear toe during a forward stop."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_compound_regression import JOINT
    from .go2_home_phase import feet_of, joints_of
    from .go2_repair_home import RepairRegression
else:
    from go2_compound_regression import JOINT
    from go2_home_phase import feet_of, joints_of
    from go2_repair_home import RepairRegression

STEP = .005
LIMIT = .04
GRAVITY = 9.81


def descent(goal, offset, vertical, leg, bounds):
    """Recover only unachieved vertical travel relative to the unloaded target."""
    target = feet_of(goal)
    height = (feet_of(goal-offset)[leg]-target[leg]) @ vertical
    missing = max(.040-height, 0.)
    for _ in range(5):
        if missing < 1.e-9:
            break
        moved = target.copy()
        moved[leg] -= missing*vertical
        q = joints_of(moved)
        if q is not None:
            delta = np.zeros(12)
            delta[leg::4] = q[leg::4]-goal[leg::4]
            if (abs(delta).max() <= LIMIT
                    and (goal[leg::4]+delta[leg::4] >= bounds[0,leg::4]).all()
                    and (goal[leg::4]+delta[leg::4] <= bounds[1,leg::4]).all()):
                return delta
            missing *= min(.5, .99*LIMIT/max(1.e-9, abs(delta).max()))
        else:
            missing *= .5
    return np.zeros(12)


class DescendingToe:
    """Use the original receiver's choice, tilt veto, contact and target history."""
    def __init__(self, trajectory, bounds, mass):
        self.base = trajectory
        self.start = trajectory.start
        self.bounds = np.asarray(bounds)[:,JOINT]
        self.weight = mass*GRAVITY
        self.delta = np.zeros(12)
        self.last_height = np.zeros(4)
        self.pending = None
        self.log = []

    def goals(self,*args):
        goal,active,hold = self.base.goals(*args)
        age,_,_,_,feet,loads,body = args[:7]
        tick = round(float(age[0])*100)
        if tick > 72:
            return goal, active, hold
        control = self.base.control
        foot = int(control.rear[0])
        z = feet[0,:,2]
        change = np.zeros(12)
        # A single supporting forefoot is still accelerating the trunk
        # upwards. A high free rear foot cannot absorb that impulse in time.
        if (active[0] and not hold[0] and foot in (2,3)
                and not control.touch[0] and not control.veto[0]):
            partner = 3-foot
            if (self.pending is None and control.stroke[0] >= .04-1.e-9
                    and z[foot] < self.last_height[foot] and body[0,9] > .02*GRAVITY
                    and loads[0,partner] >= self.weight and (loads[0]>5.).sum()==1):
                self.pending = foot
            if self.pending == foot and loads[0,foot] <= 1.:
                vertical = Rotation.from_quat(body[0,[4,5,6,3]]).as_matrix()[2]
                change = descent(goal[0], control.offset[0], vertical, foot, self.bounds)
        self.last_height = z.copy()
        self.delta = np.clip(change, self.delta-STEP, self.delta+STEP)
        self.log.append(np.r_[tick, foot, bool(self.delta.any()), self.delta])
        return goal+self.delta, active, hold


class AirtimeRegression(RepairRegression):
    def __init__(self, case, gait):
        if (case.get('r_airtime') is not True or case['key'] != 'W'
                or case.get('r_receive_mm') != 40 or case['path'] != 'RFixed'
                or any(case.get(k) for k in ('r_phase','r_precision','r_research_arm',
                                              'r_last_contact','r_landing'))):
            raise ValueError('Airtime study requires the unmodified 40 mm receiver')
        super().__init__(case, gait)
        self.toe = None

    def step(self, k, s):
        result = super().step(k, s)
        if k-self.case['n']==20:
            p = self.gait.policy
            if p.stand is not self.landing or self.landing is None:
                raise ValueError('Missing forefoot handover')
            # Fixed unloaded plate and 4.5 kg assembly in the Home trials.
            self.toe = DescendingToe(p.stand, p.bounds, 19.803112)
            p.stand = self.toe
        return result

    def export(self):
        log = self.toe.log if self.toe else []
        return {**super().export(), 'r_airtime_log': np.asarray(log).reshape(-1,15)}
