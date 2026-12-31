"""One anticipatory damping tick for the offline delayed four-foot stop."""
import numpy as np

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER

if __package__:
    from .go2_arm_settle import ArmSettle, _budget, _predict
    from .go2_lateral_damping import _couple
    from .go2_repair_finish import _reaction_torque
else:
    from go2_arm_settle import ArmSettle, _budget, _predict
    from go2_lateral_damping import _couple
    from go2_repair_finish import _reaction_torque


def _angular_lead(gyro, previous_gyro, latest_rate, previous_rate):
    """Bound magnitude as in ArmSettle and advance only agreed components."""
    gain = _predict(gyro, previous_rate, latest_rate)
    if not gain:
        return None
    # A decaying or reversing component can be close to zero. Estimate its
    # direction from the two independent changes, never from the score.
    dg, dr = gyro-previous_gyro, latest_rate-previous_rate
    agreed = np.where(dg*dr > 0., np.sign(dr)*np.minimum(abs(dg), abs(dr)), 0.)
    if agreed @ gyro <= 0.:
        return None
    predicted = gyro+2.*agreed
    limit = (1.+gain)*np.linalg.norm(gyro)
    return predicted * min(1., limit/np.linalg.norm(predicted))


class TimedSettle(ArmSettle):
    """Fresh instance per release, called after the regular landing command.

    Normal shape and incremental lead keep their original shared budgets.
    A single early couple is permitted only before any regular damping and
    only on a predicted entry to the original low-speed window.
    """

    def __init__(self):
        super().__init__({'mode': 'both'})
        self.early = False
        self.velocity = None
        self.gyro = None

    def apply(self, finish, s, goal):
        if (goal is None or finish.fault or len(finish.done) != 4 or finish.leg is not None
                or finish.phase not in ('settle', 'hold') or self.ticks >= 60):
            return goal
        previous_rate, previous_velocity, previous_gyro = self.rate, self.velocity, self.gyro
        v, gyro = s.world_velocity[0], s.omega[0]
        self.velocity, self.gyro = v.copy(), gyro.copy()
        regular = super().apply(finish, s, goal)
        if (self.early or self.armed or self.bearing < 3 or previous_rate is None
                or getattr(finish, 'damp', 0.) <= 0. or finish.landing_age >= 0
                or getattr(finish, 'damping_ticks', 0) or regular is not goal):
            return regular
        # Four-foot acceptance, hold criteria and the normal damping clock
        # are never changed. An early impulse cannot start a new decay tail.
        if (np.linalg.norm(v) <= .025 or np.linalg.norm(2.*v-previous_velocity) > .025
                or v @ (2.*v-previous_velocity) <= 0.):
            return regular
        rate = _angular_lead(gyro, previous_gyro, self.rate, previous_rate)
        if rate is None:
            return regular
        arms = s.rot[0].apply(s.feet[0]-s.feet[0].mean(axis=0))
        loads = s.loads[0]
        force = _couple(arms, loads, rate*finish.damp/2.25)
        joints = s.q[0, LEG_ORDER].reshape(4, 3)
        dq = _reaction_torque(joints, force)/finish.kp
        zero = np.zeros_like(force)
        scale = _budget(loads, zero, force, zero, dq)
        if scale <= 0. or not dq.any():
            return regular
        self.early = True
        return goal + scale*dq.ravel()
