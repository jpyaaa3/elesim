"""Measured gravity compensation for four-foot holds in loaded D2 experiments."""
import numpy as np

if __package__:
    from .go2_gen2_stand_trim import LEG_ORDER, _reaction_torque
else:
    from go2_gen2_stand_trim import LEG_ORDER, _reaction_torque


class StanceLoad:
    """Estimate the sustained fore-hind support imbalance without a mass label.

    At quiet Stand the added moment is approximately half the stance length
    times the excess front-minus-rear reaction. Equal and opposite vertical
    loads at the four feet counter that moment without requesting lift.
    Keep the existing small pitch feedback and its limit separate.
    """

    def __init__(self, feedback):
        self.feedback = feedback
        self.imbalance = None
        self.force = 0.
        self.gravity = np.zeros(12)
        self.trim = np.zeros(12)

    def apply(self, sample):
        self.trim = self.feedback.apply(sample)
        load = np.asarray(sample.loads[0], dtype=float)
        speed = np.linalg.norm(sample.world_velocity[0])
        rate = np.linalg.norm(sample.omega[0])
        if not np.isfinite(np.r_[load, speed, rate, sample.q[0], self.trim]).all():
            raise ValueError("invalid support measurement")
        if max(abs(self.trim)) > .005000001:
            raise ValueError("excess pitch feedback")
        self.gravity.fill(0.)
        if min(load) <= 5. or speed >= .10 or rate >= .30:
            self.imbalance = None
            self.force = 0.
            return self.trim.copy()

        # Discard landing impacts and never infer payload from a single sample.
        quiet = speed < .035 and rate < .15 and min(load) > 15.
        demand = 0.
        if quiet:
            difference = float(load[:2].sum()-load[2:].sum())
            if self.imbalance is None:
                self.imbalance = difference
            else:
                self.imbalance += .125*(difference-self.imbalance)
                # Target 60 N, below the measured 72 N at 0.89 deg pitch
                # error on the calibration panel. Four feet share the excess.
                # each correction to half the remaining support reserve.
                demand = .25*max(0., self.imbalance-60.)
        else:
            self.imbalance = None
        self.force += float(np.clip(demand-self.force, -.35, .35))
        self.force = min(self.force, 9., .5*(min(load)-5.))
        if not self.force:
            return self.trim.copy()
        forces = np.zeros((4, 3))
        forces[:, 2] = self.force*np.array([-1., -1., 1., 1.])
        q = sample.q[0, LEG_ORDER].reshape(4, 3)
        delta = (_reaction_torque(q, forces)/self.feedback.kp).ravel()
        self.gravity[:] = delta*min(1., .015/max(1.e-12, max(abs(delta))))
        return self.gravity+self.trim
