"""Terminal four-contact correction for offline, loaded Go2 walking.

Run after finish.command. The finish still owns the four placements, position
write, fault handling and time limit. No arm label or scoring reference needed.
"""
import numpy as np

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER

if __package__:
    from .go2_compound_finish import _ease
    from .go2_lateral_damping import _couple
    from .go2_repair_finish import _reaction_torque
else:
    from go2_compound_finish import _ease
    from go2_lateral_damping import _couple
    from go2_repair_finish import _reaction_torque


def footprint(feet, reference, pose):
    """World XY shape error, orthogonal to rigid translation and yaw."""
    xy = feet[:, :2] - feet[:, :2].mean(axis=0)
    target = pose.inv().apply(reference)[:, :2]
    residual = target - target.mean(axis=0) - xy
    tangent = np.column_stack((-xy[:, 1], xy[:, 0]))
    inertia = np.sum(tangent*tangent)
    if inertia < 1.e-6:
        return np.zeros((4, 2))
    return residual - tangent * (np.sum(residual*tangent) / inertia)


def _predict(gyro, previous, latest):
    """Two-tick angular lead, along a direction observed to be accelerating."""
    speed = np.linalg.norm(gyro)
    if (previous is None or not .035 < speed < .10 or
            np.linalg.norm(gyro-latest) > .015 or previous @ latest <= 0.):
        return 0.
    increase = (latest-previous) @ gyro / speed
    return max(0., min(2.*increase, .02, .10-speed)) / speed


def _budget(loads, prior, change, prior_q, change_q):
    """One common multiplier retains internal-force and pure-couple geometry."""
    room = .14*(loads-5.) - np.linalg.norm(prior, axis=1)
    force_scale = np.min(room / np.maximum(1.e-8, np.linalg.norm(change, axis=1)))
    joint_scale = np.min((.015-abs(prior_q)) / np.maximum(1.e-8, abs(change_q)))
    return float(np.clip(min(force_scale, joint_scale), 0., 1.))


class ArmSettle:
    """One instance per independent release. Only delivered samples enter."""

    def __init__(self, config):
        if (not isinstance(config, dict) or set(config) != {'mode'} or
                config['mode'] not in ('shape', 'predict', 'both')):
            raise ValueError('Choose shape, predict or both')
        self.shape = config['mode'] != 'predict'
        self.predict = config['mode'] != 'shape'
        self.previous_pose = self.rate = None
        self.ticks = 0
        self.bearing = 0
        self.armed = False

    def apply(self, finish, s, goal):
        if (goal is None or finish.fault or len(finish.done) != 4 or
                finish.leg is not None or self.ticks >= 60):
            return goal
        self.ticks += 1
        pose, loads, gyro = s.rot[0], s.loads[0], s.omega[0]
        previous = self.rate
        if self.previous_pose is not None:
            self.rate = (self.previous_pose * pose.inv()).as_rotvec()*100.
        self.previous_pose = pose
        self.bearing = self.bearing+1 if loads.min() > 5. else 0
        # Do not stack active lateral damping or push through an unloading toe.
        if self.bearing < 2 or 0 < getattr(finish, 'damping_ticks', 0) < 36:
            return goal

        # RepairFinish already applies a couple. Count its existing load
        # and joint demand against the same limits before adding any lead.
        age = getattr(finish, 'landing_age', -1)
        prior = np.zeros((4, 3))
        change = np.zeros_like(prior)
        q = s.q[0, LEG_ORDER].reshape(4, 3)
        if 0 < age < 36 and finish.damp:
            arms = pose.apply(s.feet[0]-s.feet[0].mean(axis=0))
            prior = _couple(arms, loads, gyro*finish.damp/2.25)
            base = _reaction_torque(q, prior)/finish.kp
            prior *= (1.-_ease((age-16)/20.))*min(1., .015/max(abs(base).max(), 1.e-6))
            if self.predict and age <= 16 and np.linalg.norm(s.world_velocity[0]) < .025:
                change += prior * _predict(gyro, previous, self.rate)
        if self.shape:
            error = footprint(s.feet[0], finish.ref['feet'], pose)
            span = np.linalg.norm(error, axis=1).max()
            if self.ticks <= 8 and span > .010:
                self.armed = True
            if self.armed:
                # Open a narrowed footprint without requesting net planar
                # force or a yaw moment. Ease out before the original deadline.
                weight = _ease((self.bearing-1)/5.) * (1.-_ease((self.ticks-44)/16.))
                weight *= _ease((span-.006)/.004)
                change += pose.apply(np.column_stack((error, np.zeros(4)))) * (600.*weight)
        if not change.any():
            return goal
        prior_q = _reaction_torque(q, prior)/finish.kp
        extra_q = _reaction_torque(q, change)/finish.kp
        return goal + _budget(loads, prior, change, prior_q, extra_q)*extra_q.ravel()
