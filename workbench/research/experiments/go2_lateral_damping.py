"""Short settling correction for a measured yaw reversal after lateral braking."""
import numpy as np

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER

if __package__:
    from .go2_compound_finish import LoadedFinish, _ease
    from .go2_lateral_support import LateralSupport
    from .go2_repair_finish import _reaction_torque
else:
    from go2_compound_finish import LoadedFinish, _ease
    from go2_lateral_support import LateralSupport
    from go2_repair_finish import _reaction_torque


def _forecast(previous, latest):
    return latest + 3. * (latest - previous)


def _conservative_rate(previous, latest, gyro):
    # At the zero crossing even the sign of a recent gyro sample is unsafe.
    # Discard an axis if it might reverse in the next 30 ms. Extrapolation
    # can only reduce the correction, never amplify the measured rate.
    forecast = _forecast(previous, latest)
    agree = (latest * forecast > 0.) & (latest * gyro > 0.)
    lower = np.minimum(np.minimum(abs(latest), abs(forecast)), abs(gyro))
    return np.where(agree, np.sign(latest) * lower, 0.)


def _couple(arms, loads, rate):
    # Request a pure moment on the ground. A common multiplier preserves
    # zero net force even if a single foot has a small load reserve.
    if loads.min() <= 5.:
        return np.zeros_like(arms)
    gram = arms.T @ arms
    inertia = np.trace(gram)*np.eye(3) - gram
    moment = 2.25 * rate * [12., 18., 22.]
    force = np.cross(np.linalg.solve(inertia + .0001*np.eye(3), moment), arms)
    reserve = .14 * (loads - 5.)
    scale = np.min(reserve / np.maximum(1.e-6, np.linalg.norm(force, axis=1)))
    return force * min(1., float(scale))


class LateralDamping(LateralSupport):
    """Maintain the selected placement law, then damp a terminal rebound."""

    def __init__(self, ref, stand, config):
        if (not isinstance(config, dict) or set(config) != {"mode", "damp"}
                or config["damp"] is not True or config["mode"] not in ("base", "load", "landing")):
            raise ValueError("Expected one placement law with damp enabled")
        self.base_only = config["mode"] == "base"
        super().__init__(ref, stand, {"mode": "load" if self.base_only else config["mode"]})
        self.previous_pose = None
        self.previous_rate = None
        self.hold_ticks = 0
        self.damping_ticks = 0

    def _advance(self, s):
        if self.base_only:
            LoadedFinish._advance(self, s)
        else:
            super()._advance(s)

    def command(self, s, tau):
        goal = super().command(s, tau)
        if goal is None or self.fault or len(self.done) < 3 or self.damping_ticks >= 36:
            return goal
        if self.hold:
            self.hold_ticks += 1
            if not self.damping_ticks and self.hold_ticks > 6:
                return goal

        # All three attitudes and the gyro come from the same delivered
        # stream. Relative rotations avoid yaw wrap and Euler sign errors.
        pose = s.rot[0]
        latest = None if self.previous_pose is None else (
            self.previous_pose * pose.inv()).as_rotvec() * 100.
        previous = self.previous_rate
        self.previous_pose, self.previous_rate = pose, latest
        if not self.hold or previous is None:
            return goal

        loads, gyro = s.loads[0], s.omega[0]
        if not self.damping_ticks:
            # Enable only during an early, slow four-foot catch and a
            # rapid collapse of yaw rate. A quiet Stand cannot arm it.
            if (loads.min() <= 5. or np.linalg.norm(gyro) > .12
                    or np.linalg.norm(s.world_velocity[0]) > .025
                    or abs(previous[2]) <= .04
                    or previous[2] * _forecast(previous, latest)[2] > 0.):
                return goal
        self.damping_ticks += 1
        if loads.min() <= 5. or self.damping_ticks >= 36:
            return goal
        rate = _conservative_rate(previous, latest, gyro)
        arms = pose.apply(s.feet[0] - s.feet[0].mean(0))
        force = _couple(arms, loads, rate)
        q = s.q[0, LEG_ORDER].reshape(4, 3)
        delta = _reaction_torque(q, force) / self.kp
        decay = 1. - _ease((self.damping_ticks - 16) / 20.)
        return goal + decay * delta.ravel() * min(1., .015/max(1.e-6, abs(delta).max()))
