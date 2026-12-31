"""Causal handover opportunities for offline short-stop diagnostics."""
import numpy as np

LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()
BLEND_TICKS = 6


def blend_request(age, held_position, q, dq, kp, kd, walking):
    """Blend in motor torque coordinates over the brake's 60 ms transition.

    The last written position is leg-major. All other inputs and the return
    value are joint-major. Recompute its PD request at each current state.
    Both endpoints use the walking motor envelope. The first sample already
    carries the fresh request, and the sixth uses walking alone.
    """
    if type(age) is not int or not 0 <= age < BLEND_TICKS:
        raise ValueError("outside restart transition")
    inputs = [np.asarray(a, dtype=float) for a in (held_position, q, dq, kp, kd, walking)]
    if any(a.shape != (12,) or not np.isfinite(a).all() for a in inputs):
        raise ValueError("invalid restart servo vector")
    held, q, dq, kp, kd, walking = inputs
    if (kp <= 0).any() or (kd < 0).any():
        raise ValueError("invalid restart gains")
    goal = np.empty(12)
    goal[LEG_ORDER] = held
    low = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    high = np.clip(23.5*(1.-dq/30.), 0., 23.5)
    prior = np.clip(kp*(goal-q)-kd*dq, low, high)
    fresh = np.clip(walking, low, high)
    u = (age+1)/BLEND_TICKS
    alpha = u*u*(3.-2.*u)
    return np.clip((1.-alpha)*prior + alpha*fresh, low, high)


def opportunity(brake, tick, previous_loads, sample):
    """Inspect the current sample before advancing the brake by one tick.

    The caller must have a fresh nonzero request. No state is advanced here.
    This is only a mechanical prerequisite, never a Stand or motion verdict.
    """
    if type(tick) is not int or tick < 1:
        raise ValueError("invalid physical clock")
    loads = np.asarray(sample.loads[0])
    old = np.asarray(previous_loads)
    if (loads.shape != (4,) or old.shape != (4,)
            or not np.isfinite(np.stack((loads, old))).all()):
        raise ValueError("missing adjacent load observations")
    if (tick % 2 or brake.age < 0 or brake.fault or brake.hold
            or brake.landing_loads is not None or min(old.min(), loads.min()) <= 5.):
        return None
    if brake.leg is None:
        return brake.phase if brake.phase in ("transfer", "settle") else None
    if brake.step == 0:
        # Both the toe lift and diagonal preload have zero swing weight.
        return "before_lift"
    if brake.step >= brake.swing_ticks and brake.bearing == 1:
        # The first bearing sample was counted on the previous tick.
        return "touchdown"
    return None
