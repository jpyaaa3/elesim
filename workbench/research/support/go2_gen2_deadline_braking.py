"""One offline hypothesis for the turn965control worker's CTS braking interval.

Keep the CTS table, its command history and the actor untouched. Add a small
vertical pair at two *already bearing* forefeet before motor mixing, only
when the projected forward support margin and rear loading are both low.
"""
import numpy as np


def fore_pair(sample):
    """Return two downward force magnitudes, then the measured guard inputs.

    The heading-frame intercept is the forefoot line at the measured base
    midline. The 180 ms speed preview approximates sqrt(0.32 m / g). It is
    a causal proxy, unconnected to the simulator's payload or full CoM.
    """
    rpy, omega, velocity, pos, loads, feet = (
        np.asarray(getattr(sample, name)[0], dtype=float)
        for name in ("rpy", "omega", "world_velocity", "pos", "loads", "feet"))
    if (any(a.shape != (3,) for a in (rpy, omega, velocity, pos))
            or loads.shape != (4,) or feet.shape != (4, 3)
            or not np.isfinite(np.r_[rpy, omega, velocity, pos, loads, feet.ravel()]).all()):
        raise ValueError("invalid delivered brake sample")
    roll, pitch, yaw = rpy
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    speed = velocity[:2] @ forward
    points = feet[:2, :2] - pos[:2]
    x = points @ forward
    left, right = points @ [-forward[1], forward[0]]
    rate = np.cos(roll)*omega[1] - np.sin(roll)*omega[2]
    preview = pitch + .06*rate
    normal = np.maximum(loads, 0.)
    rear = normal[2:].sum()/max(1., normal.sum())
    if left <= .02 or right >= -.02:
        return np.zeros(2), (speed, preview, rear, 0.)

    # Cancel the roll moment about the base even with staggered feet.
    share = np.array([-right, left])/(left-right)
    arm = share @ x
    margin = arm - .18*speed
    observed = (speed, preview, rear, margin)
    if speed <= 0. or arm < .04 or min(loads[:2]) <= 5.:
        return np.zeros(2), observed
    # Request nose-up support only while a forward tipping motion is developing.
    # Fully release by 25% hind load or 75 mm of previewed forward support.
    moment = np.clip(40.*(preview - np.deg2rad(4.)), 0., 2.)
    moment *= np.clip((.25 - rear)/.15, 0., 1.) * np.clip((.075 - margin)/.05, 0., 1.)
    budget = min(12., .15*min((loads[:2]-5.)/share))
    return share*min(budget, moment/arm), observed


class ForwardBrakeSupport:
    """Observe at 100 Hz and add only a bounded, non-accumulating target offset."""

    def __init__(self):
        self.trace = []

    def target(self, tick, age, last, request, sample, base):
        if age < 0 or age >= 24 or np.any(request) or last[0] <= 0.:
            return base
        force, observed = fore_pair(sample)
        delta = np.zeros(12)
        if force.any():
            if __package__:
                from ..experiments.go2_repair_finish import LEG_ORDER, _reaction_torque
            else:
                from go2_repair_finish import LEG_ORDER, _reaction_torque
            world = np.zeros((4, 3))
            world[:2, 2] = -force
            tau = _reaction_torque(sample.q[0, LEG_ORDER].reshape(4, 3),
                                   sample.rot[0].apply(world)).ravel()
            if not np.isfinite(tau).all():
                raise ValueError("invalid forefoot reaction")
            # Uniform scaling preserves both force shares. The outgoing motor
            # command is back to the original law before the first placement.
            scale = min(1., (age+1)/4., (23-age)/5.) * .8/max(.8, abs(tau).max())
            force *= scale
            delta[LEG_ORDER] = tau*scale/20.
        self.trace.append(np.r_[tick, age, observed, force, delta])
        return base+delta if delta.any() else base

    def export(self):
        # tick, age, speed, pitch preview, hind share, margin, FL/FR N, 12 rad
        return {"gen2_fore_support": np.asarray(self.trace, dtype=float).reshape(-1, 20)}


def overlay(raw):
    """Patch just the offline trial. The caller also stages this module flat."""
    text = raw.decode() if isinstance(raw, bytes) else raw
    if "ForwardBrakeSupport" in text:
        raise ValueError("already patched forward brake")
    changes = (
        ("    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_braking import ForwardBrakeSupport
    fore_support=ForwardBrakeSupport()"""),
        ("            demand = 20*(gait.cts[0]-s.q[0])-.5*dq", """            brake_base = gait.cts[0]
            if event_stop and entry is None:
                brake_base = fore_support.target(k,age,last,u,sensed,brake_base)
            demand = 20*(brake_base-s.q[0])-.5*dq"""),
        ("goal=robust.target(k,sensed,u,gait.cts[0],False,",
         "goal=robust.target(k,sensed,u,brake_base,False,"),
        ("    if replay:\n        evidence.update(replay.finish())",
         "    evidence.update(fore_support.export())\n    if replay:\n        evidence.update(replay.finish())"),
    )
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("unrecognized braking trial anchor " + old)
        text = text.replace(old, new)
    compile(text, "go2_compound_trial.py", "exec")
    return text.encode() if isinstance(raw, bytes) else text
