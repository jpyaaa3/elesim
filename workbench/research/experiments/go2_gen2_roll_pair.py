"""Offline lateral CTS feedback using loaded left/right pairs only."""
import numpy as np

if __package__:
    from .go2_repair_finish import LEG_ORDER, _reaction_torque
else:
    from go2_repair_finish import LEG_ORDER, _reaction_torque


def vertical_pair(rpy, omega, loads, feet):
    """Balance on each axle first. Limit coupled pitch in diagonal stance."""
    roll, pitch, yaw = rpy
    rate = omega[0] + np.tan(pitch)*(np.sin(roll)*omega[1] + np.cos(roll)*omega[2])
    preview = roll + .06*rate
    moment = np.clip(40.*(preview - np.clip(preview, -.105, .105)), -3., 3.)
    # Excess positive roll requires greater upward support on the right.
    # Limit pitch coupling when feet are staggered along the travel axis.
    lever = feet[::2, :2] - feet[1::2, :2]
    width = lever @ [-np.sin(yaw), np.cos(yaw)]
    length = np.linalg.norm(lever, axis=1)
    reserve = np.maximum(loads.reshape(2, 2).min(1) - 5., 0.)
    reserve[width < .8*length + .01] = 0.
    if moment and not reserve.any():
        # Only a true two-leg diagonal. A positive roll calls for easing
        # the left leg, which also pitches the nose down when FL is loaded.
        pair = np.flatnonzero(loads > 5.)
        if len(pair) == 2 and pair.sum() == 3:
            left, right = sorted(pair, key=lambda i: i % 2)
            arm = feet[left, :2] - feet[right, :2]
            span = arm @ [-np.sin(yaw), np.cos(yaw)]
            fore = arm @ [np.cos(yaw), np.sin(yaw)]
            pitch_rate = np.cos(roll)*omega[1] - np.sin(roll)*omega[2]
            adverse = (pitch + .06*pitch_rate) * np.sign(fore*moment)
            if span > .08 and adverse < .14:
                # Cap total moment at 3 Nm and pitch at 2 Nm. Fade the
                # pitch budget as the predicted adverse tilt approaches 8°.
                pitch_budget = 2.*np.clip((.14-adverse)/.05, 0., 1.)
                effort = min(abs(moment)/np.linalg.norm(arm),
                             pitch_budget/max(abs(fore), .01),
                             .15*(loads[pair].min()-5.))
                result = np.zeros(4)
                result[left] = np.sign(moment)*effort
                result[right] = -result[left]
                return result
    effort = reserve * np.clip(moment / max(float(length @ reserve), .01), -.15, .15)
    return np.column_stack((effort, -effort)).ravel()


def roll_target(sample, request):
    delta = np.zeros(12)
    if request[0] or not request[1]:
        return delta
    vertical = vertical_pair(sample.rpy[0], sample.omega[0], sample.loads[0], sample.feet[0])
    if not vertical.any():
        return delta
    world = np.zeros((4, 3))
    world[:, 2] = vertical
    force = sample.rot[0].apply(world)
    tau = _reaction_torque(sample.q[0, LEG_ORDER].reshape(4, 3), force).ravel()
    if not np.isfinite(tau).all():
        raise ValueError("invalid roll couple")
    delta[LEG_ORDER] = tau / (20.*max(1., float(abs(tau).max())))
    return delta
