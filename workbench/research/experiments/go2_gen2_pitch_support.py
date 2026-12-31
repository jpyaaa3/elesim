"""Bounded pitch feedback during a forward D2 approach on level terrain."""
import numpy as np

if __package__:
    from .go2_repair_finish import LEG_ORDER, _reaction_torque
else:
    from go2_repair_finish import LEG_ORDER, _reaction_torque


def pressure_pair(rpy, gyro, feet, loads):
    """Return vertical foot-on-ground forces with zero resultant.

    A positive pitch is nose down. Push harder with the front and reduce
    the rear effort by the same amount, using only load above 5 N. A
    diagonal stance may also generate a roll couple, so bound the *whole*
    moment, including the lateral separation of the pressure centres.
    """
    rpy, gyro, feet, loads = (np.asarray(x, dtype=float) for x in (rpy, gyro, feet, loads))
    if (rpy.shape != (3,) or gyro.shape != (3,) or feet.shape != (4, 3)
            or loads.shape != (4,) or not np.isfinite(np.r_[rpy, gyro, feet.ravel(), loads]).all()):
        raise ValueError("invalid pitch or support sample")
    result = np.zeros(4)
    roll, pitch, yaw = rpy
    pitch_rate = np.cos(roll)*gyro[1] - np.sin(roll)*gyro[2]
    # Preview 60 ms of rotation, the initial CTS unloading window. Leave
    # ordinary walking oscillations below four degrees alone.
    error = pitch + .06*pitch_rate - np.deg2rad(4.)
    if error <= 0.:
        return result
    reserve = np.maximum(loads - 5., 0.).reshape(2, 2)
    available = reserve.sum(axis=1)
    if min(available) <= 0.:
        return result
    share = reserve / available[:, None]
    centers = np.einsum("ij,ijk->ik", share, feet[:, :2].reshape(2, 2, 2))
    lever = centers[0] - centers[1]
    if lever @ [np.cos(yaw), np.sin(yaw)] <= 0.:
        return result
    # 40 Nm/rad with a 3 Nm cap. Withdraw at most 15% of the loaded
    # margin from any supporting foot. No effort is added to a swing leg.
    effort = min(.15*min(available), min(40.*error, 3.)/max(1.e-9, np.linalg.norm(lever)))
    return effort * np.r_[-share[0], share[1]]


def pitch_target(sample, command):
    """Add the couple to the current CTS reference, before the learned residual."""
    command = np.asarray(command, dtype=float)
    if command.shape != (3,) or not np.isfinite(command).all():
        raise ValueError("invalid velocity command")
    delta = np.zeros(12)
    if command[0] <= 0.:
        return delta
    vertical = pressure_pair(sample.rpy[0], sample.omega[0], sample.feet[0], sample.loads[0])
    if not vertical.any():
        return delta
    q = np.asarray(sample.q[0], dtype=float)
    if q.shape != (12,) or not np.isfinite(q).all():
        raise ValueError("invalid support angles")
    world = np.zeros((4, 3))
    world[:, 2] = vertical
    force = sample.rot[0].apply(world)
    tau = _reaction_torque(q[LEG_ORDER].reshape(4, 3), force).ravel()
    if not np.isfinite(tau).all():
        raise ValueError("invalid pressure couple")
    # In the CTS servo, one radian of reference produces 20 Nm. Scale the
    # four legs together to keep the commanded correction within 1 Nm.
    delta[LEG_ORDER] = tau / (20.*max(1., np.max(np.abs(tau))))
    return delta
