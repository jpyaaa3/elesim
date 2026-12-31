"""Two separate, causal checks for the first diagonal handover in a turn."""
import numpy as np


def stance_offset(warm):
    """Estimate the horizontal COM projection from 200 ms of quiet support.

    Body height is not needed. Only yaw rotates a horizontal force centroid
    into the heading frame. The offset is frozen before the first command.
    """
    if warm.shape != (120, 52) or not np.isfinite(warm).all():
        raise ValueError("invalid preparation history")
    rows = warm[-20:]
    loads = rows[:, 6:10]
    if (np.min(loads) <= 5. or np.max(np.linalg.norm(rows[:, 10:13], axis=1)) >= .02
            or np.max(np.linalg.norm(rows[:, 13:16], axis=1)) >= .08):
        return None
    relative = rows[:, 28:40].reshape(-1, 4, 3)-rows[:, None, :3]
    x, y = ((relative[:, :, :2]*loads[:, :, None]).sum(1)/loads.sum(1)[:, None]).T
    c, s = np.cos(rows[:, 5]), np.sin(rows[:, 5])
    estimates = np.column_stack((c*x+s*y, -s*x+c*y))
    center = np.mean(estimates, axis=0)
    if (np.max(np.linalg.norm(estimates-center, axis=1)) > .005
            or np.linalg.norm(center) > .15):
        return None
    return center


def support_center(state, yaw, offset):
    if offset is None:
        return state.pos[0, :2]+.010*np.array([np.cos(yaw), np.sin(yaw)])
    c, s = np.cos(yaw), np.sin(yaw)
    return state.pos[0, :2]+np.array([c*offset[0]-s*offset[1], s*offset[0]+c*offset[1]])


def baseline(warm):
    offset = stance_offset(warm)
    if offset is None:
        return None
    loads = warm[-20:, 6:10]
    return offset, float(loads[:, 2:].sum()/loads.sum())


def weak_rear(loads, fore, support):
    """Compare the prospective support tripod with quiet four-foot support."""
    if support is None or fore not in (0, 1):
        return False
    rear = float(loads[2]+loads[3])
    return rear < support[1]*(rear+loads[1-fore])


def losing_contact(previous, current, total):
    """Veto a marginal pair of readings if the latest impact is unloading."""
    if not np.isfinite([previous, current, total]).all() or total < 0:
        raise ValueError("invalid contact measurement")
    return bool(5. < current < .10*total and 2.*current-previous <= 5.)
