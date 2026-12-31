"""Offline candidate for keeping CTS active during a short forward capture."""
import numpy as np


def margins(feet, pos, velocity):
    """Signed distances behind the forefoot line using the trunk as COM proxy."""
    edge = feet[0, :2] - feet[1, :2]
    width = np.linalg.norm(edge)
    if width <= .05:
        return None
    normal = np.array([edge[1], -edge[0]]) / width
    span = (feet[0, :2] - feet[2:, :2]) @ normal
    height = pos[2] - np.median(feet[:, 2])
    if span.min() <= .05 or height <= .1:
        return None
    gap = (feet[0, :2] - pos[:2]) @ normal
    speed = velocity[:2] @ normal
    capture = gap - speed * np.sqrt(height / 9.81)
    # Reserve 10% hind support, 10 mm center offset and half a swing of travel.
    reserve = capture - .10*span.mean() - .010 - .060*max(speed, 0.)
    return np.array([gap, capture, reserve])


def short_front(feet, pos, velocity, yaw, loads):
    """Require support and current forward travel before retaining zero-command CTS."""
    if min(loads[:2]) <= 5. or velocity[:2] @ [np.cos(yaw), np.sin(yaw)] <= .10:
        return False
    value = margins(feet, pos, velocity)
    if value is None:
        return False
    # Before the first transfer, allow one 120 ms rear placement for the
    # residual motion. A zero velocity command continues throughout.
    return bool(value[2] < .12 * np.linalg.norm(velocity[:2]))
