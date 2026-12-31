"""Diagnostic horizontal reaction for delayed final forefoot transfer."""
import numpy as np


def inward_reaction(brake, s):
    """Foot-on-ground request, before the existing traction and torque caps."""
    if (brake.phase != "transfer" or brake.leg is not None or len(brake.done) != 3
            or 2 not in brake.done or 3 not in brake.done):
        return np.zeros(2)
    support = np.asarray(brake.done)
    if np.min(s.loads[0, support]) <= 5.:
        return np.zeros(2)
    feet = s.feet[0, support]
    xy = feet[:, :2]
    edges = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(edges, axis=1)
    normal = np.column_stack((-edges[:, 1], edges[:, 0]))
    area = normal[0] @ (xy[2]-xy[0])
    if lengths.min() < .001 or abs(area) < 1.e-5:
        return np.zeros(2)
    normal *= np.sign(area) / lengths[:, None]
    yaw = brake.attitude[2]
    center = s.pos[0, :2] + .010*np.array([np.cos(yaw), np.sin(yaw)])
    future = center + .005*brake.front_ticks*s.world_velocity[0, :2]
    margin = np.sum(normal*(future-xy), axis=1) + .25*(s.pos[0, 2]-feet[:, 2].mean())
    worst = np.argmin(margin)
    # 20 kg over a 0.10 s correction horizon. Zero as soon as the measured
    # projection is inside. Only the unmodified support test permits a lift.
    strength = np.clip(-4000.*margin[worst], 0., 5.)
    return -strength*normal[worst]
