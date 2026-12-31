"""Diagnostic distances behind the leading support edge at brake handover."""
import numpy as np

from ..experiments.go2_gen2_brake_support import stance_offset


def forefoot_handoff(rows, fore):
    """Decompose forward reach from release through the first position write.

    Supply the inclusive 100 Hz interval for a turning stop. Project every
    displacement on the handoff heading to exclude changes of coordinates.
    Toe travel after contact includes rolling, so it is not a slip metric.
    """
    r = np.asarray(rows, dtype=float)
    if (fore not in (0, 1) or r.ndim != 2 or r.shape[1] != 59 or len(r) < 25
            or not np.isfinite(r).all() or not np.all(np.diff(r[:, 0]) == 1)
            or r[:, 56:59].any()):
        raise ValueError("expected a continuous zero-command stop interval")
    loaded = r[:, 10:14] > 5.
    if loaded[0, fore] or not loaded[-1, fore] or loaded[-1].sum() < 3:
        raise ValueError("expected a swinging forefoot and supported handoff")
    touchdown = int(np.flatnonzero(loaded[:, fore])[0])
    yaw = np.deg2rad(r[-1, 6])
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    body = (r[:, 1:3]-r[0, 1:3]) @ axis
    i = 44+3*fore
    toe = (r[:, i:i+2]-r[0, 1:3]) @ axis
    return dict(
        contact_tick=touchdown, entry_tick=len(r)-1,
        initial_reach_mm=1000*float(toe[0]),
        landing_mm=1000*float(toe[touchdown]),
        toe_after_contact_mm=1000*float(toe[-1]-toe[touchdown]),
        body_ramp_mm=1000*float(body[24]),
        body_wait_mm=1000*float(body[-1]-body[24]),
        reach_mm=1000*float(toe[-1]-body[-1]),
        rear_unloaded_ticks=int((~loaded[24:-1, 2:].any(axis=1)).sum()),
        contact_interruptions=int(np.count_nonzero(loaded[:-1, fore] & ~loaded[1:, fore])),
    )


def front_margin(sample, warm, center):
    """Use the pre-walk pressure offset as a proxy, not a measured moving COM.

    The inverted pendulum extrapolation assumes constant height. Positive
    distances are on the hind side of the line through the two forefeet.
    This checks only the leading edge, not the entire support polygon.
    """
    offset = stance_offset(warm)
    if offset is None or np.min(sample.loads[0, :2]) <= 5.:
        return None
    yaw = sample.rpy[0, 2]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    feet = sample.feet[0, :2]
    across = feet[0, :2] - feet[1, :2]
    normal = np.array([across[1], -across[0]])
    height = sample.pos[0, 2] - feet[:, 2].mean()
    if normal @ forward <= 0. or height <= 0.:
        return None
    normal /= np.linalg.norm(normal)
    shift = offset[0]*forward + offset[1]*np.array([-forward[1], forward[0]])
    to_edge = feet[0, :2] - shift - sample.pos[0, :2]
    advance = center[:2] - sample.pos[0, :2]
    drift = sample.world_velocity[0, :2]*np.sqrt(height/9.81)
    result = np.array([normal @ v for v in (to_edge, to_edge-advance, to_edge-drift)])
    if not np.isfinite(result).all():
        raise ValueError("nonfinite brake geometry")
    return dict(zip(("static", "planned", "extrapolated"), result.tolist()))
