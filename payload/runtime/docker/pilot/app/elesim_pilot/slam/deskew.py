"""Constant-twist compensation of individual LiDAR returns in sensor axes."""
from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import inverse, transform
from .timing import _time, interval_roundoff


_MAX_POINTS = 500_000  # Same input budget as the Pilot ICP frontend.
_BLOCK = 8192


def _rigid(value):
    matrix = np.asarray(value)
    if matrix.shape != (4, 4) or matrix.dtype.kind not in "iuf":
        raise ValueError("expected a numeric 4x4 transform")
    matrix = matrix.astype(float, copy=False)
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], rtol=0., atol=1e-7)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-6)
            or np.linalg.det(rotation) <= 0.):
        raise ValueError("expected a proper rigid transform")
    return matrix


def _sensor_twist(mount, delta):
    """Principal SE(3) log over one interval, expressed at the laser origin."""
    omega = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
    angle = np.linalg.norm(omega)
    # Translational log is J(omega)^-1 t, not the chord of a turn.
    if angle < .01:
        c = 1/12 + angle**2/720 + angle**4/30240
    else:
        c = (1 - .5*angle/np.tan(.5*angle))/angle**2
    t = delta[:3, 3]
    cross = np.cross(omega, t)
    v = t - .5*cross + c*np.cross(omega, cross)
    # Conjugating by T_BL moves the twist to the sensor axes and accounts
    # for translation of an off-axis scanner even during pure body rotation.
    inverse_rotation = mount[:3, :3].T
    return inverse_rotation @ omega, inverse_rotation @ (v + np.cross(omega, mount[:3, 3]))


def _apply(points, fraction, omega, velocity):
    """Apply the SE(3) exponential without allocating a matrix per return."""
    theta = np.linalg.norm(omega)
    if theta == 0.:
        origins = fraction[:, None]*velocity
        return points + origins, origins
    angle = fraction*theta
    # Rodrigues and the left Jacobian share these two coefficients. Evaluate
    # (1-cos(x)) via half angles, and (x-sin(x)) via its series near zero.
    b = .5 * (fraction * np.sinc(angle/(2*np.pi)))**2
    c = np.empty_like(fraction)
    small = abs(angle) < .01
    square = angle[small]**2
    c[small] = fraction[small]**3 * (1/6 - square/120 + square**2/5040)
    x = angle[~small]
    if len(x):
        c[~small] = (x-np.sin(x))/theta**3
    a = fraction * np.sinc(angle/np.pi)
    cross_v = np.cross(omega, velocity)
    origins = (fraction[:, None]*velocity + b[:, None]*cross_v
               + c[:, None]*np.cross(omega, cross_v))
    cross_p = np.cross(omega, points)
    rotated = points + a[:, None]*cross_p + b[:, None]*np.cross(omega, cross_p)
    return rotated + origins, origins


def _offset_limit(interval, stamps):
    # DDS point offsets round to float32. Subtracting two rounded Unix
    # timestamps can lose an additional ~238 ns even for a 40 ms sweep.
    # Only the measured interval inherits that error, never the 200 ms cap.
    slack = min(2e-8, interval*1e-6)
    if stamps is not None:
        lo, hi = map(_time, stamps)
        if hi - lo != interval:
            raise ValueError("inconsistent motion interval timestamps")
        interval += interval_roundoff(lo, hi)
    return min(interval, .2) + slack


def compensate(points, offsets_s, *, body_from_lidar, previous_from_current, interval_s,
               return_origins=False, interval_stamps=None):
    """Return an ordered float64 Nx3 cloud in L at the current scan reference.

    offsets_s are signed point times minus the current reference time, in
    seconds. previous_from_current = inv(T_MB_prev) @ T_MB_now over interval_s.
    For a static scene each point is moved by T_LB exp(a log(delta)) T_BL,
    a = offset / interval. Motion follows the shortest rotation at constant
    body twist. The caller supplies raw returns and a measured motion.
    Pass (start, stop) in interval_stamps when interval_s is their difference.
    With return_origins, also return the Nx3 instantaneous laser origins in
    the same reference frame for ray integration.
    """
    xyz, times = np.asarray(points), np.asarray(offsets_s)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not 1 <= len(xyz) <= _MAX_POINTS
            or xyz.dtype.kind not in "iuf" or times.shape != (len(xyz),)
            or times.dtype.kind not in "iuf"):
        raise ValueError("expected a bounded Nx3 cloud with one numeric offset per point")
    if isinstance(interval_s, bool) or not isinstance(interval_s, Real):
        raise ValueError("expected a positive motion interval")
    if not isinstance(return_origins, (bool, np.bool_)):
        raise ValueError("expected a boolean ray origin flag")
    try:
        interval = float(interval_s)
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError("expected a positive motion interval")
        support = min(interval, .2)
        limit = _offset_limit(interval, interval_stamps)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            twist = _sensor_twist(_rigid(body_from_lidar), _rigid(previous_from_current))
            corrected = np.empty(xyz.shape, dtype=float)
            origins = np.empty_like(corrected) if return_origins else None
            for start in range(0, len(xyz), _BLOCK):
                block = slice(start, start+_BLOCK)
                cloud = xyz[block].astype(float, copy=False)
                offsets = times[block].astype(float, copy=False)
                if (not np.isfinite(offsets).all() or not np.isfinite(cloud).all()
                        or np.max(abs(offsets)) > limit):
                    raise ValueError("nonfinite return or point time outside motion support")
                fraction = np.clip(offsets, -support, support)/interval
                corrected[block], starts = _apply(cloud, fraction, *twist)
                if origins is not None:
                    origins[block] = starts
                if not np.isfinite(corrected[block]).all() or not np.isfinite(starts).all():
                    raise ValueError("nonfinite compensated return")
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("invalid motion or return magnitude") from exc
    return (corrected, origins) if return_origins else corrected


def scan_offsets(frame):
    """Convert offsets relative to the laser clock to the node's time origin."""
    offsets = frame.point_time_s.astype(float, copy=False)
    if frame.lidar_stamp is None:
        return offsets
    return offsets + (frame.lidar_stamp - frame.stamp)


def map_rays(frame, mount, bodies, stamps, i):
    """Use the same optimized motion for map fusion and wrist visibility."""
    view = bodies[i] @ mount
    if frame.point_time_s is None:
        return transform(view, frame.lidar), view[:3, 3].copy()
    if len(bodies) < 2:
        raise ValueError("timed scan needs two verified poses to estimate motion")
    if frame.deskewed:
        raise ValueError("already compensated LiDAR timing")
    # Never infer a velocity from two independent tracking segments.
    first = not i or stamps[i] - stamps[i-1] > 1.
    j = i+1 if first else i
    if j >= len(stamps) or stamps[j] - stamps[j-1] > 1.:
        raise ValueError("timed scan without a local motion interval")
    dt = stamps[j] - stamps[j-1]
    interval_stamps = (stamps[j-1], stamps[j])
    delta = inverse(bodies[j-1]) @ bodies[j]
    offsets = scan_offsets(frame)
    forward = stamps[i+1] - stamps[i] if not first and i < len(bodies)-1 else None
    if (forward is not None and 0 < dt <= .2 and 0 < forward <= .2
            and .5 <= forward/dt <= 2
            and np.max(abs(offsets)) <= min(_offset_limit(dt, interval_stamps),
                                            _offset_limit(forward, (stamps[i], stamps[i+1])))):
        # Interpolate through the two adjacent increments. The quadratic
        # Lagrange weights give exactly the preceding pose at -dt, identity
        # at 0 and the next pose at +forward. Each exponential is a rigid
        # motion so the sensor lever arm and measured range stay intact.
        offsets = np.clip(offsets, -dt, forward)
        left = offsets * (forward - offsets) / (dt * (dt + forward))
        right = offsets * (dt + offsets) / (forward * (dt + forward))
        a = _sensor_twist(_rigid(mount), _rigid(delta))
        b = _sensor_twist(mount, _rigid(inverse(bodies[i]) @ bodies[i+1]))
        points = np.empty(frame.lidar.shape, float)
        origins = np.empty_like(points)
        for start in range(0, len(points), _BLOCK):
            block = slice(start, start+_BLOCK)
            xyz, eyes = _apply(frame.lidar[block], right[block], *b)
            points[block], _ = _apply(xyz, left[block], *a)
            origins[block], _ = _apply(eyes, left[block], *a)
    else:
        points, origins = compensate(
            frame.lidar, offsets, body_from_lidar=mount, previous_from_current=delta,
            interval_s=dt, interval_stamps=interval_stamps, return_origins=True,
        )
    return transform(view, points), transform(view, origins)
