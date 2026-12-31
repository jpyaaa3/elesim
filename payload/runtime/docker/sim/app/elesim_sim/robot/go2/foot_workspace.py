"""GO2 leg workspace checks in the URDF base frame (metres/radians)."""
from __future__ import annotations
import math

import numpy as np
from .locomotion.kinematics import HIP_OFFSET_BODY
from .locomotion.types import ALL_LEGS

_LENGTH = .213
_LATERAL = .0955


def foot_position_body(leg, angles):
    hip, thigh, calf = np.asarray(angles, dtype=float)
    side = 1. if leg in (0, 2) else -1.
    x = -_LENGTH * (np.sin(thigh) + np.sin(thigh + calf))
    z = -_LENGTH * (np.cos(thigh) + np.cos(thigh + calf))
    y = side * _LATERAL
    return HIP_OFFSET_BODY[ALL_LEGS[leg]] + np.array([
        x, np.cos(hip)*y - np.sin(hip)*z, np.sin(hip)*y + np.cos(hip)*z])


def foot_angles_body(leg, position):
    """Lower-leg, bent-knee IK branch; None means no geometric solution."""
    angles = _bent_knee_angles(leg, position)
    return None if angles is None else np.array(angles)


def _bent_knee_angles(leg, position):
    # Reach tests consume the three scalars directly, including each step
    # of the bounded ground search. Retain the same NumPy trigonometry.
    x, y, z = np.asarray(position, dtype=float) - HIP_OFFSET_BODY[ALL_LEGS[leg]]
    lateral = _LATERAL if leg in (0, 2) else -_LATERAL
    radial2 = y*y + z*z - lateral*lateral
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)) or radial2 <= 0:
        return None
    down = -np.sqrt(radial2)
    cosine = (x*x + down*down - 2*_LENGTH**2) / (2*_LENGTH**2)
    if abs(cosine) > 1 + 1e-10:
        return None
    calf = -np.arccos(-1. if cosine < -1. else 1. if cosine > 1. else cosine)
    hip = (np.arctan2(z, y) - np.arctan2(down, lateral) + np.pi) % (2*np.pi) - np.pi
    thigh = np.arctan2(-x, -down) - np.arctan2(np.sin(calf), 1 + np.cos(calf))
    return hip, thigh, calf


def stance_preserving_pose(current,nominal,base_rotation,lower,upper,*,support=None):
    """Reach nominal height and level attitude with planted feet unchanged in XY.

    Only joint references change. No root pose, contact, gains or limits are
    edited. The existing bent-knee IK branch must satisfy the supplied limits.
    """
    current=np.asarray(current,float);nominal=np.asarray(nominal,float)
    rotation=np.asarray(base_rotation,float);lower=np.asarray(lower,float);upper=np.asarray(upper,float)
    if (current.shape!=(12,) or nominal.shape!=(12,) or rotation.shape!=(3,3)
            or lower.shape!=(4,3) or upper.shape!=(4,3)
            or not all(np.isfinite(a).all() for a in (current,nominal,rotation,lower,upper))
            or np.any(lower>=upper) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-7)):
        raise ValueError('ready pose needs finite leg poses, rotation and joint bounds')
    feet=np.array([foot_position_body(i,q) for i,q in enumerate(current.reshape(4,3))])
    reference=np.array([foot_position_body(i,q) for i,q in enumerate(nominal.reshape(4,3))])
    yaw=np.arctan2(rotation[1,0],rotation[0,0])
    cosine,sine=np.cos(yaw),np.sin(yaw)
    level=np.array([[cosine,-sine,0.],[sine,cosine,0.],[0.,0.,1.]])
    world_feet=feet@rotation.T
    if support is not None:
        support = np.asarray(support, dtype=bool)
        if support.shape != (4,) or support.sum() < 3:
            raise ValueError('leveling requires at least three supporting feet')
        # During a quiet tripod stop the raised foot must reach the observed
        # support surface. Preserving its airborne height perpetuates the tilt.
        world_feet[~support, 2] = np.median(world_feet[support, 2])
    reference_world=reference@level.T
    drop=float(np.median(reference_world[:,2]-world_feet[:,2]))
    targets=(world_feet+np.array([0.,0.,drop]))@level
    result=[]
    for i,point in enumerate(targets):
        q=foot_angles_body(i,point)
        if q is None or np.any(q<lower[i]) or np.any(q>upper[i]):
            raise ValueError('stance-preserving ready pose exceeds leg workspace')
        result.extend(q)
    return np.array(result)


def reachable(leg, target_world, base_position, base_rotation, lower, upper):
    q = _bent_knee_angles(leg, np.asarray(base_rotation).T @ (target_world-base_position))
    if q is None:
        return False
    if (isinstance(lower, np.ndarray) and isinstance(upper, np.ndarray)
            and lower.shape == upper.shape == (3,) and lower.dtype == upper.dtype == np.float64):
        return bool(lower[0] <= q[0] <= upper[0] and lower[1] <= q[1] <= upper[1]
                    and lower[2] <= q[2] <= upper[2])
    angles = np.asarray(q)
    return bool(np.all(angles >= lower) and np.all(angles <= upper))


def project_ground_target(leg, target_world, base_position, base_rotation, lower, upper):
    """Return target and feasibility, preserving the requested ground height."""
    target = np.asarray(target_world, dtype=float).copy()
    base_position = np.asarray(base_position, dtype=float)
    base_rotation = np.asarray(base_rotation, dtype=float)
    if reachable(leg, target, base_position, base_rotation, lower, upper):
        return target, True
    # Pull an overextended target toward the nominal footprint, on the same
    # horizontal surface. Never manufacture a successful airborne landing.
    neutral = foot_position_body(leg, [.1 if leg in (0, 2) else -.1, .9, -1.8])
    anchor = base_position + base_rotation @ neutral
    anchor[2] = target[2]
    previous = 0.
    for fraction in np.linspace(1/24, 1., 24):
        point = target + fraction * (anchor-target)
        if reachable(leg, point, base_position, base_rotation, lower, upper):
            low, high = previous, fraction
            for _ in range(16):
                middle = (low+high)/2
                if reachable(leg, target+middle*(anchor-target), base_position, base_rotation, lower, upper):
                    high = middle
                else:
                    low = middle
            return target+high*(anchor-target), True
        previous = fraction
    # This bounded search is not a complete workspace solver. The body may
    # be too high/tilted, or another ground location may require a new step.
    return target, False
