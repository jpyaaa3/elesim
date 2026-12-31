"""Stage-four unloaded arm path candidates. Geometry only, no motor authority."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..experiments.go2_compound_domains import HOME, TRACKING
from ..experiments.go2_gen2_arm import diagnose
from ..experiments.go2_gen2_grip_sweep import SPEED, ACCEL

# Linear mm, roll degrees, and total angles across each group of five joints.
WAYPOINTS = ((-65, 0, -105, 110), (-129, 0, -179, 179), (-55, 0, -95, 100),
             (-1, 0, 0, 0), (-1, -89, 0, 0), (-1, 89, 0, 0), (-1, 89, 173, -179))


def joints(mm, roll, near, far):
    q = np.array([mm/1000, *np.deg2rad([roll, near/5, far/5])])
    if (not np.isfinite(q).all() or not -.13 <= q[0] <= 0
            or np.any(abs(q[1:]) > np.deg2rad([90., 36., 36.]))):
        raise ValueError("outside arm range")
    return q


def segment(a, b):
    delta = b-a
    span = abs(delta)
    if not span.any():
        raise ValueError("stationary segment")
    speed_time = 1.875*span/SPEED/.8
    accel_time = np.sqrt(10*span/np.sqrt(3)/ACCEL)
    ticks = int(np.ceil(100*np.maximum(speed_time, accel_time).max()))
    t = np.arange(ticks+1, dtype=np.int64)
    f = t**3*(10*ticks**2-15*ticks*t+6*t**2)/ticks**5
    path = a + f[:, None]*delta
    path[-1] = b
    speed = np.diff(np.vstack([a, path, b]), axis=0)*100
    fraction = abs(speed).max(axis=0)/SPEED
    if ((fraction[span > 0] < .20).any() or (fraction > .80).any()
            or (abs(np.diff(speed, axis=0))*100 > ACCEL).any()):
        raise ValueError("stage-four rate or acceleration")
    return path, fraction


def segments():
    points = [np.array(HOME)] + [joints(*x) for x in WAYPOINTS]
    return [segment(a, b) for a, b in zip(points[:-1], points[1:], strict=True)]


def excursion():
    legs = segments()
    outward = np.vstack([HOME, *(q[1:] for q, _ in legs)])
    return np.vstack([outward, outward[-2::-1]])


def excluded_band(guard, lower_deg=178., *, budget=8192):
    """Bound housing–node4 margin over the entire roll and high proximal bend box.

    For rejection the *upper* bound must be nonpositive. Interior samples
    alone cannot exclude a narrow safe pocket. Use the same uncertainty box
    as the segment guard. This says nothing about bare physical contact.
    """
    idx = guard.pairs.index(("housing", "node4"))
    lips = guard.pair_lipschitz[idx]
    if (not 0 < lower_deg < 180 or lips[0] or lips[3] or not np.isfinite(lips).all()
            or (lips < 0).any() or not np.array_equal(guard.uncertainty, TRACKING)):
        raise ValueError("unverified pair bounds")
    lo, hi = guard.bounds.T.copy()
    lo[2] = np.deg2rad(lower_deg/5)
    if lo[2] >= hi[2]:
        raise ValueError("empty range")
    pending = [(lo, hi)]
    checks = boxes = 0
    upper = -np.inf
    while pending:
        if checks >= budget:
            return dict(excluded=False, reason="budget", checks=checks)
        a, b = pending.pop()
        center = (a+b)/2
        gap = float(guard.pair_clearances(center)[idx]-guard.required_gap[idx])
        checks += 1
        if not np.isfinite(gap):
            raise ValueError("invalid clearance")
        if gap > 0:
            return dict(excluded=False, reason="pair_margin_positive", checks=checks,
                        sample=center.tolist())
        radius = lips*(b-a)/2
        bound = gap + radius.sum()
        if bound < -1.e-10:
            upper = max(upper, bound)
            boxes += 1
            continue
        axis = int(radius.argmax())
        left, right = b.copy(), a.copy()
        left[axis] = right[axis] = center[axis]
        pending.extend([(a, left), (right, b)])
    return dict(excluded=True, lower_deg=lower_deg, checks=checks, boxes=boxes,
                upper_margin_mm=float(1000*upper), lipschitz=lips.tolist(),
                bounds=guard.bounds.tolist(), uncertainty=list(TRACKING))


def inspect_range():
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    from .go2_gen2_development import settings

    limits = settings()
    if not np.allclose(limits, (SPEED, ACCEL), atol=1.e-14, rtol=0):
        raise ValueError("changed servo bounds")
    plan = Path("payload/data/models/planning/zed-mini")
    guard = ArmSelfCollision(plan, joint_uncertainty=TRACKING)
    checks = []
    for q, fraction in segments():
        pair = np.vstack([q, q[-2::-1]])
        item = diagnose(len(q)-1, paths_in={"leg": pair})["paths"]["leg"]
        passed = (all(item[k]["accepted"] for k in ("legacy_segment", "sim_samples", "pilot_tickwise"))
                  and min(item["body_floor_min_mm"]) > 20.)
        checks.append(dict(passed=passed, ticks=len(q)-1, fraction=fraction.tolist(), geometry=item))
    path = excursion()
    return dict(segments=checks, ticks=len(path)-1, waypoints=WAYPOINTS,
                path_sha256=sha256(path.astype("<f8").tobytes()).hexdigest(),
                exclusion=excluded_band(guard), geometry_ok=all(c["passed"] for c in checks),
                dynamic_verified=False, promote=False)
