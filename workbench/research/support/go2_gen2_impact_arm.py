"""Stage-four training sweeps. A motion request alone never earns physical credit."""
from random import Random

import numpy as np

from ..experiments.go2_gen2_grip_sweep import SPEED, ACCEL
from .go2_gen2_second_screen import sweep


def arm_path(draw, slot, epoch, seed_index):
    """Two single, two coupled and four full sweeps per eight training draws."""
    if draw.group != "arm" or not 0 <= slot < 8 or seed_index not in (0, 1):
        raise ValueError("invalid arm slot")
    rng = Random(draw.arm_seed)
    active = ((2*(epoch+seed_index)+slot) % 4,) if slot < 2 else (
        (0, 2, 3) if slot == 2 else (1, 2) if slot == 3 else (0, 1, 2, 3))
    # A single large roll at Home intersects the housing. Three short
    # cycles keep the midpoint at the certified extreme and span release.
    if active == (1,):
        limit = (draw.release+199)//6
        half = min(93, limit)
        angle = rng.uniform(15.62, 15.68) if half == 92 else rng.uniform(15.85, 15.97)
        one = sweep(half, 0, rng.choice((-1, 1))*angle, 0, 0)
        return np.concatenate([one, one[1:], one[1:]])
    # Keep moving through release and end before the Stand scoring window.
    half = draw.release//2 + rng.randint(31, 50)
    seconds = half*.01
    # Quintic extrema are 15/8 and 10/sqrt(3). Angles here are per node.
    upper = np.minimum.reduce([np.array([.119, 1.54, .36, .36]),
                               .79*seconds*np.array(SPEED)/1.875,
                               .98*seconds**2*np.array(ACCEL)*np.sqrt(3)/10])
    lower = .21*seconds*np.array(SPEED)/1.875
    if np.any(upper <= lower):
        raise ValueError("infeasible sweep")
    span = np.zeros(4)
    for i in active:
        span[i] = rng.uniform(max(lower[i], .74*upper[i]), upper[i])
    span[1] *= rng.choice((-1, 1))
    span[3] *= -1
    return sweep(half, span[0]*1000, *np.rad2deg(span[1:]*[1, 5, 5]))


def impact_start(q, width):
    """Maximize the mean normalized speed of the slowest active axis."""
    v = abs(np.diff(q, axis=0))*100/SPEED
    active = np.ptp(q, axis=0) > 0
    # Require simultaneous motion of all intended axes, prior to braking.
    speed = v[:len(q)//2, active].min(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(speed, width).mean(axis=1)
    k = int(np.argmax(windows))
    if windows[k] < .2:
        raise ValueError("no active impact window")
    return k+1


def registrations(seed, epoch):
    """Preflight the exact tickwise commands on the installed geometry."""
    from .go2_gen2_development import certify_arm, diagnose, settings
    from .go2_gen2_impact_schedule import practice, SEEDS

    speed, accel = settings()
    if not np.allclose(speed, SPEED, atol=1.e-10, rtol=0.) or not np.allclose(accel, ACCEL, atol=1.e-10, rtol=0.):
        raise ValueError("changed servo limits")
    draws = [d for d in practice(seed, epoch) if d.group == "arm"]
    cert = certify_arm()
    result = {}
    for i, d in enumerate(draws):
        q = arm_path(d, i, epoch, SEEDS.index(seed))
        half = len(q)//2
        proof = diagnose(half, paths_in={d.key:q})["paths"][d.key]
        if (not all(proof[k]["accepted"] is True for k in ("sim_samples", "legacy_segment", "pilot_tickwise"))
                or min(proof["body_floor_min_mm"]) <= 20):
            raise ValueError(("unverified arm sweep", d.key, proof))
        probe = dict(proof, q=q.tolist(), half_ticks=half, arm="sweep", point=None,
                     pulse_tick=None, trace_substeps=False)
        result[d.point_seed] = dict(gen2_probe=probe, arm_certificate=cert)
    return result
