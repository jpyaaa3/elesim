"""Compare requested placements with actual force loss during a recorded stop."""
import numpy as np

from .go2_gen2_surface_load_trace import FEET, _intervals
from .go2_robust_acceptance_registry import require


def front_reach(rows, release):
    """Track the same retracted front foot through the 240 ms braking ramp."""
    require(rows.ndim == 2 and rows.shape[1] == 59 and type(release) is int
            and 0 <= release < len(rows), "invalid release for front reach")
    segment = rows[release:release+25]
    require(np.array_equal(segment[:, 0], np.arange(release, release+len(segment)))
            and np.isfinite(segment[:, [1, 2, 6, 10, 11, 44, 45, 47, 48]]).all(),
            "missing front reach samples")
    yaw = np.deg2rad(segment[:, 6])
    forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
    feet = segment[:, 44:50].reshape(-1, 2, 3)[:, :, :2]
    reach = np.einsum("ijk,ik->ij", feet-segment[:, None, 1:3], forward)
    leg = int(np.argmin(reach[0]))
    loaded = segment[:, 10+leg] > 5.
    edges = np.flatnonzero(~loaded[:-1] & loaded[1:])+1
    first = int(edges[0]) if len(edges) else None
    return dict(foot=FEET[leg], release_mm=float(1000*reach[0, leg]),
                first_ms=None if first is None else 10*first,
                first_reach_mm=None if first is None else float(1000*reach[first, leg]),
                reach240_mm=float(1000*reach[24, leg]) if len(segment) == 25 else None)


def _touchdown(window, leg):
    """Measure a new bearing edge after unloading, before the next lift request."""
    force = window[:, 10+leg]
    edges = np.flatnonzero((force[:-1] <= 5.) & (force[1:] > 5.))
    if not len(edges):
        return None
    i = int(edges[0])+1
    height = window[:, 46+3*leg]
    hits = force[i:i+5]
    return dict(ms=10*i, approach_mps=float(100*(height[i]-height[i-1])),
                peak_N=float(max(hits)), samples=len(hits),
                lost_again=bool(np.any(hits <= 5.)))


def placements(rows, stages, release):
    """Inspect state at the command edge and measured response up to the next edge.

    A scheduled placement may start with the foot already unloaded. Its onset
    is not itself evidence that a foot left the floor. Only observed samples
    contribute, including the last observed state of an interrupted run.
    """
    n = len(rows)-1
    require(rows.shape == (n+1, 59) and stages.shape == (n+1,)
            and np.array_equal(rows[:, 0], np.arange(n+1))
            and np.isfinite(rows[:, 4:6]).all() and np.isfinite(rows[:, 10:14]).all()
            and np.isfinite(rows[:, 44:56]).all()
            and type(release) is int and 0 <= release < n, "invalid placement evidence")
    schedule = [k for k in range(release, n) if stages[k].startswith("place_")
                and (k == release or stages[k] != stages[k-1])]
    result = []
    for k, end in zip(schedule, schedule[1:]+[n]):
        foot = stages[k][6:]
        require(foot in FEET, "unknown placement foot")
        leg = FEET.index(foot)
        support = leg ^ 1
        loads = rows[k, 10:14]
        after = rows[k+1:end+1]
        unloaded = np.flatnonzero(after[:, 10+leg] <= 5.)
        loss = 0 if loads[leg] <= 5 else (int(unloaded[0])+1 if len(unloaded) else None)
        result.append(dict(foot=foot, request_ms=10*(k-release), opposite=FEET[support],
                           opposite_N=float(loads[support]), load_N=float(loads[leg]),
                           first_weak_ms=None if loss is None else 10*loss,
                           touchdown=_touchdown(rows[k:end+1], leg),
                           observed_ms=10*(end-k),
                           rear_gap=_intervals(np.all(after[:, 12:14] <= 5., axis=1)),
                           roll_deg=float(rows[k, 4]), pitch_deg=float(rows[k, 5])))
    return result
