"""Localize loaded-foot drift against brake events in an already scored trace.

All offsets are physical ticks since the release observation. The command at
tick k acts on rows[k] and its response appears in rows[k+1]. This diagnostic
does not alter any motion score or turn regression scenes into fresh trials.
"""
import math

import numpy as np

from .go2_robust_acceptance_registry import require


def peak(z, score):
    """Locate the stance excursion used in the original brake score."""
    rows, phases = z["rows"], z["robust_phase"]
    n = score["release"]
    require(rows.ndim == 2 and rows.shape[1] >= 56 and 0 < n < len(rows)-1
            and phases.shape == (len(rows)-1,) and np.isfinite(rows[:, 10:14]).all()
            and np.isfinite(rows[:, 44:56]).all()
            and np.array_equal(rows[:, 0], np.arange(len(rows))), "invalid drift timeline")
    x = rows[n:]
    settling = np.flatnonzero(phases[n:] == "settle")
    best = None
    for j, leg in enumerate(("FL", "FR", "RL", "RR")):
        force = x[:, 10+j]
        xy = x[:, 44+3*j:46+3*j]
        changes = np.flatnonzero(np.diff(np.r_[False, force > 5., False]))
        for start, stop in changes.reshape(-1, 2):
            delta = 1000.*(xy[start:stop]-xy[start])
            distances = np.linalg.norm(delta, axis=1)
            i = int(np.argmax(distances))
            if best is not None and distances[i] <= best["mm"]:
                continue
            k = int(start+i)
            best = dict(mm=float(distances[i]), leg=leg, begin=int(start), peak=k, end=int(stop-1),
                        min_N=float(force[start:k+1].min()), load_N=float(force[k]),
                        phase=str(phases[n+k-1]), displacement_mm=delta[i].tolist())
    require(best is not None, "no loaded stance")
    require(math.isclose(best["mm"], score["brake_slip_mm"], abs_tol=1.e-6, rel_tol=0.),
            "different stance excursion")
    return dict(best, settle=int(settling[0]) if settling.size else None,
                offset=int(z["release_offset"]), release=n, sha=score["sha256"], passed=score["passed"])


def paired(left, right, before, after):
    """Reject divergent motion before the paired brake command."""
    for field in ("initial_hash", "environment_hash", "command_hash", "release"):
        require(before[field] == after[field], "different brake input")
    n = before["release"]
    require(np.array_equal(left["rows"][:n+1], right["rows"][:n+1])
            and np.array_equal(left["write"][:n], right["write"][:n]), "different release state")
    a, b = peak(left, before), peak(right, after)
    return dict(before=a, after=b, delta=b["mm"]-a["mm"])
