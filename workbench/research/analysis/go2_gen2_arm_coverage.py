"""Physical arm coverage from post-step, pre-restoration samples. No promotion authority."""
import numpy as np


AXES = ("linear_mm", "roll_deg", "proximal_deg", "distal_deg")
LIMITS = ((-130., 0.), (-90., 90.), (-180., 180.), (-180., 180.))


def _total(q):
    return np.column_stack((q[:, 0]*1000, np.rad2deg(q[:, 1]),
                            np.rad2deg(q[:, 2:7].sum(axis=1)),
                            np.rad2deg(q[:, 7:].sum(axis=1))))


def _bins(q, lo, hi):
    # Never clip an overshoot into an outer bin.
    edges = np.linspace(lo, hi, 9)
    valid = (lo <= q) & (q <= hi)
    return np.where(valid, np.searchsorted(edges[1:-1], q, side="right"), -1)


def _first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def _visits(q, index, lo, hi):
    valid = index >= 0
    return dict(minimum=float(q.min()), maximum=float(q.max()),
                overshoot_ticks=int((~valid).sum()),
                bins=[_first(index == j) for j in range(8)],
                endpoints=[_first(valid & (abs(q-end) <= 2.)) for end in (lo, hi)])


def coverage(z):
    """Report the first physical tick for each visit, even for a failed trial.

    Keep off-axis drift visible. A stationary target near a bin edge can produce
    samples on both sides, so include a synchronized target and feedback count.
    """
    target, measured = np.asarray(z["arm_target"]), np.asarray(z["arm_measured"])
    n = len(z["write"])
    rows = z["rows"]
    if (not n or target.shape != (n, 4) or measured.shape != (n, 12)
            or rows.shape != (n+1, 59) or not np.array_equal(rows[:, 0], np.arange(n+1))
            or not np.isfinite(target).all() or not np.isfinite(measured).all()):
        raise ValueError("missing arm samples or clock")
    request = np.repeat(target, [1, 1, 5, 5], axis=1)
    ok = bool(np.all(abs(request-measured) <= np.array([.001]+[.015]*11))
              and not np.size(z["domain_contacts"]))
    if ok != bool(z["arm_tracking_ok"]):
        raise ValueError("inconsistent arm tracking")
    axes = {}
    for axis, (lo, hi), u, y in zip(AXES, LIMITS, _total(request).T, _total(measured).T):
        command, feedback = _bins(u, lo, hi), _bins(y, lo, hi)
        planned = _visits(u, command, lo, hi)
        observed = _visits(y, feedback, lo, hi)
        simultaneous = [_first((command == j) & (feedback == j)) for j in range(8)]
        axes[axis] = dict(target=planned, measured=observed, same_bin=simultaneous,
                          target_span=float(np.ptp(u)), measured_span=float(np.ptp(y)))
    return dict(axes=axes, ticks=n, tracking_ok=ok, fault=str(z["fault"]), promote=False)


def concurrent(z, release):
    """Count signed motor motion and simultaneous following, before and after release.

    The controller restores joints between steps. Feedback differences here
    describe consecutive post-step positions, not instantaneous joint speeds.
    """
    record = coverage(z)
    if type(release) is not int or not 1 < release < record["ticks"]:
        raise ValueError("invalid release")
    rows = z["rows"]
    if not rows[release-1, 56:].any() or rows[release:, 56:].any():
        raise ValueError("release clock and actual command disagree")
    target = _total(np.repeat(z["arm_target"], [1, 1, 5, 5], axis=1))
    measured = _total(z["arm_measured"])
    demand = np.diff(target, axis=0)
    following = demand*np.diff(measured, axis=0) > 0
    active = demand != 0
    ticks = np.arange(1, len(rows)-1)
    for name, mask in (("drive", ticks < release), ("braking_tail", ticks >= release)):
        all_active = mask & active.all(axis=1)
        together = mask & following.all(axis=1)
        record[name] = dict(command_ticks=active[mask].sum(axis=0).tolist(),
                            following_ticks=following[mask].sum(axis=0).tolist(),
                            all_commanded=int(all_active.sum()),
                            all_following=int(together.sum()),
                            first=_first(np.r_[False, together]),
                            last=int(ticks[together][-1]) if together.any() else None)
    return record
