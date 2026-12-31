"""Separate pre-release and deceleration residuals in matched public D2 records."""
import numpy as np


def compare(test, control, *, release, muted):
    """The first state that can change follows the first changed motor write."""
    if muted not in ("walk", "decel") or type(release) is not int or release < 4:
        raise ValueError("invalid intervention")
    horizon = release + 300
    decision = release + release%2
    states, writes = test["rows"], test["write"]
    n = len(writes)
    if (not 0 < n <= horizon or (n < horizon and not str(test["fault"]))
            or states.shape != (n+1, 59) or writes.shape != (n, 19)
            or control["rows"].shape != (horizon+1, 59) or control["write"].shape != (horizon, 19)
            or str(control["fault"]) or not np.array_equal(states[:, 0], np.arange(n+1))
            or not np.array_equal(states[:, 56:], control["rows"][:n+1, 56:])
            or not np.isfinite(states).all() or not np.isfinite(writes).all()
            or not np.all(writes[:, 0] == 1) or writes[:, 2:7].any()):
        raise ValueError("incomplete or unmatched D2 clock")
    ticks = np.arange(n)
    phase = test["robust_phase"]
    raw = test["robust_policy_raw"]
    t = test["robust_targets"]
    if (phase.shape != (n,) or raw.shape != (n, 12) or t.shape != (n, 50)
            or not np.array_equal(t[:, 0], ticks) or not np.isfinite(t).all()
            or not np.isfinite(raw).all() or not np.all(phase[:release] == "walk")
            or not np.all(phase[release:release+24] == "decel")):
        raise ValueError("unexpected brake phases")
    refresh = ticks - ticks%2
    expected = np.where((phase[refresh] == muted)[:, None], 0., raw[refresh])
    if (not np.array_equal(t[:, 2:14], expected)
            or not np.array_equal(t[:, 14:26], t[refresh, 14:26])):
        raise ValueError("incorrect phase intervention")
    delta = np.zeros(12)
    for k in range(0, n, 2):
        delta = np.clip(np.clip(expected[k], -.04, .04), delta-.01, delta+.01)
        if not np.array_equal(t[k, 14:26], delta):
            raise ValueError("different residual or slew limit")
    # With walking muted, control is the matched fully disabled run. With
    # deceleration muted, it is the original enabled run. Both must match
    # through the first even tick's pre-write state, including odd release.
    first = min(decision, n)
    if (not np.array_equal(states[:first+1], control["rows"][:first+1])
            or not np.array_equal(writes[:first], control["write"][:first])):
        raise ValueError("different pre-intervention history")
    def changed(a, b):
        at = np.flatnonzero(np.any(a != b[:len(a)], axis=1))
        return int(at[0])-release if len(at) else None
    write = changed(writes, control["write"])
    response = changed(states, control["rows"])
    if response is not None and (write is None or response <= write):
        raise ValueError("response predates applied intervention")
    return dict(first_write=write, first_state=response, release=release, muted=muted,
                refresh=decision-release, fault=str(test["fault"]), ticks=n, promote=False)
