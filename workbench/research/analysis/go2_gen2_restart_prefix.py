"""Necessary preconditions for re-entry, evaluated on public stop prefixes.

This diagnostic has no access to a future restart state. A ready prefix
alone cannot establish that the new command reached the motors.
"""
import numpy as np


def restart_prefix(rows, write, phases, release, *, waits=(30, 40, 50)):
    """Inspect the state just before a fresh request on a 100 Hz clock."""
    steps = len(write)
    if (type(release) is not int or not 0 < release < steps or
            rows.shape != (steps+1, 59) or write.shape != (steps, 19)
            or phases.shape != (steps,) or not waits or len(set(waits)) != len(waits)
            or any(type(t) is not int or not 30 <= t <= 50 for t in waits)
            or not np.isfinite(rows).all() or not np.isfinite(write).all()
            or not np.array_equal(rows[:, 0], np.arange(steps+1))
            or not np.isin(rows[:, 9], [0., 1.]).all()
            or not np.all(write[:, 0] == 1) or not np.isin(write[:, 1], [0., 1.]).all()
            or not rows[release-1, 56:59].any() or rows[release:, 56:59].any()):
        raise ValueError("invalid D2 stop history")
    ready = rows[release+1:, 9].astype(bool)
    confirmed = None
    revoked = None
    streak = 0
    result = {}
    for age, flag in enumerate(ready, 1):
        streak = streak+1 if flag else 0
        if streak == 5 and confirmed is None:
            confirmed = age
        if confirmed is not None and not flag and revoked is None:
            revoked = age
        if age not in waits:
            continue
        # The current observation has arrived. Only the previous motor
        # write and phase can be known before dispatch of this request.
        prev = release+age-1
        held = phases[prev] == "hold" and write[prev, 1] == 1
        result[age] = dict(previous_phase=str(phases[prev]), confirmed=confirmed,
                           revoked=revoked, ready_ticks=streak, even=(prev+1)%2 == 0,
                           hold=bool(held), eligible=bool(held and streak >= 5 and revoked is None))
    if len(result) != len(waits):
        raise ValueError("incomplete D2 stop prefix")
    return result
