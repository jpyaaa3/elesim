import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_release_attribution import compare


def records(n, muted):
    length = n+300
    t = np.zeros((length, 50))
    t[:, 0] = np.arange(length)
    rows = np.zeros((length+1, 59))
    rows[:, 0] = np.arange(length+1)
    rows[:n, 56] = -.8
    w = np.zeros((length, 19))
    w[:, 0] = 1.
    phases = np.repeat(["walk", "decel", "landing"], [n, 24, 276])
    raw = np.full((length, 12), .006)
    raw[phases == "landing"] = 0.
    for k in range(0, length, 2):
        if phases[k] != muted:
            t[k:k+2, 2:26] = .006 if phases[k] != "landing" else 0.
    test = dict(robust_targets=t, robust_phase=phases, robust_policy_raw=raw,
                write=w, rows=rows, fault="")
    ref = dict(write=w.copy(), rows=rows.copy(), fault="")
    first = n+n%2
    ref["write"][first, 9] = .02
    ref["rows"][first+1, 10] = 50
    return test, ref


@pytest.mark.parametrize("n", (384, 385))
@pytest.mark.parametrize("muted", ("walk", "decel"))
def test_release_clock(n, muted):
    a, b = records(n, muted)
    result = compare(a, b, release=n, muted=muted)
    assert (result["first_write"], result["first_state"]) == (n%2, n%2+1)
    b["rows"][n, 10] = 1
    with pytest.raises(ValueError, match="pre-intervention"):
        compare(a, b, release=n, muted=muted)


def test_do_not_reset_held_walk_on_odd_release():
    a, b = records(385, "decel")
    a["robust_targets"][385, 2:26] = 0.
    with pytest.raises(ValueError, match="phase intervention"):
        compare(a, b, release=385, muted="decel")
