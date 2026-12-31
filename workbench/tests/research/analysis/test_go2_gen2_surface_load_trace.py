"""The release sample itself does not count toward a completed Stand."""
import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_surface_load_trace import handoff, measure


def observed(n=300):
    rows = np.zeros((n+11, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 10:14] = 25.
    info = dict(release=10, ticks=n+10, criteria_version=2, profile="random",
                passed=n == 300, execution="finished" if n == 300 else "aborted",
                fault="" if n == 300 else "body_envelope")
    if n == 300:
        rows[-100:, 9] = 1
        info["final_hold"] = 100
    return rows, info


def test_force_clock_and_exact_final_second():
    rows, info = observed()
    rows[10:14, 12:14] = 5
    rows[20, 13] = 0
    rows[34:36, 12:14] = 0
    rows[-101, 12] = 0
    rows[-100, 12] = 7
    s = measure(rows, info)
    assert s["rear"] == dict(total_ms=50, longest_ms=30)
    assert s["rear_first_240ms"] == dict(total_ms=40, longest_ms=30)
    assert s["per_foot"]["RR"]["total_ms"] == 60
    assert s["final"]["minimum_N"]["RL"] == 7


@pytest.mark.parametrize("ticks", (0, 1, 22, 99, 299))
def test_keep_observed_failure_without_padding(ticks):
    rows, info = observed(ticks)
    rows[11:, 12:14] = 0
    s = measure(rows, info)
    assert s["final"] is None and s["observed"] == ticks and not s["passed"]
    assert s["rear"]["longest_ms"] == ticks*10
    with pytest.raises(ValueError):
        measure(rows, dict(info, final_hold=0))


@pytest.mark.parametrize("column,value", [(0, 9), (9, 0), (9, .01), (11, float("nan")), (13, 5)])
def test_invalid_pass(column, value):
    rows, info = observed()
    rows[-1, column] = value
    with pytest.raises(ValueError):
        measure(rows, info)


def test_release_and_placement_are_pre_write_states():
    r, _ = observed()
    w = np.zeros((len(r)-1, 19))
    w[:, 0] = 1
    w[60:, 1] = 1
    stages = np.where(np.arange(len(r)) < 30, "cts", "zero")
    r[30:35, 11] = 5
    r[32, 11] = 20
    r[30:33, 12:14] = 5
    r[39:46, 12:14] = 0
    r[39, [6, 15]] = [90, .75]
    t = handoff(r, w, stages, 60, 30)
    assert t["prior_rear"]["longest_ms"] == 10
    assert t["first_rear_loss"]["ms"] == 10
    assert t["first_front"]["ms"] == 20 and t["sustained_front"]["ms"] == 50
    assert t["longest_start"]["ms"] == 90
    assert t["longest_start"]["forward_mps"] == pytest.approx(.75)
    assert t["placement"]["ms"] == 300 and t["end_240ms"]["ms"] == 240
    partial = handoff(r[:40], w[:39], stages[:40], -1, 30)
    assert partial["placement"] is partial["end_240ms"] is None
    assert partial["longest_start"]["ms"] == 10
    with pytest.raises(ValueError):
        handoff(r, w, stages, 61, 30)
    with pytest.raises(ValueError):
        handoff(r, w, stages, 60, 31)
