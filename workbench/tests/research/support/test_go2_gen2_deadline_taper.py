"""Signed, sampled CTS release requests and the independent evidence reader."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_taper_pairs import audit_ramp
from workbench.research.support import go2_gen2_deadline_taper as taper


def evidence(release, direction, *, tilt=.14, strong=False, waiting=False):
    last = np.array([.85, 0., direction*.8])
    sample = SimpleNamespace(rpy=np.array([[.02, tilt, .3]]),
                             omega=np.array([[.15, .3, .02]]),
                             loads=np.array([[100., 80., 25., 65. if strong else 0.]]))
    brake = SimpleNamespace(ramp_factor=lambda j: max(0., 1.-max(j, 0)/24.)**4.5,
                            departing=(0,3) if waiting else None)
    t = taper.Taper(release)
    n = release+40
    for k in range(n):
        age = max(-1, k-release)
        u = last*brake.ramp_factor(age)
        if age < 0:
            u *= .9998
        t.apply(k, age, k % 2 == 0, brake, sample, last, u)
    log = np.asarray(t.rows)
    target = {"cts_taper": log, "trace": log[:, 7:10].copy(),
              "gen2_dispatch": log[:, [0,1,2,7,8,9]],
              "robust_phase": np.array(["walk"]*release + ["decel"]*40),
              "write": np.zeros((n,19)), "robust_feedback": np.zeros((n,52))}
    for start, src in ((3, sample.rpy), (9, sample.omega), (12, sample.loads)):
        target["robust_feedback"][:, start:start+src.shape[1]] = src
    return dict(n=release, scene="a"), dict(trace=log[:,4:7].copy()), target


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("release", [20, 21])
def test_sampled_area_jerk_and_absolute_clock(direction, release):
    case, ref, z = evidence(release, direction)
    taper.verify(case, z, ("taper-impact", {"a"}))
    log = z["cts_taper"]
    event = audit_ramp(ref, z, release)
    assert event["trigger"] == release+2-release % 2
    ramp = event["ramp"]
    assert ramp["area_verified"] and ramp["max_drop"][1][0] < ramp["max_drop"][0][0]
    prior, changed = ramp["entry_change"]
    if release % 2:
        # The first even tick already belongs to the new ramp.
        assert prior[0] < changed[0] < 0
    else:
        np.testing.assert_allclose(prior, changed)
    assert not (np.diff(abs(log[release:,7:]), axis=0) > 1.e-10).any()
    assert not log[release+24:,7:].any()
    assert np.array_equal(log[:release,4:7], log[:release,7:])


@pytest.mark.parametrize("params", [dict(tilt=.02), dict(strong=True), dict(waiting=True)])
def test_inactive_is_identical(params):
    case, ref, z = evidence(20, -1, **params)
    taper.verify(case, z, ("taper-m2", {"a"}))
    assert audit_ramp(ref, z, 20)["trigger"] is None
    assert np.array_equal(z["trace"], ref["trace"])


@pytest.mark.parametrize("index", [0, 22, 24, 44])
def test_changed_unexplained_command_fails_both_readers(index):
    case, ref, z = evidence(20, -1)
    z["cts_taper"][index,7] += .02
    z["trace"][index,0] += .02
    z["gen2_dispatch"][index,3] += .02
    with pytest.raises(ValueError):
        taper.verify(case, z, ("taper-impact", {"a"}))
    with pytest.raises(ValueError):
        audit_ramp(ref, z, 20)


def test_shape_declines_torn_and_nonmonotone_signals():
    for factors in ([1., .6], [1., .7, .8, 0.], [1., np.nan, 0.], [.3, .2, .05]):
        assert taper.reshape(factors, 1.) is None
