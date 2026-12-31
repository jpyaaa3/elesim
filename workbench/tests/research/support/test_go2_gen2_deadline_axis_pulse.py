"""Verify first-stop eligibility, sign, hold, actuator ordering and scope."""
import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_axis_pulse as pulse
from workbench.research.analysis.go2_gen2_deadline_brake_axis import axis


def sample():
    a = np.zeros(52)
    a[3:6] = [.01, .10, .23]
    a[9:12] = [.07, .58, -.51]
    a[12:16] = [49., 35., 47., 22.]
    a[16:28] = np.repeat([0., .8, -1.6], 4) + np.linspace(.01, .16, 12)
    return a


def check(study, start, gap=0):
    p = pulse.AxisPulse(study)
    n = start+36
    x = np.tile(sample(), (n, 1))
    x[:start, 0] = .8
    x[start:start+gap, 12:16] = 0.
    phase = np.repeat("decel", n)
    phase[:start] = "walk"
    y = np.zeros((n, 50))
    y[:, 0] = np.arange(n)
    for k in range(n):
        delta = p.apply(k, phase[k], False, x[k], np.zeros(12), np.zeros(12))
        y[k, 26:38] = delta
    z = dict(robust_phase=phase, robust_targets=y, robust_feedback=x, cts_axis_base=np.array(p.bases),
             cts_axis_extra=np.array(p.log), cts_axis_force=np.array(p.forces))
    pulse.verify(dict(scene="known"), z, (study, {"known"}))
    return z


@pytest.mark.parametrize("start", [7, 8])
def test_signed_first_and_held_tick(start):
    pos, neg = [check(study, start) for study in pulse.SIGNS]
    first = start + start % 2
    ticks, = np.where(pos["cts_axis_extra"].any(axis=1))
    assert list(ticks) == [first, first+1]
    for k in ("cts_axis_extra", "cts_axis_force"):
        assert np.array_equal(pos[k], -neg[k])
        assert np.array_equal(pos[k][first], pos[k][first+1])
    assert not check("axis-plus", start, 22)["cts_axis_extra"].any()


def test_direction_without_engine_sensors():
    x = sample()
    r, w, q, f = x[3:6], x[9:12], x[16:28], x[12:16]
    prev = f + [4., -2., 0., 17.]
    delta, force = pulse.proposal(r, w, q, f, prev)
    independent, evidence = axis(r, w, q, np.minimum(f, 2*f-prev), prev)
    np.testing.assert_allclose(delta, independent, atol=1.e-12)
    np.testing.assert_allclose(force, evidence["ground_n"], atol=1.e-12)
    assert evidence["power_w"] < 0 and force[3] == 0
    assert not pulse.proposal(r, -w, q, f, prev)[0].any()
    assert not pulse.proposal(r, w, q, f, np.zeros(4))[0].any()
    with pytest.raises(ValueError):
        pulse.proposal(r, w*np.nan, q, f, prev)


@pytest.mark.parametrize("field", ["cts_axis_extra", "cts_axis_base", "cts_axis_force"])
def test_inconsistent_pulse_rejected(field):
    z = check("axis-plus", 5)
    z[field][6, 0] += 1.e-4
    with pytest.raises(ValueError):
        pulse.verify({"scene": "known"}, z, ("axis-plus", {"known"}))
