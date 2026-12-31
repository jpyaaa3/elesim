"""Delay the existing simulated arm sweep, never the release or scoring interval."""
import numpy as np
import pytest

from workbench.research.experiments import go2_robust_brake_sweep as s
from workbench.research.analysis.go2_robust_arm_exposure import exposure


def case(delay):
    return dict(n=650, tail=220, split='development', reverse_sweep_delay=delay,
                rail_certificate={}, pose='home', group='2', dynamic=True)


@pytest.mark.parametrize('delay,mm', [(0,0.), (45,54.), (57,79.74730666667)])
def test_time_shift_only(monkeypatch, delay, mm):
    calls = []
    monkeypatch.setattr(s.rail, 'arm_target', lambda c, k: calls.append(k))
    original = s.rail.domains.arm_target
    with s.active():
        assert s.rail.domains.arm_target is s.target
        evidence = s.check(case(delay))
        assert calls == [0]
        assert evidence['linear_after_stop_mm'] == pytest.approx(mm)
        assert evidence['remaining_ticks'] == 220-delay
    assert s.rail.domains.arm_target is original


def test_reject_missing_certificate_and_unregistered_conditions():
    with pytest.raises(ValueError):
        s.target(case(45), 0)
    for field, value in [('split', 'sealed'), ('n', 651), ('tail', 221),
                         ('reverse_sweep_delay', False), ('reverse_sweep_delay', 60)]:
        with pytest.raises(ValueError):
            s.target(dict(case(0), **{field:value}), 1)


def test_servo_drift_does_not_count_as_a_command():
    rows = np.zeros((871,59))
    rows[:650,56] = .8
    z = dict(rows=rows, domain_force=np.array([[650,1,0,0]]), domain_mass=19.803,
             arm_target=np.zeros((870,4)), arm_measured=np.zeros((870,12)), arm_tracking_ok=True)
    z['arm_measured'][651,0] = .0002
    obs = exposure(z,case(0))
    assert obs['push_after_stop'] and not obs['moving_after_stop']
    assert obs['stop_linear_mm'] == pytest.approx(.2)
    z['arm_target'][651,0] = .0002
    assert exposure(z,case(0))['moving_after_stop']
