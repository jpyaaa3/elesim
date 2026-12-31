"""Audit startup, actuator writes and return deadlines without a simulator."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_handover_prime as audit


def record(number, key):
    warm = number >= 18 and key == 'WQ'
    z = dict(cts_process_first=key == 'WQ', cts_primed=number >= 18,
             cts_startup_ms=6.1 if warm else 0.,
             cts_probe_ms=np.array([4., 1., 1.] if warm else []),
             cts_probe_sha256=np.array(['a'*64]*3 if warm else []))
    if number == 19:
        i, _, j, _ = audit.SWITCHES[key]
        z.update(gain_fields=['tick', 'requested', 'delivered'],
                 gain_events=np.array([[i, 6, 2], [j, 6, 2], [410, 4, 2]]))
    return z


@pytest.mark.parametrize('key', ('WQ', 'SE'))
@pytest.mark.parametrize('number', (17, 18, 19))
def test_cost_charged_once_to_first_primed_case(key, number):
    z = record(number, key)
    report = audit.startup(z, number, key)
    assert bool(report['startup_ms']) == (number >= 18 and key == 'WQ')
    z['cts_startup_ms'] = 5.99
    with pytest.raises(ValueError):
        audit.startup(z, number, key)


def test_require_same_probe_outputs_and_complete_gain_events():
    z = record(19, 'WQ')
    z['cts_probe_sha256'][1] = 'b'*64
    with pytest.raises(ValueError):
        audit.startup(z, 19, 'WQ')
    z = record(19, 'SE')
    z['gain_events'][1, 0] += 1
    with pytest.raises(AssertionError):
        audit.startup(z, 19, 'SE')
    with pytest.raises(ValueError):
        audit.startup(record(19, 'SE'), 18, 'SE')


@pytest.mark.parametrize('field', ['write', 'source', 'history', 'packet_error', 'pos', 'geometry_counts'])
def test_bitwise_geometry_parity(field):
    original = {k:np.zeros(2) for k in audit.EXACT}
    changed = deepcopy(original)
    audit.compare(changed, original)
    changed[field][0] = -0.
    with pytest.raises(ValueError, match=field):
        audit.compare(changed, original)


def test_first_tick_counts_each_physical_return_including_exact_boundary():
    entry = dict(first_mppi_ms=[10., 10.001], before_mppi_ms=[9., 9.],
                 first_cts_ms=[8., 11.], clock=dict(clocks=dict(overlap={
                     'tick':dict(over10=10, ticks=10)})), first_infer_ms=55.,
                 tracking=False, study_pass=False)
    result = audit.cohort_summary([entry, entry])
    assert result['within_10ms'] == 2 and result['previous_within_10ms'] == 4
    assert result['overlap_over10'] == 20
    with pytest.raises(ValueError):
        audit.cohort_summary([entry])
