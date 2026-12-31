"""Detect a drifting anchor or changed motor history before the first intervention."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_foothold import geometry, prefix
from workbench.tests.research.experiments.test_go2_robust_foothold import synthetic


def test_measured_foothold_cannot_be_replaced_during_contact():
    trace, floor, rows, bounds = synthetic(1)
    geometry(trace, floor, rows, bounds)
    trace['r_foothold_tick'][30, 3] += .01
    with pytest.raises(AssertionError):
        geometry(trace, floor, rows, bounds)


def test_intervention_requires_identical_state_through_issuance():
    n = 2
    z = dict(rows=np.zeros((32, 59)), write=np.zeros((31, 19)))
    for key in ('stand', 'mu', 'arm0', 'r_heading', 'r_base_table', 'r_ref_body',
                'r_ref_rpy', 'r_ref_joints', 'r_ref_feet', 'r_brake_signature',
                'r_distances', 'r_target', 'r_knee', 'r_sole', 'r_owned', 'r_points',
                'r_peak', 'stages', 'source', 'fault'):
        z[key] = np.zeros(31)
    z['rows'][:, 0] = np.arange(32)
    z['write'][n+20:, 1] = 1.
    probe = deepcopy(z)
    probe['write'][n+21, 10] = 1.
    probe['rows'][n+22, 11] = 1.
    assert prefix(probe, z, n, True)['first_write'] == 21
    assert prefix(z, z, n, False)['first_write'] is None
    for key, index in [('stages', n+21), ('source', n+20), ('r_sole', n+19),
                       ('rows', (n+21, 0)), ('write', (n+20, 3))]:
        altered = deepcopy(probe)
        altered[key][index] += 1.
        with pytest.raises(AssertionError):
            prefix(altered, z, n, True)


@pytest.mark.parametrize('tick', [None, 0, 12, 41])
def test_relative_slip_clock_for_completed_and_aborted(tick):
    from workbench.research.analysis.go2_robust_vertical import relative_score

    trace = dict(first_slip_tick=tick)
    full = dict(completed=True, first_slip_tick=None if tick is None else 1452+tick)
    for info in (full, dict(completed=False)):
        assert relative_score(info, trace, 1452)['first_slip_tick'] == tick
    with pytest.raises(ValueError, match='first slip'):
        relative_score(dict(full, first_slip_tick=1465), trace, 1452)


def test_timed_release_fails_independent_recheck_if_rear_unloaded():
    from workbench.research.analysis.go2_robust_foothold import check_return

    _, floor, rows, _ = synthetic(1)
    assert check_return(rows, floor)['return_start'] == 63
    rows[42, 13] = 0.
    with pytest.raises(AssertionError):
        check_return(rows, floor)


def test_first_guard_write_is_rear_only_and_response_is_next_observation():
    from workbench.research.analysis.go2_robust_foothold import JOINT, return_evidence

    _, _, rows, _ = synthetic(1)
    z = dict(rows=np.vstack([np.zeros((20, 59)), rows]), write=np.zeros((79, 19)))
    baseline = deepcopy(z)
    z['write'][63, 7+JOINT[2]] = .01
    z['rows'][64, 12] = 77.
    trace = return_evidence(z, baseline, 0)
    assert trace['rear_delta_63_rad'] == [.01, 0., 0.]
    assert trace['return_trace'][1]['load_n'][2] == 60.
    assert trace['return_trace'][1]['next_load_n'][2] == 77.
    z['write'][63, 7+JOINT[3]] = 1.e-8
    with pytest.raises(ValueError, match='other legs'):
        return_evidence(z, baseline, 0)


def test_pressure_requires_consecutive_load_and_upward_velocity():
    from workbench.research.analysis.go2_robust_foothold import inspect_pressure

    _, floor, rows, _ = synthetic(1)
    p = floor['r_pressure'] = np.zeros((len(rows), 10))
    p[1, 6] = .003
    rows[:2, 10] = 160.
    floor['r_vertical_leg'][1, 0, 2:4] = [0., .003]
    assert inspect_pressure(rows, floor, 'damp')['relief_ticks'] == [1, 0, 0, 0]
    with pytest.raises(ValueError, match='unexpected front'):
        inspect_pressure(rows, floor, 'rear')
    rows[0, 10] = 100.
    with pytest.raises(ValueError, match='wrong body phase'):
        inspect_pressure(rows, floor, 'damp')
    rows[0, 10] = 160.
    rows[1:, 3] -= .001
    p[1, 1] = -.1
    with pytest.raises(ValueError, match='wrong body phase'):
        inspect_pressure(rows, floor, 'damp')


def test_pressure_comparison_requires_same_rear_until_front_action():
    from workbench.research.analysis.go2_robust_foothold import JOINT, pressure_evidence

    n = 1
    z = dict(rows=np.zeros((80, 59)), write=np.zeros((79, 19)),
             r_pressure=np.zeros((58, 10)))
    for key in ('stand', 'mu', 'arm0', 'r_heading', 'r_base_table', 'r_ref_body',
                'r_ref_rpy', 'r_ref_joints', 'r_ref_feet', 'r_brake_signature',
                'r_distances', 'r_target', 'r_knee', 'r_sole', 'r_owned', 'r_points',
                'r_peak', 'stages', 'source', 'fault'):
        z[key] = np.zeros(79)
    z['rows'][:, 0] = np.arange(80)
    z['write'][n+20:, 1] = 1.
    rear = deepcopy(z)
    rear['r_pressure'][4:20, 9] = .001
    rear['write'][n+24, 7+JOINT[3]] = .002
    rear['rows'][n+25, 13] = 100.
    both = deepcopy(rear)
    both['r_pressure'][18, 6] = .002
    both['write'][n+38, 7+JOINT[0]] = .005
    both['rows'][n+39, 10] = 160.
    assert pressure_evidence(both, z, n, 'damp')['first_write'] == 24
    assert pressure_evidence(both, rear, n, 'damp', front=True)['first_write'] == 38
    both['write'][n+38, 7+JOINT[3]] = .0001
    with pytest.raises(ValueError, match='unrelated motor'):
        pressure_evidence(both, rear, n, 'damp', front=True)
