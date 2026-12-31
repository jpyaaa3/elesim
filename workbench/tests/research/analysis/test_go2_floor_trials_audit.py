"""Distinguish delayed low observations, active adjustment and the physical response."""
import numpy as np
import pytest

from workbench.research.analysis import go2_floor_trials as audit


def record():
    count = 39
    z = dict(rows=np.zeros((count, 59)), stages=np.array(['zero']*28+['settle']*7+['hold']*4),
             domain_sensed=np.zeros((count, 52)), trace=np.zeros((count-1, 39)),
             write=np.ones((count-1, 19)), knee_z=np.zeros((count, 4)),
             settle_trace=np.zeros((count, 13)),
             floor_trace=np.column_stack((np.arange(count), np.zeros(count), np.ones(count))))
    z['domain_sensed'][:, 6:10] = 15.
    z['domain_sensed'][[28, 31, 34], 7] = 5.
    z['rows'][:, 10:14] = 25.
    z['floor_trace'][28:31, 1] = 1.
    z['floor_trace'][31:34, 1] = 2.
    z['floor_trace'][34:-1, 1] = 3.
    z['floor_trace'][31, 2] = .8
    z['floor_trace'][34:-1, 2] = .5
    return z


def test_cumulative_current_losses_and_last_hold_value():
    info = audit.floor_trace(record(), 4)
    assert info['low_observations'] == 3 and info['first_loss'] == 28
    assert info['first_scaled'] == info['rebound_tick'] == 31
    assert info['scaled_ticks'] == 2 and info['minimum_scale'] == .5
    assert info['scaled_sensed_load_n'] == 5. and info['scaled_actual_load_n'] == 25.
    assert info['first_scaled_ms'] == 270


@pytest.mark.parametrize('key,index,value', [
    ('floor_trace', (31, 0), 30), ('floor_trace', (31, 1), 1), ('floor_trace', (-1, 1), 3),
    ('floor_trace', (28, 2), .4), ('floor_trace', (30, 2), np.nan),
    ('floor_trace', (35, 2), .9), ('floor_trace', (31, 2), 1.1),
    ('domain_sensed', (31, 7), 5.01), ('write', (32, 1), 0),
])
def test_reject_early_or_malformed_record(key, index, value):
    z = record()
    z[key][index] = value
    with pytest.raises(ValueError):
        audit.floor_trace(z, 4)


def test_only_after_reduction_and_state_changes_only_next_tick():
    a, b = record(), record()
    b['write'][31, 10] += .005
    b['rows'][32, 2] -= .0001
    audit.check_prefix(a, b, 31, 31)
    with pytest.raises(ValueError):
        audit.check_prefix(a, b, 31, None)
    for key, index in [('rows', (31, 2)), ('write', (30, 10)), ('write', (31, 0)),
                       ('domain_sensed', (28, 1)), ('settle_trace', (31, 4))]:
        c = {k: v.copy() for k, v in b.items()}
        c[key][index] += .001
        with pytest.raises(ValueError):
            audit.check_prefix(a, c, 31, 31)


def test_gate_requires_all_safe_and_preservation_of_23_prior_successes():
    data = [dict(condition='N-settle-X1-AQ' if i == 0 else str(i), base_task_pass=bool(i),
                 trial_task_pass=bool(i), base_verified=True, trial_verified=True, trial_safe=True)
            for i in range(24)]
    assert audit.allowed(data)
    data[0]['trial_task_pass'] = True
    assert audit.allowed(data)
    for i, key in ((0, 'trial_safe'), (1, 'trial_task_pass'), (2, 'base_verified'), (3, 'trial_verified')):
        trial = [dict(row) for row in data]
        trial[i][key] = False
        assert not audit.allowed(trial)
    with pytest.raises(ValueError):
        audit.allowed(data[:-1])
    with pytest.raises(ValueError):
        audit.allowed([*data[:-1], data[1]])
