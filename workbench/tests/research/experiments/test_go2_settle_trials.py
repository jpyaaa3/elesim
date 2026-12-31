"""Matched 20 ms admission stops, intervention provenance, and release of the new draw."""
from collections import Counter
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_settle_trials as audit
from workbench.research.experiments import go2_settle_trials as study


def cases():
    return [dict(domain=d, key=k, n=375, group='X', path='D2', delay=2, name=d+'-'+k,
                 observation_lead='admit', condition=d+k, seed=1, noise_seed=2, gain=1.,
                 gyro_sigma=.005, mu=1., dynamic=d == 'X2', pose='capture' if d == 'X1' else 'home')
            for d in study.DOMAINS for k in study.KEYS]


def test_fresh_pairs_cover_arms_masses_and_all_commands_without_changing_calibration():
    old = cases()
    before = json.dumps(old)
    used = {c['name']: [354, 356] for c in old}
    fresh = study.reserve(old, used)
    assert fresh == study.reserve(old, used) and json.dumps(old) == before
    assert Counter(c['domain'] for c in fresh) == {d: 4 for d in study.DOMAINS}
    assert Counter(c['key'] for c in fresh) == {k: 2 for k in study.KEYS}
    assert len({c['n'] for c in fresh} - {354, 356, 375}) == 16
    for key in ('seed', 'noise_seed', 'mu', 'gain', 'gyro_sigma'):
        assert len({c[key] for c in fresh}-{c[key] for c in old}) == 16
    for c in fresh:
        assert c['delay'] == 2 and c['observation_lead'] == 'admit'
        assert c['dynamic'] == (c['domain'] == 'X2')
        assert (c['pose'] == 'capture') == (c['domain'] == 'X1')
        assert bool(c['push']) == c['domain'].startswith('X')
    with pytest.raises(ValueError, match='friction'):
        study.reserve(old, {'mu': [study.reserve(old, {})[0]['mu']+1.e-12]})
    with pytest.raises(ValueError, match='seed'):
        study.reserve(old, {'seed': [fresh[0]['seed']]})


def test_one_model_per_process_unchanged_controls_and_balanced_order():
    old = cases()
    batches = dict(study.plans(old))
    assert {k: len(v) for k, v in batches.items()} == {'settleX': 16, 'settleH3': 8, 'settleH4': 8}
    assert [c for data in batches.values() for c in data] == [study.corrected(c) for c in old]
    fresh = dict(study.plans(study.reserve(old, {}), validate=True))
    assert {k: len(v) for k, v in fresh.items()} == {'settleCheckX': 16, 'settleCheckH3': 8,
                                                     'settleCheckH4': 8}
    for lane, data in fresh.items():
        for index, (a, b) in enumerate(zip(data[::2], data[1::2], strict=True)):
            prior, candidate = (b, a) if index % 2 else (a, b)
            assert prior['domain'].startswith(lane.removeprefix('settleCheck'))
            assert candidate == dict(prior, name='settle-'+prior['name'], timed_settle=True)
    for extra in ({'timed_settle': True}, {'delay': 1}, {'path': 'D0'},
                  {'observation_lead': 'both'}, {'arm_settle': {}}, {'correction': {}}):
        with pytest.raises(ValueError):
            study.corrected(dict(old[0], **extra))


def sample():
    count = 10
    z = dict(rows=np.zeros((count, 59)), write=np.zeros((count-1, 19)),
             stages=np.array(['place_RL']*4+['settle']*2+['hold']*4),
             settle_trace=np.column_stack((np.arange(count), np.zeros((count, 12)))))
    z['write'][:, :2] = 1.
    z['settle_trace'][5, 1] = .01
    return z


def test_trace_timestamp_phase_and_owner_checked_on_every_intervention():
    z = sample()
    assert audit.correction_trace(z, True)[5, 0] == .01
    with pytest.raises(ValueError, match='presence'):
        audit.correction_trace(z, False)
    del z['settle_trace']
    assert not audit.correction_trace(z, False).any()
    with pytest.raises(ValueError, match='presence'):
        audit.correction_trace(z, True)


@pytest.mark.parametrize('field,i,j,value', [
    ('settle_trace', 5, 0, 4), ('settle_trace', 5, 1, -.01501), ('settle_trace', 2, 1, .01),
    ('settle_trace', -1, 1, .001), ('settle_trace', 5, 6, np.nan), ('write', 5, 1, 0),
])
def test_bad_trace(field, i, j, value):
    z = sample()
    z[field][i, j] = value
    with pytest.raises(ValueError):
        audit.correction_trace(z, True)


def test_first_motor_change_has_an_exact_cause_states_may_only_diverge_next_tick():
    base, trial = sample(), sample()
    del base['settle_trace']
    trial['write'][5, 7] += .01
    trial['rows'][6, 1] += .03
    audit.check_prefix(base, trial, 5)
    for field, index in [('write', (5, 7)), ('write', (3, 9)), ('rows', (5, 1))]:
        changed = dict(trial)
        changed[field] = trial[field].copy()
        changed[field][index] += 1.e-9
        with pytest.raises(ValueError):
            audit.check_prefix(base, changed, 5)


def test_terminal_timing_separates_control_from_cycle():
    z = dict(elapsed_ms=np.array([32., 2., 3., 11.]), cycle_ms=np.array([50., 3., 15., 20.]),
             write=np.zeros((4, 19)))
    d = audit.stop_clock(z, 2)
    assert d['brake_over10_ticks'] == 1 and d['cycle_over10_ticks'] == 2
    assert d['brake_max_ms'] == 11. and d['cycle_max_ms'] == 20.
    z['cycle_ms'][2] = 1.
    with pytest.raises(ValueError):
        audit.stop_clock(z, 2)


def test_use_physical_readings_at_the_same_motor_tick_and_skip_unmeasured_tail():
    r = np.zeros((12, 59))
    r[:, 10:14] = 33.
    r[8, 11] = 0.
    r[9, 17:20] = [.03, .04, 0.]
    r[11, 14] = -.015
    data = audit.response(r, 8, 'trial')
    assert data['trial_at_0ms_min_load_n'] == 0.
    assert data['trial_at_10ms_omega_rad_s'] == pytest.approx(.05)
    assert data['trial_at_30ms_speed_mm_s'] == 15.
    assert 'trial_at_100ms_speed_mm_s' not in data
    assert audit.response(r, None, 'base') == {}


def test_reject_even_one_lost_success_or_failed_safety_verification():
    pairs = [dict(domain=c['domain'], key=c['key'], task_pass='retained' if i < 30 else 'both_failed',
                  base_safe=True, base_verified=True, trial_safe=True, trial_verified=True)
             for i, c in enumerate(cases())]
    assert not audit.allowed(pairs)
    pairs[-1]['task_pass'] = 'gained'
    assert audit.allowed(pairs)
    for field in ('base_safe', 'base_verified', 'trial_safe', 'trial_verified'):
        assert not audit.allowed([dict(pairs[0], **{field: False}), *pairs[1:]])
    pairs[-2]['task_pass'] = 'gained'
    pairs[0]['task_pass'] = 'lost'
    assert not audit.allowed(pairs)
    with pytest.raises(ValueError, match='Incomplete'):
        audit.allowed(pairs[:-1])
    with pytest.raises(ValueError, match='Incomplete'):
        audit.allowed(pairs[:-1]+[pairs[1]])


def test_only_predeclared_holdouts_can_be_opened_after_verified_improvement(tmp_path):
    out = tmp_path/'settle'
    checks = out/'checks'
    checks.mkdir(parents=True)
    (out/'plans').mkdir()
    fresh = study.reserve(cases(), {})
    (checks/'reserved.json').write_text(json.dumps(fresh))
    record = {}
    for key, file in [('measurements', 'development.csv'), ('pairs', 'development-pairs.csv'),
                      ('registration', 'registration.json')]:
        (checks/file).write_text(file)
        record[key] = study.digest(checks/file)
    choice = checks/'candidate.json'
    choice.write_text(json.dumps(dict(record, chosen=None)))
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh, create=True)
    choice.write_text(json.dumps(dict(record, chosen='timed_settle')))
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh[::-1], create=True)
    assert not list((out/'plans').iterdir())
    study.validation(tmp_path, fresh, create=True)
    (checks/'development-pairs.csv').write_text('modified')
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh)
