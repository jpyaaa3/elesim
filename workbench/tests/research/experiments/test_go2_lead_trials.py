import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from workbench.research.analysis import go2_lead_trials as audit
from workbench.research.experiments import go2_lead_trials as study


def baseline():
    return [dict(name=f'N-{source}-{domain}-D2-{key}', key=key, domain=domain, delay=2,
                 path='D2', condition=f'N-{domain}-{key}', n=355, arm_certificate={'accepted': True})
            for domain in study.DOMAINS for key, source in
            zip(study.KEYS, ('random', 'delay')*4, strict=True)]


def test_plan_only_adds_the_registered_mode_and_name():
    old = baseline()
    dev = dict(study.plans(old))
    assert {k: len(rows) for k, rows in dev.items()} == {'leadX': 32, 'leadH3': 16, 'leadH4': 16}
    planned = [row for cases in dev.values() for row in cases]
    assert len({c['name'] for c in planned}) == 64
    for c in old:
        for mode in study.MODES:
            assert dict(c, observation_lead=mode, name=f"lead-{mode}-{c['name']}") in planned
    for changed in (dict(delay=1), dict(path='D0'), dict(correction={}), dict(observation_lead='both')):
        with pytest.raises(ValueError):
            study.variant(dict(old[0], **changed), 'landing')


def test_reserved_draws_are_unique_including_quantized_friction():
    cert = {'accepted': True}
    draws = study.reserve(cert, [1.])
    assert draws == study.reserve(cert, [1.])
    assert Counter(c['domain'] for c in draws) == {d: 4 for d in study.DOMAINS}
    for domains in (('X1', 'X2'), ('H3', 'H4')):
        assert sorted(c['key'] for c in draws if c['domain'] in domains) == sorted(study.KEYS)
    for c in draws:
        assert c['delay'] == 2 and c['path'] == 'D2' and c['split'] == 'blind'
        assert c['dynamic'] == (c['domain'] == 'X2')
        assert (c['pose'] == 'capture') == (c['domain'] == 'X1')
        assert (c['push'] > 0) == ('arm_certificate' in c) == c['domain'].startswith('X')
        assert 'observation_lead' not in c
    with pytest.raises(ValueError, match='friction'):
        study.reserve(cert, [draws[0]['mu']+1.e-14])


def test_holdout_requires_unchanged_registration_and_selection(tmp_path, monkeypatch):
    refs = [study.Reference(c, tmp_path/'control.npz', 'lane', 'sha', {}, True, str(i))
            for i, c in enumerate(baseline())]
    monkeypatch.setattr(study, 'controls', lambda _: refs)
    _, _, draws = study.register(tmp_path, create=True)
    lead = tmp_path/'lead'
    checks = lead/'checks'
    assert not list((lead/'plans').glob('leadCheck*'))
    with pytest.raises(ValueError, match='eligible'):
        study.validation(tmp_path, draws, None, create=True)
    (checks/'development.csv').write_text('measured')
    study.immutable(checks/'candidate.json',
                    dict(registration=study.digest(checks/'registration.json'),
                         measurements=study.digest(checks/'development.csv'), chosen='both'), create=True)
    with pytest.raises(ValueError, match='verdict'):
        study.validation(tmp_path, draws, 'landing', create=True)
    batches = study.validation(tmp_path, draws, 'both', create=True)
    assert {k: len(v) for k, v in batches.items()} == {'leadCheckX': 16, 'leadCheckH3': 8, 'leadCheckH4': 8}
    for rows in batches.values():
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            base, trial = (a, b) if 'observation_lead' in b else (b, a)
            assert study.variant(base, 'both') == trial
    (checks/'development.csv').write_text('changed')
    with pytest.raises(ValueError):
        study.validation(tmp_path, draws, 'both')
    refs[0] = replace(refs[0], sha256='modified')
    with pytest.raises(ValueError, match='Changed registration'):
        study.register(tmp_path)


def cohort(mode, passed):
    return [dict(policy=mode, condition=c['condition'], delay=2, safe=True, verified=True, fault='',
                 roll=3., pitch=4., final_ticks=110, task_pass=i in passed)
            for i, c in enumerate(baseline())]


def test_global_gain_cannot_mask_a_regression_or_failed_safety_or_plant():
    ref = cohort('base', range(25))
    landing = cohort('landing', range(26))
    both = cohort('both', range(1, 32))
    assert audit.choose(ref+landing+both) == 'landing'
    assert audit.choose(ref+landing+cohort('both', range(26))) == 'landing'
    assert audit.choose(ref+landing+cohort('both', range(27))) == 'both'
    assert audit.choose(ref+cohort('landing', range(25))+both) is None
    for field in ('safe', 'verified'):
        invalid = [dict(d) for d in landing]
        invalid[-1][field] = False
        assert audit.choose(ref+invalid+both) is None
    with pytest.raises(ValueError):
        audit.choose(ref+landing+both[:-1])
    with pytest.raises(ValueError):
        audit.choose(ref+landing+both[:-1]+[both[0]])


@pytest.mark.parametrize('field,value', [('fault', 'lost_support'), ('ticks', 450), ('roll', 10.01),
                                         ('recovery', 1), ('reposition', 1), ('independent', False),
                                         ('max_air_s', .10), ('audited', False), ('initial', False)])
def test_safety_is_required_on_failed_tasks_too(field, value):
    d = dict(ticks=580, n=360, initial=True, audited=True, independent=True, fault='',
             recovery=0, reposition=0, roll=10., pitch=9., max_air_s=.09)
    assert audit.safe(d)
    assert not audit.safe({**d, field:value})


def trace(file, c, motor, state, noise=False):
    rows = np.zeros((411, 59))
    write = np.zeros((410, 19))
    rows[state:, 2] = 1.
    write[motor:, 7] = .1
    gyro = np.zeros((411, 3))
    gyro[240, 0] = float(noise)
    np.savez(file, case=json.dumps(c), rows=rows, write=write, arm0=[0], stand=[0], mu=[.8],
             history0=[0], servo_gain=[1], domain_mass=[20], domain_live_links=[0],
             domain_gyro_noise=gyro, arm_target=np.zeros((410, 12)), fault='')


@pytest.mark.parametrize('mode,activation', [('landing', 379), ('both', 2)])
def test_no_pre_activation_state_write_or_exogenous_drift(tmp_path, mode, activation):
    c = dict(baseline()[0], push=0.)
    trial = study.variant(c, mode)
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    trace(a, c, 500, 500)
    trace(b, trial, activation, activation+1)
    p = audit.compare(a, b, trial)
    assert p['first_state_change'] == activation+1 and p['first_write_change'] == activation
    trace(b, trial, activation-1, activation+1)
    with pytest.raises(AssertionError):
        audit.compare(a, b, trial)
    trace(b, trial, activation+3, activation+2)
    with pytest.raises(ValueError, match='divergence'):
        audit.compare(a, b, trial)
    trace(b, trial, activation, activation+1, noise=True)
    with pytest.raises(AssertionError):
        audit.compare(a, b, trial)


def test_reject_changed_source_and_accept_additional_validation_plans(tmp_path, monkeypatch):
    checks = tmp_path/'checks'
    checks.mkdir()
    module = tmp_path/'source.py'
    module.write_text('original')
    index = checks/'inputs.sha256'
    index.write_text(study.digest(module)+'  source.py\n')
    monkeypatch.setattr(audit, 'INPUTS', study.digest(index))
    index.write_text(index.read_text()+'test  plans/leadCheckX.json\n')
    audit.verify_inputs(tmp_path)
    module.write_text('changed')
    with pytest.raises(ValueError, match='Changed input'):
        audit.verify_inputs(tmp_path)
    index.write_text(study.digest(module)+'  source.py\n')
    with pytest.raises(ValueError, match='Different development'):
        audit.verify_inputs(tmp_path)


def test_summary_keeps_first_violation_and_distinct_losses():
    base = dict(condition='N-lead-X1-AQ', domain='X1', key='AQ', policy='base', delay=2,
                initial_sha256='same', task_pass=True, tracking=True, stand=True, home=True,
                safe=True, verified=True, name='before', sha256='pre', speed_pct=96., yaw_pct=101.,
                roll=1., pitch=2., recovery=0, reposition=0, fault='', first_violation=None,
                first_cause='', final_ticks=110, peak_cm=11., reason='')
    trial = dict(base, name='after', policy='landing', task_pass=False, home=False, final_ticks=99,
                 first_violation=480, first_cause='home100', reason='home')
    comparison = audit.pair(base, trial, dict(first_write_change=380))
    assert comparison['trial_first_cause'] == 'home100'
    totals, x1, *_ = audit.summarize([comparison])
    for row in (totals, x1):
        assert row['pairs'] == row['lost_task_pass'] == row['lost_home'] == 1
        assert row['lost_tracking'] == row['lost_stand'] == row['lost_safe'] == 0
    with pytest.raises(ValueError):
        audit.pair(base, dict(trial, initial_sha256='other'), {})
