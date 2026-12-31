"""Synthetic evidence only. These checks never require a GPU or generated archive."""
from collections import Counter
from types import SimpleNamespace
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_support_lead_trials as audit
from workbench.research.experiments import go2_support_lead_trials as study


def controls():
    return [dict(name=f'N-{tag}-D2-{key}', key=key, domain=tag, condition=f'N-{tag}-{key}',
                 path='D2', push=0., delay=2, n=352, seed=3)
            for tag in study.lead.DOMAINS for key in study.lead.KEYS]


def test_development_changes_only_two_fields():
    frozen = controls()
    grouped = dict(study.plans(frozen))
    assert {k: len(v) for k, v in grouped.items()} == {'braceX': 32, 'braceH3': 16, 'braceH4': 16}
    names = {t['name']: t for t in frozen}
    rows = [t for v in grouped.values() for t in v]
    assert Counter(t['observation_lead'] for t in rows) == {'actor': 32, 'brace': 32}
    assert len({t['name'] for t in rows}) == 64
    for t in rows:
        _, mode, old = t['name'].split('-', 2)
        assert t == dict(names[old], name=t['name'], observation_lead=mode)
    assert frozen == controls()
    for change in (dict(delay=1), dict(path='D0'), dict(observation_lead='both'),
                   dict(correction={}), dict(diagnostic='base')):
        with pytest.raises(ValueError):
            study.variant(dict(frozen[0], **change), 'actor')
    with pytest.raises(ValueError):
        list(study.plans(frozen[1:]+[frozen[1]]))


def test_only_sealed_rejected_profile_allows_confirmation(tmp_path, monkeypatch):
    old = tmp_path/'lead/checks'
    old.mkdir(parents=True)
    refs = [SimpleNamespace(case=c, sha256=str(i)) for i, c in enumerate(controls())]
    fresh = study.lead.reserve({'accepted': True}, [])
    monkeypatch.setattr(study.lead, 'register', lambda root: (refs, None, fresh))
    write = lambda path, data: study.immutable(path, data, create=True)
    monkeypatch.setattr(study, 'RESERVED', write(old/'reserved.json', fresh))
    verdict = dict(chosen=None, registration=write(old/'registration.json', {}),
                   measurements=write(old/'development.csv', []))
    monkeypatch.setattr(study, 'REJECTED', write(old/'candidate.json', verdict))
    study.register(tmp_path, create=True)
    checks = tmp_path/'brace/checks'
    assert (checks/'reserved.json').read_bytes() == (old/'reserved.json').read_bytes()
    assert not list((tmp_path/'brace/plans').glob('braceCheck*.json'))
    selected = dict(chosen='actor', registration=study.digest(checks/'registration.json'),
                    measurements=write(checks/'development.csv', []))
    write(checks/'candidate.json', selected)
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh, 'brace', create=True)
    with pytest.raises(ValueError):
        study.validation(tmp_path, [dict(fresh[0], delay=1), *fresh[1:]], 'actor', create=True)
    batches = study.validation(tmp_path, fresh, 'actor', create=True)
    assert {k: len(v) for k, v in batches.items()} == {
        'braceCheckX': 16, 'braceCheckH3': 8, 'braceCheckH4': 8}
    assert sorted(t['name'] for v in batches.values() for t in v if 'observation_lead' not in t) == sorted(
        t['name'] for t in fresh)
    assert {t['observation_lead'] for v in batches.values() for t in v if 'observation_lead' in t} == {'actor'}
    (old/'candidate.json').write_text('{}')
    with pytest.raises(ValueError, match='Previous verdict'):
        study.register(tmp_path)


def test_inputs_pin_accepts_only_real_confirmation_files(tmp_path, monkeypatch):
    checks = tmp_path/'checks'
    checks.mkdir()
    module = tmp_path/'trial.py'
    module.write_text('test')
    index = checks/'inputs.sha256'
    row = study.digest(module)+'  trial.py\n'
    index.write_text(row)
    monkeypatch.setattr(audit, 'INPUTS', study.digest(index))
    (tmp_path/'plans').mkdir()
    plan = tmp_path/'plans/braceCheckX.json'
    plan.write_text('[]')
    index.write_text(row+study.digest(plan)+'  plans/braceCheckX.json\n')
    audit.verify_inputs(tmp_path)
    plan.write_text('[2]')
    with pytest.raises(ValueError, match='Changed input'):
        audit.verify_inputs(tmp_path)
    index.write_text(row+'extra  plans/braceCheckBad.json\n')
    with pytest.raises(ValueError, match='Different support'):
        audit.verify_inputs(tmp_path)


def group(mode, passed):
    return [dict(policy=mode, condition=i, delay=2, safe=True, verified=True,
                 task_pass=i<passed, roll=5., pitch=4., fault='', final_ticks=110)
            for i in range(32)]


def test_choice_preserves_all_25_even_below_30_and_breaks_ties():
    base = group('base', 25)
    actor, brace = group('actor', 26), group('brace', 32)
    choose = lambda: audit.choose(base+actor+brace)
    brace[0]['task_pass'] = False
    assert choose() == 'actor'
    actor[25]['task_pass'] = False
    assert choose() is None
    actor, brace = group('actor', 27), group('brace', 28)
    assert choose() == 'brace'
    actor[27]['task_pass'] = True
    assert choose() == 'actor'
    actor[3]['final_ticks'] = 109
    assert choose() == 'brace'
    actor[3]['final_ticks'] = 110
    actor[22]['pitch'] = 7.
    assert choose() == 'brace'
    brace[31]['safe'] = False
    assert choose() == 'actor'
    actor[30]['verified'] = False
    assert choose() is None
    brace[-1]['condition'] = 0
    with pytest.raises(ValueError):
        choose()


REF = {'joints': np.zeros(12)}
START = 380


def trace():
    k = 420
    stages = np.full(k+1, 'zero', dtype='<U10')
    stages[START:START+12] = 'place_FL'
    sensed = np.zeros((k+1, 52))
    sensed[:, 3] = .15
    support = np.zeros((k+1, 6))
    support[:, 0] = np.arange(k+1)
    support[:, [1, 4]] = -1.
    support[:, 2] = .15
    support[START:START+12, 1] = 0.
    support[START:START+12, 4] = 3.
    support[START:START+12, 5] = [.00, .01, .02, .03, .03, .03, .03, .03, .02, .01, .0, .0]
    writes = np.zeros((k, 19))
    writes[:, :2] = 1.
    rows = np.zeros((k+1, 59))
    rows[:, 10:14] = 30.
    return dict(rows=rows, write=writes, stages=stages, domain_sensed=sensed, brace_trace=support,
                lead_trace=np.zeros((k+1,21)), arm0=[0], stand=np.full(12, .06), mu=[.8],
                history0=[0], servo_gain=[1], domain_mass=[20], domain_live_links=[0],
                domain_gyro_noise=np.zeros((k+1, 3)), arm_target=np.zeros((k, 12)), fault='')


def test_support_timing_diagonal_and_delivery():
    z = trace()
    checks = audit.brace_audit(z, REF, 352)
    assert checks['brace_start'] == START+1 and checks['brace_ticks'] == 9
    assert checks['brace_peak_rad'] == .03 and checks['brace_slew_rad'] == pytest.approx(.01)
    assert audit.release_metrics(z, 352)['diagonal_low_ticks'] == 0
    z['rows'][START, 13] = 0.
    assert audit.release_metrics(z, 352)['diagonal_low_ticks'] == 1
    z['stand'][9:] = .01
    with pytest.raises(ValueError, match='Excess'):
        audit.brace_audit(z, REF, 352)


@pytest.mark.parametrize('tick,column,value', [
    (0, 0, 1.), (0, 1, 1.), (0, 2, .25), (0, 3, .25), (2, 4, 2.), (1, 5, .03),
    (2, 5, .031), (0, 5, .001), (7, 5, .025), (11, 5, -.01), (4, 5, np.nan)])
def test_reject_inconsistent_support_trace(tick, column, value):
    z = trace()
    z['brace_trace'][START+tick, column] = value
    with pytest.raises((ValueError, AssertionError)):
        audit.brace_audit(z, REF, 352)


@pytest.mark.parametrize('mode', study.MODES)
def test_score_preserves_real_identity_and_checks_all_estimate_ticks(tmp_path, monkeypatch, mode):
    c = study.variant(controls()[0], mode)
    z = trace()
    if mode == 'actor':
        z.pop('brace_trace')
    forecast = z['lead_trace']
    k = np.arange(len(forecast))
    forecast[:, :3] = np.c_[k, np.maximum(0, k-2), k >= 2]
    forecast[:, 6] = z['domain_sensed'][:, 3]
    path = tmp_path/'trial.npz'

    def rate(file, actual, lane, sha, stand, policy, freeze):
        assert actual == c and policy == mode
        return dict(n=c['n'], ticks=c['n']+220, rx=97., ry=97., rw=101., initial=True,
                    independent=True, fault='', audited=True, recovery=0, reposition=0,
                    roll=5., pitch=4., max_air_s=.01)

    monkeypatch.setattr(audit, 'rate', rate)
    np.savez(path, **z)
    result = audit.score(path, c, 'braceX', 'sha', REF)
    assert result['projected_ticks'] == len(k)-2
    assert result['tracking'] and result['safe']
    forecast[2, 2] = 0
    np.savez(path, **z)
    with pytest.raises(AssertionError):
        audit.score(path, c, 'braceX', 'sha', REF)


def test_previous_both_must_be_identical_through_first_changed_command(tmp_path):
    a, b = tmp_path/'both.npz', tmp_path/'candidate.npz'
    original = controls()[0]
    old = study.lead.variant(original, 'both')
    new = study.variant(original, 'brace')
    x = trace()
    x.pop('brace_trace')
    np.savez(a, case=json.dumps(old), **x)
    z = trace()
    z['write'][START+1, 16:19] = .01
    z['rows'][START+2:, 2] = .001
    def compare():
        np.savez(b, case=json.dumps(new), **z)
        return audit.compare(a, b, new, REF, against_both=True)
    p = compare()
    assert p['first_write_change'] == START+1 and p['first_state_change'] == START+2
    z['write'][START+1, 7] = 1.e-4
    with pytest.raises(AssertionError):
        compare()
    z['write'][START+1, 7] = 0.
    z['rows'][START+1, 2] = .001
    with pytest.raises(ValueError, match='divergence'):
        compare()
    z['rows'][START+1, 2] = 0.
    z['brace_trace'][START+1, 5] = 0.
    with pytest.raises(ValueError, match='First support'):
        compare()
    z.pop('brace_trace')
    new = study.variant(original, 'actor')
    assert compare()['activation'] == 376
    z['write'][375, 7] = .1
    with pytest.raises(ValueError, match='before landing'):
        compare()
