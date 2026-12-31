"""Synthetic matched trial checks for three-axis braking, without a simulator."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_tripod_trials as audit
from workbench.research.experiments import go2_tripod_trials as study


def baselines():
    cases = []
    for i, group in enumerate(('V3', 'N-V3', 'N-fresh-0', 'N-fresh-1')):
        for j, key in enumerate(study.KEYS):
            condition = group+'-'+key
            cases.append(dict(condition=condition, key=key, name=condition+'-base', group='V',
                              path='D2', finish=True, scales=[1.1, 1.1, 1.05], mu=.96+.01*i,
                              cmd=[.4, .175 if key[1]=='A' else -.175, .4 if key[2]=='Q' else -.4],
                              n=350+j+i, event_stop=dict(mode='transfer', power=4.5)))
    return cases


def test_profile_only_changes_event_and_name():
    before = baselines()
    for c in before:
        after = study.variant(c)
        assert after['event_stop'].pop('three_axis') == 'capture'
        assert after == dict(c, name=c['condition']+'-capture')
        assert c['event_stop'] is not after['event_stop']
    assert before == baselines()
    for change in (dict(key='WA'), dict(tail=225), dict(path='D0'), dict(observation_lead='actor'),
                   dict(event_stop={'three_axis': 'mate'}), dict(switch=[])):
        with pytest.raises(ValueError):
            study.variant(dict(before[0], **change))


def test_reserve_changes_friction_and_release_at_simulator_precision():
    previous = baselines()
    fresh = study.reserve(previous)
    assert fresh == study.reserve(previous)
    for key in study.KEYS:
        pair = [item for item in fresh if item['key'] == key]
        assert len(pair) == 2 and {t['n']%2 for t in pair} == {0, 1}
        assert [t['cmd'] for t in pair] == [t['cmd'] for t in previous[8:] if t['key']==key]
    applied = lambda items: {np.float32(.8*x['mu']) for x in items}
    assert len(applied(fresh)) == len({t['n'] for t in fresh}) == 8
    assert not applied(previous) & applied(fresh)
    assert not {t['n'] for t in previous} & {t['n'] for t in fresh}
    previous[0]['mu'] = fresh[0]['mu']+1.e-12
    with pytest.raises(ValueError, match='precision'):
        study.reserve(previous)


def test_validation_is_pinned_to_development_and_reserved_controls(tmp_path, monkeypatch):
    refs = [SimpleNamespace(case=c, sha256='hash') for c in baselines()]
    monkeypatch.setattr(study, 'controls', lambda root: refs)
    _, dev, fresh = study.register(tmp_path, create=True)
    root = tmp_path/'capture'
    checks = root/'checks'
    assert len(dev) == 16 and not (root/'plans/captureTest.json').exists()
    checks.joinpath('development.csv').write_text('prior')
    decision = dict(chosen='capture', registration=study.digest(checks/'registration.json'),
                    measurements=study.digest(checks/'development.csv'))
    study.immutable(checks/'candidate.json', decision, create=True)
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh, None, create=True)
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh[:-1], 'capture', create=True)
    rows = study.validation(tmp_path, fresh, 'capture', create=True)
    assert len(rows) == 16
    for c in fresh:
        assert c in rows and study.variant(c) in rows
    checks.joinpath('development.csv').write_text('changed')
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh, 'capture')


def test_validation_plan_can_be_added_without_changing_development_inputs(tmp_path, monkeypatch):
    index = tmp_path/'checks/inputs.sha256'
    index.parent.mkdir()
    plan = tmp_path/'plans/captureTest.json'
    plan.parent.mkdir()
    source = tmp_path/'source'
    source.write_text('controller')
    item = study.digest(source)+'  source\n'
    index.write_text(item)
    monkeypatch.setattr(audit, 'INPUTS', study.digest(index))
    audit.verify_inputs(tmp_path)
    plan.write_text('[]')
    index.write_text(study.digest(plan)+'  plans/captureTest.json\n'+item)
    audit.verify_inputs(tmp_path)
    source.write_text('different controller')
    with pytest.raises(ValueError, match='Changed input'):
        audit.verify_inputs(tmp_path)


def archive(c):
    n = c['n']
    k = n+220
    r = np.zeros((k+1, 59))
    r[:n, 56:] = c['cmd']
    w = np.zeros((k, 19))
    w[:, 0] = 1.
    w[n+24:, 1] = 1.
    trace = np.zeros((k, 39))
    trace[:, :3] = np.array(c['cmd'])*c['scales']
    trace[n:, :3] *= np.maximum(0., 1.-np.arange(220)[:, None]/24.)**4.5
    source = np.zeros((k, 7))
    source[:, 0] = 2
    return dict(case=json.dumps(c), mu=np.full(4, .8*c['mu']), rows=r, write=w,
                trace=trace, source=source, entry=n+24, arm0=[0], history0=[0], stand=[0], fault='')


def test_three_axes_must_reach_zero_together_by_tick_24():
    c = baselines()[0]
    n = c['n']
    z = archive(c)
    assert audit.ramp(z, c)['scale_at_24'] == 0.
    z['trace'][n:n+25, :3] = np.array(c['cmd'])*c['scales']*(1-(np.arange(25)[:, None]/24.)**4)**4.5
    assert audit.ramp(z, c)['scale_at_6'] > .9
    z['trace'][n+24, :3] = z['trace'][n+23, :3]
    with pytest.raises(ValueError, match='24 ticks'):
        audit.ramp(z, c)


@pytest.mark.parametrize('change', ['early', 'reaccelerate', 'yaw', 'owner', 'friction', 'nan'])
def test_reject_invalid_brake_or_command(change):
    c = baselines()[0]
    n = c['n']
    z = archive(c)
    if change == 'early':
        z['write'][n+23, 1] = 1.
    elif change == 'reaccelerate':
        z['trace'][n+7, :3] = z['trace'][n+2, :3]
    elif change == 'yaw':
        z['trace'][n+2, 2] = 0.
    elif change == 'owner':
        z['source'][n+9, 0] = 1.
    elif change == 'friction':
        z['mu'][3] = .7
    else:
        z['trace'][n+7, 0] = np.nan
    with pytest.raises(ValueError):
        audit.ramp(z, c)


def test_output_and_state_may_change_only_after_modified_request(tmp_path):
    c = baselines()[0]
    n = c['n']
    candidate = study.variant(c)
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    np.savez(a, **archive(c))
    trial = archive(candidate)
    trial['trace'][n+1:n+24, :3] *= 1.01
    trial['write'][n+2, 7] = .5
    trial['rows'][n+3:, 2] = .002
    np.savez(b, **trial)
    change = audit.compare(a, b, candidate)
    assert change['first_request_change'] == n+1 and change['first_motor_change'] == n+2
    assert change['first_state_change'] == n+3
    trial['rows'][n+2, 1] = .001
    np.savez(b, **trial)
    with pytest.raises(ValueError, match='State changed'):
        audit.compare(a, b, candidate)
    trial['write'][n-1, 7] = .2
    np.savez(b, **trial)
    with pytest.raises(AssertionError):
        audit.compare(a, b, candidate)


def outcomes(mode, passing):
    return [dict(condition=c['condition'], key=c['key'], mode=mode, verified=True,
                 task_pass=i < passing, safe=i < passing)
            for i, c in enumerate(baselines())]


def test_gate_checks_previous_successes_and_even_unsuccessful_trials():
    base = outcomes('base', 12)
    after = outcomes('capture', 16)
    assert audit.choose(base+after) == 'capture'
    after[3]['task_pass'] = False
    assert audit.choose(base+after) is None
    after[3]['task_pass'] = True
    after[15]['task_pass'] = False
    assert audit.choose(base+after) == 'capture'
    after[15]['safe'] = False
    assert audit.choose(base+after) is None
    after[15].update(safe=True, verified=False)
    assert audit.choose(base+after) is None
    with pytest.raises(ValueError):
        audit.choose(base+after[:-1])
    after[-1]['condition'] = after[-2]['condition']
    with pytest.raises(ValueError):
        audit.choose(base+after)
