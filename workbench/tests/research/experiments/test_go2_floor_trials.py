"""Fresh 20 ms X cases, paired commands and gated validation plans."""
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_floor_trials as study


def cases():
    return [dict(key=k, domain=d, delay=2, path='D2', group='X', timed_settle=True,
                 name='settle-'+d+k, condition='original-'+d+k, observation_lead='admit',
                 pose='capture' if d == 'X1' else 'home', dynamic=d == 'X2', n=356, seed=9,
                 noise_seed=19, gain=1., mu=.97, gyro_sigma=.004, push=.24, scales=[1.1, 1.1, 1.])
            for d in study.DOMAINS for k in study.KEYS]


def test_distinct_draws_and_counterbalanced_exact_pairs():
    old = cases()
    history = {d+'-'+k: [352, 353, 354] for d in study.DOMAINS for k in study.LATERAL}
    saved = json.dumps(old)
    fresh = study.reserve(old, history)
    assert fresh == study.reserve(old, history) and json.dumps(old) == saved
    assert {(c['domain'], c['key']) for c in fresh} == {
        (d, k) for d in study.DOMAINS for k in ('AQ', 'AE', 'DQ', 'DE')}
    assert len({c['n'] for c in fresh} - {352, 353, 354, 356}) == 8
    for field in ('noise_seed', 'seed', 'mu', 'gain', 'gyro_sigma', 'push'):
        assert len({c[field] for c in fresh} - {c[field] for c in old}) == 8
    batch = list(study.paired(fresh))
    for i, base in enumerate(fresh):
        offset = 2*i+i % 2
        assert batch[offset] == base
        assert batch[offset ^ 1] == dict(base, name='floor-'+base['name'], floor_return=True)
        assert base['delay'] == 2 and base['timed_settle'] is True
        assert base['dynamic'] == (base['domain'] == 'X2')
        assert base['pose'] == ('capture' if base['domain'] == 'X1' else 'home')
        assert .93 <= base['mu'] <= 1.07 and .24 <= base['push'] <= .5
    for field in ('mu', 'gain', 'gyro_sigma', 'push'):
        repeated = np.nextafter(fresh[0][field], np.inf)
        with pytest.raises(ValueError, match=field):
            study.reserve(old, {**history, field: [repeated]})


@pytest.mark.parametrize('change', [
    dict(timed_settle=False), dict(floor_return=False), dict(delay=1), dict(domain='H3'),
    dict(key='W'), dict(path='D0'), dict(observation_lead='both'), dict(group='H')])
def test_reject_invalid_reference(change):
    with pytest.raises(ValueError, match='reference'):
        study.corrected(dict(cases()[0], **change))


def test_holdout_plan_requires_the_pinned_choice_and_original_order(tmp_path):
    out = tmp_path/'floor'
    checks = out/'checks'
    checks.mkdir(parents=True)
    (out/'plans').mkdir()
    fresh = study.reserve(cases(), {})
    study.immutable(checks/'reserved.json', list(study.paired(fresh)), create=True)
    decision = dict(chosen=None)
    for key, file in [('measurements', 'development.csv'), ('pairs', 'development-pairs.csv'),
                      ('registration', 'registration.json')]:
        (checks/file).write_text(file)
        decision[key] = study.digest(checks/file)
    choice = checks/'candidate.json'
    choice.write_text(json.dumps(decision))
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh, create=True)
    choice.write_text(json.dumps(dict(decision, chosen='floor_return')))
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh[::-1], create=True)
    assert not list((out/'plans').iterdir())
    study.validation(tmp_path, fresh, create=True)
    assert (out/'plans/floorTest.json').read_bytes() == (checks/'reserved.json').read_bytes()
    (checks/'development-pairs.csv').write_text('changed')
    with pytest.raises(ValueError):
        study.validation(tmp_path, fresh)
