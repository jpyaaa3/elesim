from collections import Counter
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_lead_scope as audit
from workbench.research.experiments import go2_lead_scope as study
from workbench.research.experiments.go2_compound_domains import HOME
from workbench.research.experiments.go2_lead_admission import admission


def historical_cases():
    return [dict(name='N-delay-'+d+'-D2-'+key, condition='N-random-'+d+'-'+key,
                 domain=d, key=key, group='X', path='D2', delay=2, n=375, mu=1., gain=1.,
                 gyro_sigma=.004, noise_seed=123, seed=234)
            for d in study.lead.DOMAINS for key in study.lead.KEYS]


def test_complement_independent_draws_cover_every_command():
    old = study.lead.reserve({'accepted': True}, [])
    before = json.dumps(old)
    dev = historical_cases()
    new = study.complement(old, [1.], dev)
    assert new == study.complement(old, [1.], dev)
    assert json.dumps(old) == before
    assert len(new) == len({c['n'] for c in new} - {c['n'] for c in old}) == 16
    assert Counter(c['key'] for c in old+new) == {k: 4 for k in study.lead.KEYS}
    assert len({(c['domain'], c['key']) for c in old+new}) == 32
    for c, x in zip(old, new, strict=True):
        assert x['key'][0] == c['key'][0] and x['key'][1] != c['key'][1]
        assert x['delay'] == 2 and x['path'] == 'D2' and 'observation_lead' not in x
        assert x['domain'] == c['domain'] and x['pose'] == c['pose'] and x['dynamic'] == c['dynamic']
        assert bool(x['push']) == x['domain'].startswith('X')
        for k in ('mu', 'gain', 'seed', 'gyro_sigma', 'noise_seed'):
            assert x[k] != c[k]
    with pytest.raises(ValueError, match='friction'):
        study.complement(old, [new[0]['mu']+1.e-12], dev)


def test_each_lane_runs_one_plant_and_only_the_candidate_uses_admission():
    history = historical_cases()
    probes = study.parity_cases(history)
    assert {k: len(v) for k, v in probes.items()} == {'scopeDevX': 2, 'scopeDevH3': 1, 'scopeDevH4': 1}
    assert tuple(c['domain']+'-'+c['key'] for v in probes.values() for c in v) == study.PARITY
    old = study.lead.reserve({'accepted': True}, [])
    new = study.complement(old, [], history)
    batches = dict(study.pairs(old, new))
    assert {k: len(v) for k, v in batches.items()} == {'scopeCheckX': 32, 'scopeCheckH3': 16, 'scopeCheckH4': 16}
    for lane, items in batches.items():
        assert all(c['domain'].startswith(lane.removeprefix('scopeCheck')) for c in items)
        for first, second in zip(items[::2], items[1::2], strict=True):
            c, trial = (first, second) if 'observation_lead' in second else (second, first)
            assert trial == dict(c, name='scope-'+c['name'], observation_lead='admit')
    for extras in ({'delay': 1}, {'path': 'D0'}, {'observation_lead': 'both'}, {'diagnostic': 'both'}):
        with pytest.raises(ValueError):
            study.admit(dict(old[0], **extras))


def encoder(dof=None):
    q = np.r_[np.repeat(HOME, (1, 1, 5, 5)), .03, -.03]
    if dof is not None:
        q[dof] += .002 if dof == 0 else .016
    packet = dict(arm_joint_names=np.array(audit.ARM+['j_gripper_base_claw_left', 'j_gripper_base_claw_right']),
                  arm0=q, admission=admission(q))
    if packet['admission'][0]:
        packet['lead_trace'] = np.zeros((1, 21))
    return packet


@pytest.mark.parametrize('dof', [None, *range(12)])
def test_admission_from_measured_arm_only_and_trace_consistency(dof):
    z = encoder(dof)
    z['case'] = 'wrong profile, command and seed'
    assert audit.decision(z, recorded=True)['enabled'] == (dof is None)
    if dof is None:
        del z['lead_trace']
    else:
        z['lead_trace'] = []
    with pytest.raises(ValueError, match='forecast path'):
        audit.decision(z, recorded=True)


def test_reject_invalid_clocks_decision_record_and_encoder_layout():
    z = encoder()
    with pytest.raises(ValueError, match='reference'):
        audit.decision(z, recorded=False)
    for bad in (np.ones(3), z['admission'].astype(np.float32), np.ones(2)):
        with pytest.raises(ValueError, match='arm0'):
            audit.decision(dict(z, admission=bad), recorded=True)
    with pytest.raises(ValueError, match='encoder order'):
        audit.decision(dict(z, arm_joint_names=z['arm_joint_names'][::-1]), recorded=True)


def test_equivalence_covers_all_physical_outputs_and_ignores_wall_clocks():
    a = {name: np.arange(5) for name in audit.PHYSICAL}
    a.update(wall=1., lead_trace=np.ones((2, 21)))
    b = dict(a, wall=2.)
    assert audit.exact(a, b) == []
    for key in (*audit.PHYSICAL, 'lead_trace'):
        assert audit.exact(a, dict(b, **{key: b[key]+1})) == [key]
    del b['lead_trace']
    assert audit.exact(a, b) == ['lead_trace']


def test_a_gain_never_overrides_losses_unsafe_trials_or_failed_replays():
    cases = historical_cases()
    pairs = [dict(domain=c['domain'], key=c['key'], task_pass='retained', base_verified=True,
                  base_safe=True, trial_safe=True, trial_verified=True) for c in cases]
    probes = [dict(case=name, identical=True, safe=True, verified=True) for name in study.PARITY]
    assert not audit.allowed(pairs, probes)
    pairs[0].update(task_pass='gained')
    assert audit.allowed(pairs, probes)
    for changes in ({'task_pass': 'lost'}, {'trial_safe': False}, {'trial_verified': False}):
        assert not audit.allowed(pairs[:-1]+[dict(pairs[-1], **changes)], probes)
    for field in ('identical', 'safe', 'verified'):
        assert not audit.allowed(pairs, probes[:-1]+[dict(probes[-1], **{field: False})])
    with pytest.raises(ValueError, match='Incomplete'):
        audit.allowed(pairs, probes[:-1])
    with pytest.raises(ValueError, match='Incomplete'):
        audit.allowed(pairs[:-1]+[pairs[0]], probes)


def test_validation_cannot_open_a_changed_or_unapproved_screen(tmp_path):
    out = tmp_path/'scope'
    checks = out/'checks'
    checks.mkdir(parents=True)
    (out/'plans').mkdir()
    original = study.lead.reserve({'accepted': True}, [])
    new = study.complement(original, [], historical_cases())
    evidence = {}
    for key, report in [('pairs', 'development-pairs.csv'), ('parity', 'equivalence.csv'),
                        ('registration', 'registration.json')]:
        f = checks/report
        f.write_text(report)
        evidence[key] = study.digest(f)
    for chosen in (None, 'both'):
        (checks/'candidate.json').write_text(json.dumps(dict(evidence, chosen=chosen)))
        with pytest.raises(ValueError):
            study.validation(tmp_path, original, new, create=True)
    assert not list((out/'plans').iterdir())
    (checks/'candidate.json').write_text(json.dumps(dict(evidence, chosen='admit')))
    study.validation(tmp_path, original, new, create=True)
    (checks/'equivalence.csv').write_text('changed')
    with pytest.raises(ValueError):
        study.validation(tmp_path, original, new)
