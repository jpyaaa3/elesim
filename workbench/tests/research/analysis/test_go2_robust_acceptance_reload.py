"""Offline reload tests with hand-specified sensor, option and motor histories."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance as gate
from workbench.research.analysis import go2_robust_acceptance_registry as reg
from workbench.research.analysis import go2_robust_acceptance_reload as audit
from workbench.research.experiments import go2_robust_context as policy
from workbench.research.experiments.go2_compound_matrix import velocity
from workbench.tests.research.analysis.test_go2_robust_acceptance_sensors import _arm_record


def _raw(item, bundle, sha):
    # The synthetic actor has only one positive launch coefficient. There
    # are no loaded feet, so no feedback basis can act after the release.
    n, key = 4, item['key']
    k = n+220
    x, y, yaw = velocity(key)
    rows = np.zeros((k+1, 59))
    rows[:, 0] = np.arange(k+1)
    rows[:n, 56:] = [x, y, yaw]
    ticks = np.arange(k)
    writes = np.zeros((k, 19))
    writes[:, 0] = 1.
    writes[n+24:, 1] = 1.
    phase = np.where(ticks < n, 'walk', np.where(ticks < n+24, 'decel', 'hold'))
    targets = np.zeros((k, 50))
    targets[:, :2] = np.c_[ticks, writes[:, 1]]
    active = int(key.startswith('W'))
    if active:
        j = 9 if yaw > 0. else 8
        targets[2:4, [2+j, 14+j, 38+j]] = -.01
        writes[2:4, 12 if j == 9 else 9] = -.2
    f = np.zeros(len(policy.FEATURES))
    f[:6] = [1., x > 0, x < 0, y != 0, 1., np.sign(yaw*y)]
    f[8:10] = [-1., -min(1., (x*x+y*y)/.16)]
    index = np.full((k//2, 7), -1, int)
    index[1, 0] = 0
    spec = dict(mode='context', path='/trial/plans/model.npz', sha256=sha)
    c = dict(item['condition'], path='D2', name=item['id']+'--candidate', robust=spec)
    return dict(**_arm_record(), case=json.dumps(c), case_id=item['id'], role='candidate',
                plan_hash='a'*64, freeze=bundle, policy_sha256=sha, rl_checkpoint=sha,
                rl_updates=1, fault='', rows=rows, write=writes, stages=np.r_[phase, ['hold']],
                robust_targets=targets, robust_phase=phase, robust_policy_raw=targets[:, 2:14],
                robust_feedback=np.c_[rows[:-1, 56:], np.zeros((k, 49))],
                rl_options=np.r_[2., 0., active, active, 1., 0., 0., f][None], rl_index=index,
                rl_arm_source=np.zeros((k, 24)), rl_sensors=np.c_[ticks, ticks, np.zeros((k, 24))],
                rl_clock=np.repeat(ticks[:, None], 4, axis=1))


def fixture(root, *, modify=lambda z: None, changed_init=False, wrong_source=False):
    for directory in ('acceptance', 'job/plans', 'job/results'):
        (root/directory).mkdir(parents=True)
    branch = 'dr-1216201'
    initial = 'job/plans/initial.npz'
    checkpoint = f'job/results/{branch}-v1.npz'
    log = f'job/results/{branch}.json'
    zero = np.zeros(policy.SHAPE)
    w, v = zero.copy(), zero.copy()
    w[0, 0], v[-1, 0] = 1., .5
    init = policy.save(root/initial, w if changed_init else zero, zero)
    sha = policy.save(root/checkpoint, w, v, updates=1)
    (root/log).write_text(json.dumps([dict(batch=0, from_sha256=init, to_sha256=sha)]))
    np.savez(root/'stand.npz', feet=np.zeros((4, 3)), body=np.zeros(3), rpy=np.zeros(3))
    cases = [dict(id=f'F{i}-D2-{key}', split='C_old', group='F', key=key, roles=['candidate'],
                  condition=dict(n=4, key=key)) for i in (2, 1) for key in reg.COMPOUND]
    plan = dict(cases=cases)
    (root/'acceptance/registered.json').write_text(json.dumps(plan))
    sources = reg.scoring_sources()
    if wrong_source:
        sources['experiments/go2_robust_actor.py'] = '0'*64
    (root/'acceptance/scorers.json').write_text(json.dumps(sources))
    files = {name: reg.fingerprint(root/name) for name in (
        initial, checkpoint, log, 'stand.npz', 'acceptance/registered.json', 'acceptance/scorers.json')}
    pack = dict(files=[checkpoint], checkpoint=checkpoint, id=reg.policy_id(files, [checkpoint]))
    freeze = dict(files=files, stand='stand.npz', selected=branch, training={branch: 'job'},
                  policies={'candidate': pack, branch: pack})
    frozen = root/'acceptance/freeze.json'
    frozen.write_text(json.dumps(freeze))
    ctx = gate.Context(root, plan, freeze, 'a'*64, reg.fingerprint(frozen))
    for item in cases[8:]:
        raw = _raw(item, pack['id'], sha)
        modify(raw)
        path = root/(item['id']+'--candidate.npz')
        np.savez(path, **raw)
        slot = item['id'], 'candidate'
        ctx.paths[slot] = path
        ctx.scores[slot] = dict(status='PASS', path=path.name, sha256=reg.fingerprint(path))
    return ctx


def test_fresh_interpreter_replays_first_registered_input_per_direction(tmp_path):
    ctx = fixture(tmp_path)
    result = audit.reload(ctx)
    m = result.measurements
    assert result.passed and m['child'] != m['parent'] == os.getpid()
    assert m['weights']['updates'] == 1 and m['weights']['mode'] == 'context'
    assert m['weights']['initial'] in result.files
    assert [t['id'] for t in m['trials']] == ['F1-D2-'+k for k in reg.COMPOUND]
    assert all(t['brake_ticks'] == 220 and t['max_error'] == 0. for t in m['trials'])
    assert all(reg.SHA256.fullmatch(t['brake_sha256']) for t in m['trials'])
    assert set(ctx.freeze['files']) <= result.files.keys()
    reg.digest(m)


@pytest.mark.parametrize('change', [
    dict(changed_init=True), dict(wrong_source=True),
    dict(modify=lambda z: z['robust_policy_raw'].__setitem__((150, 0), .01)),
    dict(modify=lambda z: z['write'].__setitem__((223, 7), .01)),
    dict(modify=lambda z: z.update(fault='truncated')),
    dict(modify=lambda z: z.update(rl_checkpoint='0'*64)),
])
def test_invalid_reload_inputs_stop_before_launch(tmp_path, monkeypatch, change):
    ctx = fixture(tmp_path, **change)
    monkeypatch.setattr(audit, '_fresh_process', lambda *_: pytest.fail('unverified input'))
    assert gate._attempt(audit.reload, ctx)['status'] == 'INCOMPLETE'


def test_missing_representative_cannot_be_replaced_by_a_later_success(tmp_path):
    ctx = fixture(tmp_path)
    ctx.scores['F2-D2-WQ', 'candidate'] = ctx.scores.pop(('F1-D2-WQ', 'candidate'))
    assert gate._attempt(audit.reload, ctx)['status'] == 'INCOMPLETE'


def test_worker_uses_maintained_module_and_independent_pid(monkeypatch):
    monkeypatch.setenv('PYTHONPATH', '/untrusted')
    def fake(args, **kwargs):
        assert args == [audit.sys.executable, '-B', '-m', audit._MODULE, '--worker']
        assert not kwargs['shell'] and kwargs['cwd'] == audit._ROOT
        assert kwargs['env']['PYTHONPATH'].split(os.pathsep) == [
            str(audit._ROOT/'payload/runtime/docker/sim/app'),
            str(audit._ROOT/'payload/runtime/common/protocol')]
        assert json.loads(kwargs['input']) == dict(root='/untrusted')
        return SimpleNamespace(returncode=0, stderr='',
                               stdout=json.dumps(dict(parent=os.getpid(), pid=os.getpid())))
    monkeypatch.setattr(audit.subprocess, 'run', fake)
    with pytest.raises(ValueError, match='independent interpreter'):
        audit._fresh_process(dict(root='/untrusted'))
