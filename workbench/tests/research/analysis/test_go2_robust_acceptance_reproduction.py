"""Synthetic handoff, no physical trial, training, collection or subprocess."""
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance as gate
from workbench.research.analysis import go2_robust_acceptance_registry as reg
from workbench.research.analysis import go2_robust_acceptance_reproduction as audit
from workbench.tests.research.analysis.test_go2_robust_acceptance_boot import _hashes, _store


def _xml(parts=('left', 'right'), marker=''):
    cases = ''.join(f'<testcase classname="copied.test_go2_robust_acceptance_demo" '
                    f'name="test_arm[{p}]">{marker if i == 0 else ""}</testcase>'
                    for i, p in enumerate(parts))
    return f'<testsuites><testsuite>{cases}</testsuite></testsuites>'


def _worker(ctx, job, plan, weights, inputs):
    root = ctx.root/job
    queue = (f'START {job} 2026-12-16T12:00:00+09:00 go2_compound_trial.py '
             f'--boot --plan /trial/plans/{job}.json\nEND {job} 0 2026-12-16T12:00:05+09:00\n')
    _store(root/'logs/queue', queue)
    stored = {name: _store(root/name, data) for name, data in {
        **inputs, **weights, f'plans/{job}.json': json.dumps(plan)}.items()}
    sha = _store(root/'checks/inputs.sha256', _hashes(stored))
    if 'plans/initial.npz' in weights:
        ctx.freeze['files'][job+'/checks/inputs.sha256'] = sha
        ctx.freeze['files'].update({job+'/'+k: v for k, v in stored.items()})
    return stored


def _branch(ctx, role, job, inputs):
    plan = [dict(name=role+str(i), branch=role, train_block=0, robust=dict(mode='context'))
            for i in range(2)]
    stored = _worker(ctx, job, plan, {'plans/initial.npz': b'initial'}, inputs)
    root = ctx.root/job
    buf = BytesIO()
    np.savez(buf, version=3, features=['bias', 'forward'], authority=[.01])
    checkpoint = f'results/{role}-v1.npz'
    outputs = {checkpoint: _store(root/checkpoint, buf.getvalue())}
    for spec in plan:
        for end in ('.npz', '.credit.npz'):
            name = 'results/'+spec['name']+end
            outputs[name] = _store(root/name, name)
    row = dict(batch=0, plan_hash=stored[f'plans/{job}.json'], from_sha256=stored['plans/initial.npz'],
               to_sha256=outputs[checkpoint], trajectories=[dict(name=s['name']) for s in plan])
    timeline = 'results/'+role+'.json'
    outputs[timeline] = _store(root/timeline, json.dumps([row]))
    _store(root/f'logs/{job}.outputs', _hashes(outputs))
    ctx.freeze['files'].update({job+'/'+k: v for k, v in outputs.items()})
    ctx.freeze['training'][role] = job
    ctx.freeze['policies'][role] = dict(checkpoint=job+'/'+checkpoint)


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    repo, root = tmp_path/'checkout', tmp_path/'demo'
    research = repo/'workbench/research'
    monkeypatch.setattr(audit.boot, 'RESEARCH', research)
    _store(repo/'workbench/tests/research/analysis/test_go2_robust_acceptance_demo.py',
           "@pytest.mark.parametrize('side', ['left', 'right'])\ndef test_arm(side): pass\n")
    _store(root/'acceptance/tests.xml', _xml())
    _store(root/'acceptance/records.json', '[{}]')
    _store(root/'jg05/plans/jg05.json', '[{}]')
    _store(root/'manifest.json', json.dumps(dict(audit.SETUP, training_seeds=[1, 2])))
    sources = (*audit.boot.SOURCES, 'go2_compound_finish.py', 'go2_repair_finish.py',
               *(f'go2_robust_{k}.py' for k in
                 ('actor', 'control', 'context', 'binary', 'train', 'reward', 'routes')))
    inputs = {'src/'+n: n for n in sources}
    for name in sources:
        _store(research/'experiments'/name, name)
    inputs[audit.boot.LAUNCHER] = 'launcher'
    _store(research/'support'/audit.boot.LAUNCHER, 'launcher')
    inputs['src/home_gait/loaded_stand.npz'] = 'stand'
    pins = {'stand.npz': _store(root/'stand.npz', 'stand'), 'acceptance/scorers.json': 'a'*64}
    freeze = dict(selected='dr-1', training={}, policies={}, files=pins, stand='stand.npz')
    cases = [dict(id='demo'+k, split='C_old', group='F', condition=dict(key=k), key=k,
                  roles=['candidate']) for k in reg.COMPOUND]
    plan = dict(seeds=[1, 2], teacher=False, cases=cases)
    ctx = SimpleNamespace(root=root, plan=plan, freeze=freeze, scores={},
                          plan_hash='c'*64, freeze_hash='d'*64)
    for i, role in enumerate(reg.branches(plan)):
        _branch(ctx, role, f'job{i}', inputs)
    candidate = dict(freeze['policies']['dr-1'], id='e'*64)
    freeze['policies']['candidate'] = candidate
    cp = candidate['checkpoint']
    actor = dict(mode='context', sha256=pins[cp], path='/trial/plans/demo.npz')
    spec = dict(name='demoWQ--candidate', key='WQ', path='D2', robust=actor,
                evidence=dict(freeze=candidate['id']))
    _worker(ctx, 'walk', [spec], {'plans/demo.npz': (root/cp).read_bytes()}, inputs)
    ctx.scores['demoWQ', 'candidate'] = dict(path='walk/results/demoWQ--candidate.npz',
                                            status='PASS', sha256='f'*64)
    return ctx


def _submit(ctx, change=None):
    data = audit.contract(ctx, {})
    if change:
        change(data)
    commands = [*data['commands'], data['example']['command'],
                *(t['command'] for t in data['training'].values())]
    guide = data['bundle']+' acceptance/reproduction.json\n```bash\n'+'\n'.join(commands)+'\n```\n'
    data['REPRODUCE.md'] = _store(ctx.root/'REPRODUCE.md', guide)
    data['manifest.json'] = reg.fingerprint(ctx.root/'manifest.json')
    _store(ctx.root/'acceptance/reproduction.json', json.dumps(data))


def test_handoff_reconstructs_ordered_prefix_and_both_command_types(handoff):
    _submit(handoff)
    out = audit.reproduction(handoff)
    assert out.passed and 'walk/checks/inputs.sha256' in out.files
    data = out.measurements
    assert data['example']['command'].endswith('--boot --plan /trial/plans/walk.json')
    assert len(data['training']) == 4 and data['interface']['authority'] == [.01]
    assert data['training']['dr-1']['batches'][0]['trajectories'] == ['dr-10', 'dr-11']
    assert len(data['tests']['cases']) == 2 and data['tests']['failed'] == []


@pytest.mark.parametrize('field', ['order', 'command', 'normalization', 'plan', 'bundle', 'actor'])
def test_changed_claim_and_matching_guide_cannot_override_raw_handoff(handoff, field):
    def edit(data):
        if field == 'order':
            data['training']['dr-1']['batches'][0]['trajectories'].reverse()
        elif field == 'command':
            data['example']['command'] = 'bash archived-source.sh'
        elif field == 'normalization':
            data['interface']['features'].reverse()
        elif field == 'plan':
            data['plan_sha256'] = '9'*64
        elif field == 'actor':
            data['selected'] = 'nominal-1'
        else:
            data['bundle'] = '0'*64

    _submit(handoff, edit)
    assert gate._attempt(audit.reproduction, handoff)['status'] == 'INCOMPLETE'


@pytest.mark.parametrize('path', ['job0/logs/job0.outputs', 'job0/src/go2_robust_actor.py',
                                  'job2/plans/initial.npz', 'walk/plans/demo.npz',
                                  'job3/logs/queue', 'job1/results/dr-1.json', 'REPRODUCE.md',
                                  'jg05/plans/jg05.json'])
def test_missing_restart_or_example_material(handoff, path):
    _submit(handoff)
    (handoff.root/path).unlink()
    assert gate._attempt(audit.reproduction, handoff)['status'] == 'INCOMPLETE'


@pytest.mark.parametrize('xml', [_xml(('left',)), _xml(('left', 'left')),
                                 _xml(marker='<skipped/>'), '<testsuites>'])
def test_verifier_tests_require_each_parameter(handoff, xml):
    _store(handoff.root/'acceptance/tests.xml', xml)
    with pytest.raises(ValueError):
        audit.contract(handoff, {})


def test_reported_failure_preserves_actual_test_name(handoff):
    _store(handoff.root/'acceptance/tests.xml', _xml(marker='<failure/>'))
    _submit(handoff)
    out = audit.reproduction(handoff)
    assert not out.passed
    assert out.measurements['tests']['failed'] == ['test_go2_robust_acceptance_demo.test_arm[left]']
