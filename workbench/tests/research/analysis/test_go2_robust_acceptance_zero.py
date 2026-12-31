"""Synthetic paired launch records only. No experiment or policy generation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance_boot as boot
from workbench.research.analysis import go2_robust_acceptance_registry as reg
from workbench.research.analysis import go2_robust_acceptance_zero as audit
from workbench.tests.research.analysis.test_go2_robust_acceptance_boot import (
    _hashes, _startup, _store,
)


def _signals(case, tags, abort):
    n = case['n']
    k, entry = n+(29 if abort else 220), n+24
    t = np.arange(k)
    rows = np.zeros((k+1, 59))
    rows[:, 0] = np.arange(k+1)
    rows[:, 3] = .3
    rows[:, 9] = 1
    rows[:, 10:14] = 30
    rows[:n, 56:] = [.8, 0., .8]
    w = np.zeros((k, 19))
    w[:, 0] = 1
    w[entry:, 1] = 1
    w[:entry, 7:] = .5
    targets = np.zeros((k, 50))
    targets[:, :2] = np.c_[t, w[:, 1]]
    targets[:entry, 26:] = .025
    trace = np.zeros((k, 39))
    trace[:n, :3] = rows[:n, 56:]
    trace[n:entry, :3] = (1.-np.arange(24)[:, None]/24.)*rows[n-1, 56:]
    trace[:entry, 3:27] = .5
    phase = np.where(t < n, 'walk', np.where(t < entry, 'decel', 'hold'))
    data = dict(tags, case=json.dumps(case), boot=True, rows=rows, write=w, trace=trace,
                attempts=[], boundary=np.zeros(3), prep=np.zeros(5), solver_meta='{}', fault='',
                source=np.tile([2, 0, -1, -1, -1, 0, 0], (k, 1)), knee_z=np.full((k+1, 4), .2),
                pos=np.zeros((k//4+1, 1, 3)), quat=np.zeros((k//4+1, 1, 4)), links=['base'],
                stand=np.zeros(12), arm0=np.zeros(14), arm_dq0=[], arm_log=[], servo_gain=np.ones((4, 12)),
                arm_joint_names=[f'joint_{i}' for i in range(12)]+['claw1','claw2'], motor=[], stride_trace=[],
                entry=entry, history0=np.zeros(237), release_offset=0, held_transfers=0, reordered=0,
                stages=np.r_[np.where(t < n, 'cts', np.where(t < entry, 'zero', 'hold')), ['zero']],
                robust_phase=phase, robust_targets=targets, response_log=[], domain_ticks=k+1,
                robust_feedback=np.c_[rows[:-1, 56:], np.zeros((k, 49))],
                domain_mass=0., domain_force=np.zeros((0, 4)), domain_contacts=np.zeros((0, 3)),
                domain_live_links='{}', mu=np.full(4, .8), setup_seconds=2., ms=np.zeros((k, 5)),
                elapsed_ms=np.full(k, 3.), timing=np.zeros((k, 4)), cycle_ms=np.full(k, 10.), wall=6.)
    if case['robust']['mode'] != 'zero':
        data.update(arm_dq0=np.zeros(12), rl_checkpoint=case['robust']['sha256'], rl_updates=1,
                    rl_sensors=np.c_[t, t, np.zeros((k, 24))], rl_arm_source=np.zeros((k, 24)),
                    rl_options=np.zeros((1, 25)),
                    rl_index=np.zeros(((k+1)//2, 7), int), robust_policy_raw=np.full((k, 12), .003),
                    wall=7., elapsed_ms=np.full(k, 4.))
    return data


def _job(ctx, role, edit, change_config):
    item = ctx.plan['cases'][0]
    job = 'actoroff' if role == 'off' else 'fixed'
    folder = ctx.root/job
    name = item['id']+'--'+role
    plan = 'plans/'+job+'.json'
    case = dict(item['condition'], path='D2', name=name, boot=True, tail=220,
                robust=dict(mode='zero'), event_stop=dict(power=4.5))
    extras = {boot.LAUNCHER: _store(folder/boot.LAUNCHER,
                                    (boot.RESEARCH/'support'/boot.LAUNCHER).read_bytes())}
    if role == 'off':
        policy = ctx.freeze['policies']['off']
        ckpt = policy['checkpoint']
        extras[ckpt] = _store(folder/ckpt, 'synthetic actor bytes')
        case.update(robust=dict(mode='actor', path='/trial/'+ckpt, sha256=extras[ckpt]), ablate='off')
        tags = dict(case_id=item['id'], role=role, plan_hash=ctx.plan_hash,
                    freeze=policy['id'], policy_sha256=extras[ckpt])
        spec = dict(case, evidence=tags.copy())
    else:
        change_config(case)
        spec = case
    launched = {plan: _store(folder/plan, json.dumps([spec]))}
    for script in (*boot.SOURCES, 'go2_robust_control.py'):
        path = 'src/'+script
        launched[path] = _store(folder/path, (boot.RESEARCH/'experiments'/script).read_bytes())
    if role == 'off':
        tags['worker_plan_sha256'] = launched[plan]
    else:
        tags = dict(freeze='', plan_hash=launched[plan])
    data = _signals(case, tags, ctx.abort)
    if role == 'zero':
        edit(data)
    if ctx.abort:
        data.update(fault='body_envelope')
        data['rows'][-1, 3] = .18
        data['rows'][-1, 9] = 0
    path = folder/'results'/(name+'.npz')
    path.parent.mkdir()
    np.savez(path, **data)
    sha = reg.fingerprint(path)
    _store(folder/'logs/queue', f'START {job} 2026-12-16T12:00:00+09:00 go2_compound_trial.py '
           f'--boot --plan /trial/{plan}\nEND {job} 0 2026-12-16T12:10:00+09:00\n')
    _store(folder/'checks/inputs.sha256', _hashes({**extras, **launched}))
    _store(folder/'logs'/(job+'.sha256'), _hashes(launched))
    _store(folder/'logs'/(job+'.outputs'), _hashes({'results/'+path.name: sha}))
    k = len(data['write'])
    lines = _startup(True)+['TRIAL '+str(spec), f"RESULT {name} {k} 8.42 {data['fault']} tilt [0. 0.] "
                           f"stand {data['rows'][-50:, 9].sum()} solve {dict.fromkeys(boot.COUNTERS, 0)} writes [1.]"]
    _store(folder/'logs'/(job+'.log'), '\n'.join(lines)+'\n')
    return dict(id=item['id'], path=path.relative_to(ctx.root).as_posix(), sha256=sha)


def _fixture(root, edit=lambda data: None, change_config=lambda case: None, *, abort=False):
    name = 'select01'
    condition = dict(n=351, key='WQ', split='select', group='X')
    item = dict(id=name, split='select', roles=['off'], condition=condition)
    stand = dict(body=np.array([0., 0., .3]), joints=np.zeros(12), feet=np.zeros((4, 3)),
                 rpy=np.zeros(3))
    np.savez(root/'stand.npz', **stand)
    checkpoint = 'plans/actor.npz'
    files = {'stand.npz': reg.fingerprint(root/'stand.npz'),
             checkpoint: _store(root/checkpoint, 'synthetic actor bytes')}
    policy = dict(checkpoint=checkpoint, id=reg.policy_id(files, [checkpoint]))
    ctx = SimpleNamespace(root=root, plan=dict(cases=[item]), plan_hash='a'*64, paths={}, scores={},
                          abort=abort,
                          freeze=dict(files=files, stand='stand.npz', policies={'off': policy}))
    off = _job(ctx, 'off', edit, change_config)
    ctx.paths[name, 'off'] = root/off['path']
    ctx.scores[name, 'off'] = dict(off, **audit.trials.rescore(root/off['path'], condition, stand, 'off'))
    zero = _job(ctx, 'zero', edit, change_config)
    _store(root/'acceptance/zero.json', json.dumps([zero]))
    return ctx


def test_zero_and_masked_actor_have_identical_physics_not_costs(tmp_path):
    ctx = _fixture(tmp_path)
    evidence = audit.zero_residual(ctx)
    assert evidence.passed and evidence.measurements['exact'] == 1
    row = evidence.measurements['pairs'][0]
    assert row['ticks'] == 571 and row['entry'] == row['zero_entry'] == 375
    assert row['off_issues'] == row['zero_issues'] and row['off_issues']
    assert 'acceptance/zero.json' in evidence.files
    reg.digest(evidence.measurements)


@pytest.mark.parametrize('field,tick,col', [
    ('rows', 0, 10), ('rows', 571, 12), ('trace', 352, 4), ('knee_z', 570, 0),
    ('history0', 2, None), ('robust_feedback', 130, 13),
])
def test_rehashed_physical_delta_even_at_final_observation(tmp_path, field, tick, col):
    def change(data):
        index = tick if col is None else (tick, col)
        data[field][index] += 1.e-9
    result = audit.zero_residual(_fixture(tmp_path, change))
    assert not result.passed and result.measurements['pairs'][0]['changed'][field] == tick


def test_rehashed_matching_pd_and_different_final_written_command(tmp_path):
    def change(data):
        data['robust_targets'][-1, [26, 38]] = .01
        data['write'][-1, 7] = .01
    result = audit.zero_residual(_fixture(tmp_path, change))
    assert not result.passed
    assert result.measurements['pairs'][0]['changed']['write'] == 570


@pytest.mark.parametrize('fault', [
    'boot', 'short', 'handoff', 'decel', 'missing_tick', 'actor_copy', 'freeze', 'hash',
    'nonzero', 'clock', 'prep', 'phase', 'servo', 'full_cost', 'late_command',
])
def test_invalid_even_with_recomputed_hashes(tmp_path, fault):
    def change(d):
        if fault == 'boot':
            d['boot'] = False
        elif fault == 'short':
            d['rows'] = d['rows'][:-1]
        elif fault == 'handoff':
            d['entry'] = -1
        elif fault == 'decel':
            d['trace'][351:375, :3] = 0
        elif fault == 'missing_tick':
            d['rows'][22, 0] += 1
        elif fault == 'actor_copy':
            d['rl_checkpoint'] = 'b'*64
        elif fault == 'freeze':
            d['freeze'] = 'a'*64
        elif fault == 'hash':
            d['plan_hash'] = 'a'*64
        elif fault == 'nonzero':
            d['robust_targets'][-1, 2] = 1.e-4
        elif fault == 'clock':
            d['timing'] = d['timing'][:-1]
        elif fault == 'prep':
            d['prep'][2] = 1
        elif fault == 'phase':
            d['robust_phase'][352] = 'walk'
        elif fault == 'servo':
            d['servo_gain'] = np.ones((2, 12))
        elif fault == 'full_cost':
            d['cycle_ms'] = d['cycle_ms'][:-1]
        else:
            d['rows'][-1, 56] = .8
    ctx = _fixture(tmp_path, change)
    with pytest.raises(ValueError):
        audit.zero_residual(ctx)


@pytest.mark.parametrize('attack', ['missing', 'partial', 'duplicate', 'copy', 'D2', 'parameter', 'setup'])
def test_no_implicit_d2_or_partial_population(tmp_path, attack):
    def change(case):
        if attack == 'parameter':
            case['event_stop']['power'] = 3.
    ctx = _fixture(tmp_path, change_config=change)
    path = ctx.root/'acceptance/zero.json'
    rows = reg.read(path)
    if attack == 'missing':
        path.unlink()
    elif attack == 'partial':
        other = dict(ctx.plan['cases'][0], id='select02')
        ctx.plan['cases'].append(other)
    elif attack == 'duplicate':
        path.write_text(json.dumps(rows*2))
    elif attack == 'copy':
        off = ctx.scores['select01', 'off']
        rows[0]['sha256'] = off['sha256']
        path.write_text(json.dumps(rows))
    elif attack == 'D2':
        rows[0]['path'] = 'fixed/results/select01--D2.npz'
        path.write_text(json.dumps(rows))
    elif attack == 'setup':
        log = ctx.root/'fixed/logs/fixed.log'
        log.write_text(log.read_text().replace(boot.GUARD, ''))
    with pytest.raises(ValueError):
        audit.zero_residual(ctx)


def test_matched_stop_is_incomplete_not_a_pass(tmp_path):
    ctx = _fixture(tmp_path, abort=True)
    with pytest.raises(ValueError, match=r'select01 matched physical stop at tick 380 .*body_envelope'):
        audit.zero_residual(ctx)


def test_static_and_dynamic_arm_sources(tmp_path):
    ctx = _fixture(tmp_path)
    with np.load(ctx.paths['select01', 'off'], allow_pickle=False) as z:
        off = dict(z)
    with np.load(tmp_path/'fixed/results/select01--zero.npz', allow_pickle=False) as z:
        zero = dict(z)
    c = reg.parse(str(off['case']))
    k, digest = len(off['write']), str(off['rl_checkpoint'])
    off['rl_arm_source'][33, 1] = .1
    with pytest.raises(ValueError, match='arm acquisition'):
        audit._actor(off, zero, c, digest, k)
    del off['rl_arm_source']
    c['dynamic'] = True
    off.update(arm_measured=np.zeros((k, 12)), arm_log=np.zeros((k, 3, 14)))
    audit._actor(off, zero, c, digest, k)
    off['arm_log'][50, 0, 1] = .01
    with pytest.raises(ValueError, match='arm acquisition'):
        audit._actor(off, zero, c, digest, k)
