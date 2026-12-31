"""No missing evidence, mismatched controls or inactive branches can authorize completion."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance as audit
from workbench.research.analysis import go2_robust_acceptance_registry as reg
from workbench.research.analysis import go2_robust_acceptance_contribution as learning


def test_each_mandatory_gate_is_necessary_including_specialists():
    assert set(audit.VERIFIERS) == {*audit.SPECIALISTS, "training"}
    checks = {name: audit.item('PASS') for names in audit.SECTIONS.values() for name in names}
    assert audit.decision(checks)['complete_allowed']
    assert not audit.decision({})['complete_allowed']
    for name in checks:
        reduced = {k: v for k, v in checks.items() if k != name}
        assert not audit.decision(reduced)['complete_allowed']
        for label in ('FAIL', 'INCOMPLETE', 0, None, 'completed'):
            failed = audit.decision({**reduced, name: audit.item(label)})
            assert not failed['complete_allowed'] and failed['exit_code'] != 0
    assert audit.decision({**checks, 'live_task': audit.item('FAIL')})['rl_policy_acquired']
    for key in audit.SPECIALISTS:
        assert audit._verify_extra(key, None)['status'] == 'INCOMPLETE'


def test_trial_exit_zero_cannot_override_failure_or_missing_data(tmp_path):
    args = [str(tmp_path), '--plan-sha256', '0'*64, '--freeze-sha256', '1'*64]
    assert audit.main(args) == 2
    path = tmp_path/'acceptance/unverified/acceptance.json'
    first = path.read_bytes()
    assert not json.loads(first)['complete_allowed']
    assert audit.main(args) == 2 and path.read_bytes() == first
    ctx = audit.Context(tmp_path, {'cases': []}, {}, '1'*64, '2'*64)
    for i in range(32):
        ctx.plan['cases'].append(dict(id=str(i), split='C_blind', roles=['candidate', 'D0']))
        ctx.scores[str(i), 'candidate'] = dict(execution='finished', exit_code=0, status='PASS')
        ctx.scores[str(i), 'D0'] = dict(execution='aborted', exit_code=1, status='FAIL')
    assert audit._subset(ctx, 'C_blind')['status'] == 'PASS'
    ctx.scores['0', 'candidate']['status'] = 'FAIL'
    result = audit._subset(ctx, 'C_blind')
    assert result['status'] == 'FAIL' and result['passed'] == 31
    ctx.scores['1', 'candidate']['status'] = 'INCOMPLETE'
    assert audit._subset(ctx, 'C_blind')['incomplete'] == 1


def make_freeze(root):
    files = {}
    for f in ('stand.npz', 'actor.pt', 'controller.py', 'history.json', 'scales.npz'):
        path = root/f
        path.write_bytes(f.encode())
        files[f] = reg.fingerprint(path)
    names = list(files)
    policy = dict(files=names, checkpoint='actor.pt', id=reg.policy_id(files, names))
    freeze = dict(files=files, stand='stand.npz', selected='dr-1216201',
                  policies={k: policy for k in ('candidate', 'off', 'dr-1216201')})
    (root/'acceptance').mkdir()
    f = root/'acceptance/freeze.json'
    f.write_text(json.dumps(freeze))
    return reg.fingerprint(f), freeze


@pytest.mark.parametrize('field', ['controller.py', 'actor.pt', 'history.json', 'stand.npz', 'scales.npz'])
def test_replacing_any_frozen_file_rejects_whole_pack(tmp_path, field):
    sha, freeze = make_freeze(tmp_path)
    assert reg.verify_freeze(tmp_path, sha) == freeze
    p = tmp_path/field
    p.write_bytes(b'another file')
    with pytest.raises(ValueError, match='fingerprint'):
        reg.verify_freeze(tmp_path, sha)


def test_no_duplicate_json_or_reused_outputs_or_empty_checkpoint(tmp_path):
    for bad in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
        with pytest.raises(ValueError):
            reg.parse(bad)
    slots = {('a', 'candidate'), ('b', 'candidate')}
    a = dict(id='a', role='candidate', path='a.npz', sha256='a'*64)
    b = dict(a, id='b')
    for records in ([a, a], [a, b], [a, dict(b, path='b.npz')], [dict(a, role='unknown')]):
        with pytest.raises(ValueError):
            audit.index_records(records, slots)
    tmp = tmp_path/'empty.pt'
    tmp.touch()
    with pytest.raises(ValueError):
        reg.checked_path(tmp_path, 'empty.pt', reg.fingerprint(tmp))
    with pytest.raises(ValueError):
        reg.checked_path(tmp_path, '../x', '1'*64)


def test_wrong_policy_or_case_cannot_import_a_success(tmp_path):
    sha, freeze = make_freeze(tmp_path)
    ctx = audit.Context(tmp_path, {}, freeze, 'b'*64, sha)
    case = dict(id='s1', split='E2')
    record = dict(role='candidate', case={'a': 1})
    z = {k: np.array(v) for k, v in dict(case_id='s1', role='candidate', case='{"a":1}',
         freeze=freeze['policies']['candidate']['id'], plan_hash='b'*64,
         policy_sha256=freeze['files']['actor.pt']).items()}
    audit.verify_record(z, record, case, ctx)
    for name in z:
        with pytest.raises(ValueError):
            audit.verify_record({**z, name: np.array('{"a":2}')}, record, case, ctx)


def task(name, split, group, key, condition, trained=()):
    c = dict(id=name, split=split, group=group, key=key, condition=condition)
    c['roles'] = sorted(reg.required_roles(c, trained))
    return c


def test_full_denominator_rejects_renaming_duplicates_and_missing_ablations():
    from workbench.research.experiments.go2_robust_reserve_cases import roster
    plan = dict(cases=[], teacher=False, seeds=list(reg.SEEDS))
    cases, prior = plan['cases'], {}
    for split in (*reg.C, 'D', 'G'):
        for group, count in reg.GROUPS[split].items():
            for i in range(count):
                number = str(len(cases))
                row = task(number, split, group, 'WQ', dict(group=group, key='WQ', n=350+i))
                cases.append(row)
                if split in reg.C:
                    prior[number] = (split, deepcopy(row['condition']), True)
    for slot in roster():
        if slot['suite'] == 'E2':
            slot['delay'] = (10, 20, 'dynamic')[slot['block']]
        cases.append({k: slot[k] for k in ('id', 'group', 'key', 'roles')} |
                     dict(split=slot['suite'], condition=slot))
    cases.append(task('pick', 'select', 'F', 'WQ', {'key': 'WQ'}, reg.branches(plan)))
    assert len(reg.check_inventory(plan, prior)) > len(cases)
    for name in ('drop', 'duplicate', 'corrupt', 'ablation', 'seed'):
        p = deepcopy(plan)
        if name == 'drop':
            p['cases'].pop(2)
        if name == 'duplicate':
            p['cases'][1]['id'] = p['cases'][0]['id']
        if name == 'corrupt':
            p['cases'][1]['condition']['n'] += 1
        if name == 'ablation':
            for c in p['cases']:
                if 'off_land' in c['roles']:
                    c['roles'].remove('off_land')
        if name == 'seed':
            p['seeds'][0] = p['seeds'][1]
        with pytest.raises(ValueError):
            reg.check_inventory(p, prior)


def _score(status='PASS', tick=90, tracking=2.):
    return dict(status=status, initial_hash='a'*64, command_hash='b'*64,
                environment_hash='c'*64, stable_tick=tick, tracking_error=tracking,
                release=350, reason='tracking' if status == 'FAIL' else '')


def test_perfect_control_needs_paired_one_tick_median_and_no_worse_tail():
    cases = [dict(id=str(i)) for i in range(64)]
    results = {(c['id'], role): _score() for c in cases for role in ('candidate', 'off')}
    def improved():
        return learning.paired(cases, results, 'candidate', 'off', ceiling=True)['improved']
    assert not improved()
    for i in range(32):
        results[str(i), 'candidate']['stable_tick'] -= 1
    assert not improved()  # median -0.5
    results['32', 'candidate']['stable_tick'] -= 1
    assert improved()
    results['63', 'candidate']['stable_tick'] += 1
    assert not improved()
    results['63', 'off']['status'] = 'FAIL'
    assert improved()  # ceiling no longer applies
    results['61', 'candidate']['status'] = 'FAIL'
    assert not improved()
    with pytest.raises(ValueError):
        learning.paired([], results, 'candidate', 'off')


def test_both_control_arms_two_blocks_no_losses_and_actual_activity_required():
    cases, scores, effects = [], {}, {}
    for block in range(3):
        for family in range(1, 9):
            for key in reg.COMPOUND:
                i = str(len(cases))
                cases.append(dict(id=i, group=str(family), key=key,
                                  condition=dict(block=block, family=family,
                                                 delay=(10, 20, 'dynamic')[block]),
                                  roles=['candidate', 'off', 'D2', *reg.PHASES]))
                scores[i, 'candidate'] = _score()
                for role in cases[-1]['roles'][1:]:
                    scores[i, role] = _score(tick=91, tracking=4.)
                    effects[i, role] = dict(applied=True, next_tick=True, first_response=3)
    def result():
        return learning.held_out(cases, scores, effects)['improved']
    assert result()
    for name in [str(i) for i in range(128)]:
        scores[name, 'D2'] = _score()
    assert not result()
    scores['0', 'D2']['status'] = 'FAIL'
    assert result()
    scores['1', 'candidate']['status'] = 'FAIL'
    assert not result()
    scores['1', 'candidate']['status'] = 'PASS'
    for c in cases:
        effects[c['id'], 'off_land']['applied'] = False
    assert not result()
    scores['1', 'off']['status'] = 'INCOMPLETE'
    with pytest.raises(ValueError):
        result()


def test_equal_budget_and_teacherless_arm_and_two_seed_improvement():
    plan = dict(seeds=[1, 2], teacher=True, cases=[{'id': 's', 'split': 'select'}])
    selected = 'dr-1-teacher'
    freeze = dict(selected=selected, files={}, policies={})
    trained, scores = {}, {('s', 'off'): _score('FAIL')}
    for role in reg.branches(plan):
        actor = reg.digest(role)
        trained[role] = learning.Training(
            int(role.split('-')[1]), role.startswith('dr'), role.endswith('teacher'),
            200, 8, 8, 20, 0, (), '1'*64, '2'*64, actor)
        scores['s', role] = _score()
        freeze['policies'][role] = dict(checkpoint=role)
        freeze['files'][role] = actor
    learning.verify_training(plan, freeze, trained)
    assert learning.selection(plan, freeze, scores)['improved']
    scores['s', 'dr-2-teacher']['status'] = 'FAIL'
    assert not learning.selection(plan, freeze, scores)['improved']
    for mutation in (dict(steps=199), dict(update_opportunities=9), dict(actor='3'*64),
                     dict(teacher=False), dict(valid=0), dict(discarded=2), dict(seed=2)):
        with pytest.raises(ValueError):
            learning.verify_training(plan, freeze, {**trained, selected: replace(trained[selected], **mutation)})
    del trained['dr-2']
    with pytest.raises(ValueError):
        learning.verify_training(plan, freeze, trained)
