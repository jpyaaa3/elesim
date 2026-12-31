"""Separate retrospective selection, real replay checks and two held-out cohorts."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..experiments import go2_lead_scope as study
from ..experiments.go2_lead_admission import admission
from . import go2_lead_trials as trial
from .go2_lateral_validation import rate
from .go2_observation_lead import audit
from .go2_precision_trials import save_table


INPUTS = 'c9e5065e16b27d17f3a8381136da142fe19b4de0fa732fc3b7e04f905b9217b0'
ARM = ['j_plate_housing', 'j_housing_wedge', 'j_wedge_node0',
       *[f'j_node{i}_node{i+1}' for i in range(9)]]
PHYSICAL = ('rows', 'write', 'source', 'fault', 'stages', 'entry', 'trace', 'stride_trace',
            'response_log', 'knee_z', 'arm0', 'arm_joint_names', 'arm_target', 'arm_measured',
            'arm_log', 'history0', 'stand', 'mu', 'servo_gain', 'pos', 'quat', 'links',
            'domain_mass', 'domain_force', 'domain_gyro_noise', 'domain_sensed', 'domain_contacts')


def verify_inputs(out):
    index = (out/'checks/inputs.sha256').read_text().splitlines(keepends=True)
    lines = [line for line in index if '  plans/scopeCheck' not in line]
    if sha256(''.join(sorted(lines)).encode()).hexdigest() != INPUTS:
        raise ValueError('Changed admission registration')
    for line in lines:
        expected, name = line.strip().split('  ', 1)
        if study.digest(out/name) != expected:
            raise ValueError('Changed input '+name)
    policy = Path(study.__file__).with_name('go2_lead_admission.py')
    if study.digest(policy) != study.digest(out/'src'/policy.name):
        raise ValueError('Admission differs from the staged policy')


def decision(z, *, recorded):
    names = z['arm_joint_names'].tolist()
    if (names[:12] != ARM or len(names) != 14
            or set(names[12:]) != {'j_gripper_base_claw_left', 'j_gripper_base_claw_right'}):
        raise ValueError('Wrong initial arm encoder order')
    observed = admission(z['arm0'])
    if recorded:
        if ('admission' not in z or z['admission'].dtype != np.float64
                or not np.array_equal(z['admission'], observed)):
            raise ValueError('The recorded decision does not match arm0')
        if ('lead_trace' in z) != bool(observed[0]) or 'brace_trace' in z:
            raise ValueError('Unexpected forecast path')
    elif 'admission' in z:
        raise ValueError('Admission was applied in a reference trial')
    return dict(enabled=bool(observed[0]), slide_error_m=observed[1], joint_error_rad=observed[2])


def exact(a, b):
    """Compare saved physical results, excluding wall times and run identifiers."""
    fields = PHYSICAL + (('lead_trace',) if 'lead_trace' in a or 'lead_trace' in b else ())
    return [k for k in fields if k not in a or k not in b or not np.array_equal(a[k], b[k])]


def scored(path, c, lane, sha, stand):
    d = rate(path, c, lane, sha, stand, 'admit')
    speed = d['rx'] if c['key'][0] in 'WS' else d['ry']
    d.update(plan_hash=sha, speed_pct=speed, yaw_pct=d['rw'], safe=trial.safe(d),
             tracking=bool(90.-1.e-8 <= speed <= 110.+1.e-8 and 90.-1.e-8 <= d['rw'] <= 110.+1.e-8))
    with np.load(path, allow_pickle=False) as z:
        d.update(decision(z, recorded=True))
        if d['enabled']:
            d.update(audit(z['domain_sensed'], z['rows'], z['lead_trace'], c['n'], 'both'))
    return d


def evaluate_pair(base, other, selected, changes, draw):
    row = trial.pair(base, dict(selected, policy='admit'), changes)
    row.update(draw=draw, enabled=selected['enabled'], slide_error_m=selected['slide_error_m'],
               joint_error_rad=selected['joint_error_rad'], selected='both' if selected['enabled'] else 'base')
    if draw == 'development':
        row.update(unrestricted=other['task_pass'], unrestricted_first=other['first_cause'],
                   unrestricted_safe=other['safe'], avoided_loss=base['task_pass'] and not other['task_pass']
                   and selected['task_pass'], forgone_gain=not base['task_pass'] and other['task_pass']
                   and not selected['task_pass'])
    return row


def summary(pairs):
    for draw in ['all', *dict.fromkeys(p['draw'] for p in pairs)]:
        subset = [p for p in pairs if draw == 'all' or p['draw'] == draw]
        for scope in ['all', 'enabled', 'disabled', *study.lead.DOMAINS]:
            group = [p for p in subset if scope in ('all', p['domain'],
                                                   'enabled' if p['enabled'] else 'disabled')]
            if not group:
                continue
            totals = dict(draw=draw, scope=scope, pairs=len(group), enabled=sum(p['enabled'] for p in group))
            for metric in ('task_pass', 'tracking', 'stand', 'home', 'safe', 'verified'):
                counts = Counter(p[metric] for p in group)
                totals['base_'+metric] = counts['retained']+counts['lost']
                totals['trial_'+metric] = counts['retained']+counts['gained']
                totals['lost_'+metric] = counts['lost']
                totals['gained_'+metric] = counts['gained']
            for label in ('base', 'trial'):
                totals[label+'_faults'] = sum(bool(p[label+'_fault']) for p in group)
                for key in ('roll', 'pitch', 'peak_cm'):
                    totals[label+'_max_'+key] = max(p[label+'_'+key] for p in group)
            if 'unrestricted' in group[0]:
                for key in ('unrestricted', 'unrestricted_safe', 'avoided_loss', 'forgone_gain'):
                    totals[key] = sum(p[key] for p in group)
            yield totals


def allowed(rows, equivalence):
    expected = {(d, key) for d in study.lead.DOMAINS for key in study.lead.KEYS}
    if (len(rows) != 32 or {(p['domain'], p['key']) for p in rows} != expected
            or len(equivalence) != 4 or {q['case'] for q in equivalence} != set(study.PARITY)):
        raise ValueError('Incomplete or duplicate development results')
    return bool(all(q['identical'] and q['safe'] and q['verified'] for q in equivalence)
                and all(p['base_verified'] and p['base_safe'] and p['trial_verified']
                        and p['trial_safe'] and p['task_pass'] != 'lost' for p in rows)
                and any(p['task_pass'] == 'gained' for p in rows))


def stand_reference(root):
    with np.load(root/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        return {k: z[k] for k in ('body', 'rpy', 'feet', 'joints')}


def historical(root, refs, stand):
    """Only arm0 selects a previously measured branch, never a score or label."""
    with (root/'lead/checks/development.csv').open(newline='') as f:
        prior = {d['name']: d for d in csv.DictReader(f)}
    records, pairs, chosen = [], [], {}
    for ref in refs:
        c = ref.case
        old = study.lead.variant(c, 'both')
        other = root/'lead/results'/(old['name']+'.npz')
        lane = 'lead'+('X' if c['domain'].startswith('X') else c['domain'])
        sha = study.digest(root/'lead/plans'/(lane+'.json'))
        with np.load(ref.file, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
            measured = decision(a, recorded=False)
            if decision(b, recorded=False) != measured:
                raise ValueError('Different initial measurements')
        base = trial.score(ref.file, c, ref.lane, ref.plan, stand, ref.freeze)
        both = trial.score(other, old, lane, sha, stand)
        for d in (base, both):
            archived = prior[d['name']]
            if d['sha256'] != archived['sha256'] or str(d['task_pass']) != archived['task_pass']:
                raise ValueError('Archived result changed '+d['name'])
            d.update(measured, draw='development', selected=(d is both) == measured['enabled'])
            records.append(d)
        result, file = (both, other) if measured['enabled'] else (base, ref.file)
        changes = trial.compare(ref.file, other, old)
        if not measured['enabled']:
            changes.update(first_write_change=None, first_state_change=None, activation=None)
        pairs.append(evaluate_pair(base, both, result, changes, 'development'))
        chosen[c['condition']] = (file, result)
    return records, pairs, chosen


def save(checks, name, records, pairs):
    totals = list(summary(pairs))
    save_table(checks/(name+'.csv'), records)
    save_table(checks/(name+'-pairs.csv'), pairs)
    save_table(checks/(name+'-summary.csv'), totals)
    for d in totals:
        if d['scope'] == 'all':
            print(name, d['draw'], d['pairs'], 'enabled', d['enabled'], 'passed', d['base_task_pass'],
                  d['trial_task_pass'], 'lost', d['lost_task_pass'], 'gained', d['gained_task_pass'],
                  'safe', d['trial_safe'], 'verified', d['trial_verified'])


def development(root, refs, probes, results=None):
    out = root/'scope'
    verify_inputs(out)
    checks, folder = out/'checks', results or out/'results'
    stand = stand_reference(root)
    records, pairs, chosen = historical(root, refs, stand)
    comparisons = []
    for lane, items in probes.items():
        sha = study.digest(out/'plans'/(lane+'.json'))
        for c in items:
            old, expected = chosen[c['condition']]
            current = folder/(c['name']+'.npz')
            replay = scored(current, c, lane, sha, stand)
            with np.load(old, allow_pickle=False) as a, np.load(current, allow_pickle=False) as b:
                differences = exact(a, b)
            if replay['enabled'] != expected['enabled'] or replay['task_pass'] != expected['task_pass']:
                differences.append('verdict')
            comparisons.append(dict(case=c['domain']+'-'+c['key'], reference=old.stem,
                                    actual=current.stem, reference_sha256=expected['sha256'],
                                    sha256=replay['sha256'], enabled=replay['enabled'],
                                    identical=not differences, changed=','.join(differences),
                                    safe=replay['safe'], verified=replay['verified'], passed=replay['task_pass']))
    passed = allowed(pairs, comparisons)
    save(checks, 'development', records, pairs)
    save_table(checks/'equivalence.csv', comparisons)
    decision_record = dict(inputs=INPUTS, registration=study.digest(checks/'registration.json'),
                           pairs=study.digest(checks/'development-pairs.csv'),
                           parity=study.digest(checks/'equivalence.csv'), chosen='admit' if passed else None)
    study.immutable(checks/'candidate.json', decision_record, create=True)
    print('Verified same output and state', sum(d['identical'] for d in comparisons), '/ 4. Eligible', passed)
    return passed


def validate(root, batches, original, results=None):
    out = root/'scope'
    folder = results or out/'results'
    stand = stand_reference(root)
    first = {c['condition'] for c in original}
    pairs, records = [], []
    for lane, items in batches.items():
        sha = study.digest(out/'plans'/(lane+'.json'))
        for a, b in zip(items[::2], items[1::2], strict=True):
            c, proposal = (a, b) if 'observation_lead' in b else (b, a)
            if proposal != study.admit(c):
                raise ValueError('Different control and candidate inputs')
            before, after = [folder/(item['name']+'.npz') for item in (c, proposal)]
            base = trial.score(before, c, lane, sha, stand)
            scoped = scored(after, proposal, lane, sha, stand)
            draw = 'original' if c['condition'] in first else 'additional'
            with np.load(before, allow_pickle=False) as x, np.load(after, allow_pickle=False) as y:
                base.update(decision(x, recorded=False))
                if base['enabled'] != scoped['enabled']:
                    raise ValueError('Admission differs across paired starts')
                if not scoped['enabled'] and exact(x, y):
                    raise ValueError('A rejected forecast changed the physical output')
            changes = trial.compare(before, after, study.lead.variant(c, 'both'))
            if not scoped['enabled']:
                changes['activation'] = None
            pairs.append(evaluate_pair(base, scoped, scoped, changes, draw))
            for record in (base, scoped):
                record.update(draw=draw)
                records.append(record)
    if (Counter(p['draw'] for p in pairs) != {'original': 16, 'additional': 16}
            or len({(p['domain'], p['key']) for p in pairs}) != 32):
        raise ValueError('Incomplete independent evaluation')
    save(out/'checks', 'validation', records, pairs)


def run(root, validate_only=False, results=None):
    refs, probes, original, extra = study.register(root)
    passed = development(root, refs, probes, results)
    if validate_only:
        if not passed:
            raise ValueError('Development gate did not pass')
        validate(root, study.validation(root, original, extra), original, results)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path, help='Optional common NPZ result directory')
    args = parser.parse_args()
    run(args.root, args.validate, args.results)
