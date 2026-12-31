"""Compare the 20 ms reference to each fixed forecast profile, including losses."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..experiments import go2_lead_trials as study
from .go2_delay_pairs import body_force, first_change
from .go2_lateral_validation import compare_pair, rank, rate
from .go2_observation_lead import audit
from .go2_precision_trials import outcome, save_table
from .go2_robustness_margins import equal_inputs, signals


INPUTS = 'd48f6ff11e073af1c249f02225e4015ccbee8b8193a377a6f26bd61001221008'


def verify_inputs(out):
    index = (out/'checks/inputs.sha256').read_text().splitlines(keepends=True)
    checks = [line for line in index if '  plans/leadCheck' not in line]
    if sha256(''.join(sorted(checks)).encode()).hexdigest() != INPUTS:
        raise ValueError('Different development sources or control plans')
    for line in checks:
        expected, name = line.strip().split('  ', 1)
        if study.digest(out/name) != expected:
            raise ValueError('Changed input '+name)


def safe(d):
    return bool(d['ticks'] == d['n']+220 and d['initial'] and d['audited']
                and d['independent'] and not d['fault'] and not d['recovery']
                and not d['reposition'] and max(d['roll'], d['pitch']) <= 10.
                and d['max_air_s'] < .10)


def score(path, c, lane, sha, stand, freeze=None):
    mode = c.get('observation_lead', 'base')
    if c['delay'] != 2:
        raise ValueError('Only matched 20 ms observations')
    d = rate(path, c, lane, sha, stand, mode, freeze)
    translation = d['rx'] if c['key'][0] in 'WS' else d['ry']
    d.update(plan_hash=sha, speed_pct=translation, yaw_pct=d['rw'], safe=safe(d),
             tracking=bool(90.-1.e-8 <= translation <= 110.+1.e-8
                           and 90.-1.e-8 <= d['rw'] <= 110.+1.e-8))
    with np.load(path, allow_pickle=False) as z:
        if mode != 'base':
            d.update(audit(z['domain_sensed'], z['rows'], z['lead_trace'], c['n'], mode))
        elif 'lead_trace' in z:
            raise ValueError('Forecast recorded on the baseline')
    return d


def compare(before, after, c):
    """Permit different physical states only after a changed leg command."""
    mode = c['observation_lead']
    activation = 2 if mode == 'both' else c['n']+24
    compare_pair(before, after, activation)
    with np.load(before, allow_pickle=False) as a, np.load(after, allow_pickle=False) as b:
        base, trial = signals(a, c), signals(b, c)
        count = equal_inputs({'fixed': base, mode: trial}, ('fixed', mode))
        # Forces are prescribed in body coordinates. After the first changed
        # command, the corresponding world-frame vectors may legitimately differ.
        if c['push'] and min(len(a['write']), len(b['write'])) >= 110:
            np.testing.assert_allclose(body_force(base['rows'], a['domain_force']),
                                       body_force(trial['rows'], b['domain_force']),
                                       rtol=0, atol=1.e-6)
        motor = first_change(a['write'], b['write'])
        state = first_change(base['rows'][:, 1:56], trial['rows'][:, 1:56])
        if state is not None and (motor is None or state <= motor):
            raise ValueError('Physical divergence before changed command')
        if motor is not None and motor < activation:
            raise ValueError('Motor change before forecast')
        if motor is None and (len(a['write']) != len(b['write'])
                              or str(a['fault']) != str(b['fault'])):
            raise ValueError('Inconsistent end without a change in output')
    return dict(activation=activation, first_write_change=motor,
                first_state_change=state, equal_noise_samples=count)


def pair(base, result, changes):
    if (base['condition'] != result['condition'] or base['initial_sha256'] != result['initial_sha256']
            or base['delay'] != 2 or result['delay'] != 2):
        raise ValueError('Mismatched 20 ms reference')
    row = dict(condition=base['condition'], domain=base['domain'], key=base['key'],
               policy=result['policy'], **changes)
    for metric in ('task_pass', 'tracking', 'stand', 'home', 'safe', 'verified'):
        row[metric] = outcome(base[metric], result[metric])
    for label, data in [('base', base), ('trial', result)]:
        for field in ('name', 'sha256', 'task_pass', 'verified', 'safe', 'speed_pct', 'yaw_pct',
                      'roll', 'pitch', 'recovery', 'reposition', 'fault', 'first_violation',
                      'first_cause', 'stand', 'home', 'final_ticks', 'peak_cm', 'reason'):
            row[label+'_'+field] = data[field]
    return row


def summarize(pairs):
    for mode in dict.fromkeys(p['policy'] for p in pairs):
        for domain in ('all', *study.DOMAINS):
            group = [p for p in pairs if p['policy'] == mode and domain in ('all', p['domain'])]
            row = dict(policy=mode, domain=domain, pairs=len(group),
                       changed=sum(p['first_write_change'] is not None for p in group))
            for metric in ('task_pass', 'tracking', 'stand', 'home', 'safe', 'verified'):
                counts = Counter(p[metric] for p in group)
                row['base_'+metric] = counts['retained']+counts['lost']
                row['trial_'+metric] = counts['retained']+counts['gained']
                row['lost_'+metric] = counts['lost']
                row['gained_'+metric] = counts['gained']
            yield row


def choose(rows):
    """Use a single profile for all 32. Break a full tie in favor of landing only."""
    def cohort(mode):
        data = [d for d in rows if d['policy'] == mode]
        if (len(data) != 32 or len({d['condition'] for d in data}) != 32
                or any(d['delay'] != 2 for d in data)):
            raise ValueError('Missing, duplicate or wrong-delay development trials')
        return data

    controls = cohort('base')
    if not all(d['safe'] and d['verified'] for d in controls):
        raise ValueError('Failed baseline verification')
    prior = {d['condition'] for d in controls if d['task_pass']}
    eligible = []
    for index, mode in enumerate(study.MODES):
        data = cohort(mode)
        if {d['condition'] for d in data} != {d['condition'] for d in controls}:
            raise ValueError('Different evaluation conditions')
        passes = {d['condition'] for d in data if d['task_pass']}
        if prior < passes and all(d['safe'] and d['verified'] for d in data):
            eligible.append((rank(data), index, mode))
    return min(eligible)[2] if eligible else None


def measure(root, refs, batches, results, validate):
    out = root/'lead'
    verify_inputs(out)
    folder = results or out/'results'
    with np.load(root/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        stand = {k: z[k] for k in ('body', 'rpy', 'feet', 'joints')}
    entries = [(c, folder/(c['name']+'.npz'), lane, study.digest(out/'plans'/(lane+'.json')))
               for lane, items in batches.items() for c in items]
    missing = [path.name for _, path, _, _ in entries if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)}/{len(entries)} trials including {missing[0]}')
    grouped = {}
    if not validate:
        for ref in refs:
            d = score(ref.file, ref.case, ref.lane, ref.plan, stand, ref.freeze)
            if d['sha256'] != ref.sha256 or d['task_pass'] != ref.passed:
                raise ValueError('Different 20 ms reference score '+d['name'])
            grouped[d['condition']] = {'base': (ref.case, ref.file, d)}
    for c, path, lane, sha in entries:
        d = score(path, c, lane, sha, stand)
        group = grouped.setdefault(c['condition'], {})
        if d['policy'] in group:
            raise ValueError('Repeated profile '+d['name'])
        group[d['policy']] = (c, path, d)
    if len(grouped) != (16 if validate else 32):
        raise ValueError('Wrong number of matched conditions')
    rows, pairs = [], []
    for group in grouped.values():
        if 'base' not in group or len(group) != (2 if validate else 3):
            raise ValueError('Missing matched pair')
        c0, before, base = group['base']
        rows.append(base)
        for mode, (c, after, d) in group.items():
            if mode == 'base':
                continue
            if c != study.variant(c0, mode):
                raise ValueError('Difference beyond the registered mode')
            pairs.append(pair(base, d, compare(before, after, c)))
            rows.append(d)
    name = 'validation' if validate else 'development'
    table = out/'checks'/(name+'.csv')
    counts = list(summarize(pairs))
    save_table(table, rows)
    save_table(out/'checks'/(name+'-pairs.csv'), pairs)
    save_table(out/'checks'/(name+'-summary.csv'), counts)
    for d in counts:
        if d['domain'] == 'all':
            print(name, d['policy'], d['pairs'], 'passed', d['base_task_pass'], d['trial_task_pass'],
                  'lost', d['lost_task_pass'], 'gained', d['gained_task_pass'],
                  'safe', d['trial_safe'], 'verified', d['trial_verified'])
    return rows, counts


def development(root, refs, batches, results=None):
    rows, _ = measure(root, refs, batches, results, False)
    chosen = choose(rows)
    checks = root/'lead/checks'
    decision = dict(chosen=chosen, inputs=INPUTS, registration=study.digest(checks/'registration.json'),
                    measurements=study.digest(checks/'development.csv'))
    study.immutable(checks/'candidate.json', decision, create=True)
    print('Profile eligible for confirmation', chosen)
    return chosen


def run(root, validate=False, results=None):
    refs, batches, fresh = study.register(root)
    selected = development(root, refs, batches, results)
    if validate:
        confirmation = study.validation(root, fresh, selected)
        measure(root, refs, confirmation, results, True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path, help='Alternate NPZ directory for this study')
    run(**vars(parser.parse_args()))
