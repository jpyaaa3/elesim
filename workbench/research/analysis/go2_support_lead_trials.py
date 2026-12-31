"""Audit 20 ms support trials against both frozen D2 and the rejected forecast."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv

import numpy as np

from ..experiments import go2_support_lead_trials as study
from . import go2_lead_trials as prior
from .go2_lateral_validation import rank, rate
from .go2_observation_lead import audit
from .go2_precision_trials import save_table


INPUTS = '66f858488ed51ea5348b1f539b2548d48d98d984146588a420197088394714ac'
LEGS = ('FL', 'FR', 'RL', 'RR')


def verify_inputs(out):
    lines = (out/'checks/inputs.sha256').read_text().splitlines(keepends=True)
    extra = {'plans/braceCheck'+lane+'.json' for lane in study.lead.LANES}
    fixed = [line for line in lines if line.rstrip().split('  ', 1)[1] not in extra]
    if sha256(''.join(sorted(fixed)).encode()).hexdigest() != INPUTS:
        raise ValueError('Different support trial sources or schedules')
    for line in lines:
        expected, path = line.rstrip().split('  ', 1)
        if study.digest(out/path) != expected:
            raise ValueError('Changed input '+path)


def _swing_legs(stages):
    index = np.full(len(stages), -1)
    for i, name in enumerate(LEGS):
        index[stages == 'place_'+name] = i
    if np.any(np.char.startswith(stages, 'place_') & (index < 0)):
        raise ValueError('Unrecognized swing leg')
    return index


def _preload(stand, ref):
    # Measured joint rows are joint-major, the position writer is leg-major.
    return .55*(stand.reshape(4, 3)-ref['joints'].reshape(3, 4).T)


def brace_audit(z, ref, release):
    """Only the supporting diagonal toe may regain any withdrawn preload."""
    r, sensed, trace = z['rows'], z['domain_sensed'], z['brace_trace']
    count = len(r)
    if trace.shape != (count, 6) or not np.isfinite(trace).all():
        raise ValueError('Malformed support trace')
    k = np.arange(count)
    leg = _swing_legs(z['stages'])
    diag = np.where(leg >= 0, 3-leg, -1)
    np.testing.assert_array_equal(trace[:, [0, 1, 4]], np.c_[k, leg, diag])
    np.testing.assert_allclose(trace[:, 2:4], sensed[:, [3, 13]], rtol=0., atol=1.e-9)
    amount = trace[:, 5]
    active = np.flatnonzero(amount > 0.)
    swing = np.flatnonzero(leg >= 0)
    if (np.any(amount < 0.) or np.any(amount[leg < 0] != 0.)
            or np.any(swing < release+24) or leg[-1] >= 0
            or not np.all(z['write'][swing, 1] == 1)):
        raise ValueError('Unexpected swing or support command')
    preload = _preload(z['stand'], ref)
    cap = np.minimum(.03, np.max(abs(preload), axis=1))
    per_toe = np.zeros((count, 4))
    per_toe[active, diag[active]] = amount[active]
    slew = float(abs(np.diff(per_toe, axis=0)).max(initial=0.))
    if np.any(per_toe > cap+1.e-10) or slew > .01+1.e-10:
        raise ValueError('Excess support correction or slew')

    # The log has the swing leg but no nominal duration. The parent can finish
    # late while it waits for measured load. Test the finite allowed durations
    # against every observed tick, including the 3-tick ramps on either end.
    bounds = np.r_[0, np.flatnonzero(np.diff(leg))+1, count]
    for start, end in zip(bounds, bounds[1:]):
        if leg[start] < 0:
            continue
        toe = diag[start]
        side = 1. if toe % 2 else -1.
        lean = side*(sensed[start:end, 3]+.06*sensed[start:end, 13])
        target = cap[toe]*np.clip((lean-.08)/.06, 0., 1.)
        previous = np.r_[0., amount[start:end-1]]
        limited = np.clip(target, previous-.01, previous+.01)
        age = np.arange(end-start)
        duration = np.arange(8, 18)[:, None]
        ramp = np.clip(np.minimum(age, duration-age)/3., 0., 1.)
        possible = np.minimum(cap[toe]*ramp, limited)
        if not np.any((abs(possible-amount[start:end]) <= 1.e-9).all(axis=1)):
            raise ValueError('Support trace contradicts measured roll or swing taper')
    return dict(brace_ticks=len(active), brace_start=int(active[0]) if len(active) else None,
                brace_peak_rad=float(amount.max()), brace_slew_rad=slew)


def release_metrics(z, release):
    """Keep terminal body motion and support distinct from initial acceleration."""
    rows = z['rows']
    if release >= len(rows):
        return {}
    stop = rows[release:]
    at = int(np.argmax(abs(stop[:, 4])))
    flags = stop[1:, 9].astype(bool)
    reached = np.flatnonzero(flags)
    swing = _swing_legs(z['stages'][release:])
    ticks = np.flatnonzero(swing >= 0)
    load = stop[ticks, 10+3-swing[ticks]]
    return dict(stop_roll_deg=abs(stop[at, 4]), stop_roll_tick=release+at,
                stop_pitch_deg=abs(stop[:, 5]).max(), stop_roll_min_load_n=stop[at, 10:14].min(),
                stop_roll_support=int((stop[at, 10:14] > 5.).sum()),
                swing_ticks=len(ticks), diagonal_low_ticks=int((load <= 5.).sum()),
                first_ready_after=int(reached[0]+1) if len(reached) else None)


def score(path, c, lane, sha, stand, freeze=None):
    mode = c.get('observation_lead', 'base')
    if mode in ('base', 'both'):
        d = prior.score(path, c, lane, sha, stand, freeze)
    else:
        if mode not in study.MODES or c['delay'] != 2:
            raise ValueError('Expected the registered 20 ms profile')
        # Preserve the actual mode for plan matching. Only the projection
        # equation and the sampling clock are shared with the previous both.
        d = rate(path, c, lane, sha, stand, mode, freeze)
        speed = d['rx'] if c['key'][0] in 'WS' else d['ry']
        d.update(plan_hash=sha, speed_pct=speed, yaw_pct=d['rw'], safe=prior.safe(d),
                 tracking=all(90.-1.e-8 <= value <= 110.+1.e-8 for value in (speed, d['rw'])))
    with np.load(path, allow_pickle=False) as z:
        if mode in study.MODES:
            d.update(audit(z['domain_sensed'], z['rows'], z['lead_trace'], c['n'], 'both'))
        if ('brace_trace' in z) != (mode == 'brace'):
            raise ValueError('Wrong controller support trace')
        if mode == 'brace':
            d.update(brace_audit(z, stand, c['n']))
        d.update(release_metrics(z, c['n']))
    return d


def compare(before, after, c, stand, *, against_both=False):
    """Check the first write, initial physical state, noise and pressure history."""
    # Both new variants estimate from tick 2. The original comparison uses
    # its mode only to pick this clock. The archive itself was checked by rate.
    changes = prior.compare(before, after, dict(c, observation_lead='both'))
    if not against_both:
        return changes
    with np.load(before, allow_pickle=False) as a, np.load(after, allow_pickle=False) as b:
        activation = c['n']+24
        motor = changes['first_write_change']
        if c['observation_lead'] == 'brace':
            trace = b['brace_trace']
            applied = np.flatnonzero(trace[:, 5] > 0.)
            activation = int(applied[0]) if len(applied) else None
            if activation != motor:
                raise ValueError('First support write does not match the trace')
            if motor is not None:
                toe = int(trace[motor, 4])
                support = _preload(b['stand'], stand)[toe]
                expected = np.zeros(19)
                expected[7+3*toe:10+3*toe] = support*trace[motor, 5]/abs(support).max()
                np.testing.assert_allclose(b['write'][motor]-a['write'][motor], expected,
                                           rtol=0., atol=1.e-7)
        if motor is not None and motor < c['n']+24:
            raise ValueError('Changed output before landing')
        end = motor if motor is not None else len(a['write'])
        for key in ('rows', 'domain_sensed', 'lead_trace'):
            np.testing.assert_array_equal(a[key][:end+1], b[key][:end+1])
        np.testing.assert_array_equal(a['write'][:end], b['write'][:end])
        changes['activation'] = activation
    return changes


def pair(base, result, changes):
    row = prior.pair(base, result, changes)
    for key in ('stop_roll_deg', 'stop_roll_tick', 'stop_pitch_deg', 'first_ready_after',
                'stop_roll_min_load_n', 'stop_roll_support', 'diagonal_low_ticks',
                'swing_ticks', 'stance_mm', 'brace_ticks', 'brace_start', 'brace_peak_rad',
                'brace_slew_rad'):
        row['base_'+key], row['trial_'+key] = base.get(key), result.get(key)
    for key in ('roll', 'stop_roll_deg', 'peak_cm', 'stance_mm', 'diagonal_low_ticks', 'final_ticks'):
        if key in base and key in result:
            row['delta_'+key] = result[key]-base[key]
    return row


def choose(rows):
    """Require every D2 success and a new one, even if the total is below 30."""
    def cohort(mode):
        group = [d for d in rows if d['policy'] == mode]
        if (len(group) != 32 or len({d['condition'] for d in group}) != 32
                or any(d['delay'] != 2 for d in group)):
            raise ValueError('Missing, duplicate or wrong-delay development trial')
        return group

    if len(rows) != 96:
        raise ValueError('Unexpected development group size')
    fixed = cohort('base')
    prior_pass = {d['condition'] for d in fixed if d['task_pass']}
    if len(prior_pass) != 25 or not all(d['safe'] and d['verified'] for d in fixed):
        raise ValueError('Different 25/32 D2 baseline')
    choices = []
    for index, mode in enumerate(study.MODES):
        group = cohort(mode)
        if {d['condition'] for d in group} != {d['condition'] for d in fixed}:
            raise ValueError('Different matched conditions')
        after = {d['condition'] for d in group if d['task_pass']}
        if prior_pass < after and all(d['safe'] and d['verified'] for d in group):
            choices.append((rank(group), index, mode))
    return min(choices)[2] if choices else None


def old_results(root, refs, stand):
    """Read and independently rescore the 32 previous both trials."""
    old = root/'lead'
    prior.verify_inputs(old)
    with (old/'checks/development.csv').open(newline='') as stream:
        records = [q for q in csv.DictReader(stream) if q['policy'] == 'both']
    by_name = {q['name']: q for q in records}
    if len(records) != 32 or len(by_name) != 32:
        raise ValueError('Incomplete comparison with the previous forecast')
    result = {}
    for ref in refs:
        c = study.lead.variant(ref.case, 'both')
        q = by_name[c['name']]
        path = old/'results'/(c['name']+'.npz')
        sha = study.digest(old/'plans'/(q['lane']+'.json'))
        d = score(path, c, q['lane'], sha, stand)
        if (q['plan_hash'] != sha or d['sha256'] != q['sha256']
                or d['task_pass'] != (q['task_pass'] == 'True')):
            raise ValueError('Changed historical comparison '+c['name'])
        result[c['condition']] = path, d
    return result


def summaries(pairs):
    for row in prior.summarize(pairs):
        group = [p for p in pairs if p['policy'] == row['policy']
                 and row['domain'] in ('all', p['domain'])]
        for field in ('stop_roll_deg', 'peak_cm', 'stance_mm', 'final_ticks'):
            values = [p['delta_'+field] for p in group if 'delta_'+field in p]
            row[field+'_down'] = sum(v < -1.e-8 for v in values)
            row[field+'_up'] = sum(v > 1.e-8 for v in values)
        yield row


def measure(root, refs, batches, results=None, validate=False):
    out = root/'brace'
    verify_inputs(out)
    folder = results or out/'results'
    with np.load(root/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        stand = {k: z[k] for k in ('body', 'rpy', 'feet', 'joints')}
    inputs = [(c, folder/(c['name']+'.npz'), lane, study.digest(out/'plans'/(lane+'.json')))
              for lane, items in batches.items() for c in items]
    missing = [path.name for _, path, _, _ in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)}/{len(inputs)} trials including {missing[0]}')
    grouped = {}
    if not validate:
        previous = old_results(root, refs, stand)
        for ref in refs:
            d = score(ref.file, ref.case, ref.lane, ref.plan, stand, ref.freeze)
            if d['sha256'] != ref.sha256 or d['task_pass'] != ref.passed:
                raise ValueError('Different D2 control '+d['name'])
            grouped[d['condition']] = {'base': (ref.case, ref.file, d)}
    for c, path, lane, sha in inputs:
        d = score(path, c, lane, sha, stand)
        group = grouped.setdefault(c['condition'], {})
        if d['policy'] in group:
            raise ValueError('Repeated profile '+d['name'])
        group[d['policy']] = c, path, d
    if len(grouped) != (16 if validate else 32):
        raise ValueError('Unexpected number of matched conditions')
    rows, pairs, contrasts = [], [], []
    for condition, group in grouped.items():
        if 'base' not in group or len(group) != (2 if validate else 3):
            raise ValueError('Incomplete matched pair')
        c0, before, base = group['base']
        rows.append(base)
        for mode, (c, after, d) in group.items():
            if mode == 'base':
                continue
            if c != study.variant(c0, mode):
                raise ValueError('Difference beyond the registered profile')
            pairs.append(pair(base, d, compare(before, after, c, stand)))
            if not validate:
                path, old = previous[condition]
                changes = compare(path, after, c, stand, against_both=True)
                contrasts.append(pair(old, d, changes))
            rows.append(d)
    name = 'validation' if validate else 'development'
    save_table(out/'checks'/(name+'.csv'), rows)
    for label, data in [(name, pairs), (name+'-vs-both', contrasts)]:
        if not data:
            continue
        totals = list(summaries(data))
        save_table(out/'checks'/(label+'-pairs.csv'), data)
        save_table(out/'checks'/(label+'-summary.csv'), totals)
        for d in totals:
            if d['domain'] == 'all':
                print(label, d['policy'], d['pairs'], 'passed', d['base_task_pass'], d['trial_task_pass'],
                      'lost', d['lost_task_pass'], 'gained', d['gained_task_pass'],
                      'safe', d['trial_safe'], 'verified', d['trial_verified'])
    return rows


def development(root, refs, batches, results=None):
    rows = measure(root, refs, batches, results)
    chosen = choose(rows)
    checks = root/'brace/checks'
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
        measure(root, refs, confirmation, results, validate=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path, help='Alternate NPZ directory')
    args = parser.parse_args()
    run(**vars(args))
