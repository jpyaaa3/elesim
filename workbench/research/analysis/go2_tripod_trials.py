"""Score post-freeze three-axis braking with the original motion and Stand rules."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..experiments import go2_tripod_trials as study
from .go2_delay_pairs import first_change
from .go2_lateral_validation import compare_pair
from .go2_precision_trials import outcome, save_table
from .go2_stability_followup import rate


INPUTS = 'ff6c09890b637ddab6dd390b626b4d3145bd55e58e540a578e9ff5e1200a4ec6'


def verify_inputs(out):
    lines = (out/'checks/inputs.sha256').read_text().splitlines(keepends=True)
    pinned = [s for s in lines if s.rstrip().split('  ', 1)[1] != 'plans/captureTest.json']
    if sha256(''.join(sorted(pinned)).encode()).hexdigest() != INPUTS:
        raise ValueError('Different capture trial inputs')
    for line in lines:
        expected, name = line.rstrip().split('  ', 1)
        if study.digest(out/name) != expected:
            raise ValueError('Changed input '+name)


def ramp(z, c):
    """Verify the clock, not a particular candidate's internal ramp shape."""
    release = c.get('n', 350)
    w = z['write']
    motion = np.array(c['cmd'])*c['scales']
    if (c.get('tail', 220) != 220 or release < 350 or not np.all(motion)
            or len(w) > release+220 or z['trace'].shape != (len(w), 39)
            or not np.isfinite(z['trace']).all() or not np.all(z['source'][:, 0] == 2)):
        raise ValueError('Invalid timing or controller ownership')
    measured = z['mu']
    if measured.shape != (4,) or not np.allclose(measured, .8*c.get('mu', 1.), rtol=1.e-6):
        raise ValueError('Different measured foot friction')
    # The final request is delivered at +0. From +24 onward every CTS
    # command must be zero, even when tripod acquisition takes another tick.
    normalized = z['trace'][release:, :3]/motion
    scale = normalized[:, 0]
    if (not len(scale) or not np.allclose(normalized, scale[:, None], rtol=0., atol=1.e-9)
            or abs(scale[0]-1.) > 1.e-9 or np.any(np.diff(scale) > 1.e-9)
            or np.any(scale < 0.) or np.any(scale[24:] != 0.)):
        raise ValueError('Invalid command or brake extending beyond 24 ticks')
    position = np.flatnonzero(w[:, 1])
    entry = int(position[0]) if len(position) else -1
    if (entry != int(z['entry']) or (entry >= 0 and entry < release+24)
            or (entry >= 0 and not np.all(w[entry:, 1] == 1))):
        raise ValueError('Invalid position handoff')
    return dict(measured_mu=float(measured[0]), position_after=entry-release if entry >= 0 else None,
                scale_at_6=float(scale[6]) if len(scale) > 6 else None,
                scale_at_12=float(scale[12]) if len(scale) > 12 else None,
                scale_at_18=float(scale[18]) if len(scale) > 18 else None,
                scale_at_24=float(scale[24]) if len(scale) > 24 else None)


def approach(stop, ref):
    """Separate forward travel from lateral drift at the fixed +24 deadline."""
    heading = np.deg2rad(stop[0, 6])
    forward = np.array([np.cos(heading), np.sin(heading)])
    feet = stop[:, 44:56].reshape(-1, 4, 3)
    reach = (feet[0, :2, :2]-stop[0, 1:3]) @ forward
    lag = 1000.*(ref['feet'][:2, 0]-reach)
    result = dict(release_fl_behind_mm=lag[0], release_fr_behind_mm=lag[1])
    if len(stop) > 24:
        distance = 1000.*(stop[24, 1:3]-stop[0, 1:3])
        result.update(forward_24_mm=distance @ forward,
                      lateral_24_mm=distance @ [-forward[1], forward[0]],
                      speed_24_mps=np.linalg.norm(stop[24, 14:16]),
                      yaw_rate_24_rad_s=stop[24, 19],
                      support_24_count=int((stop[24, 10:14] > 5.).sum()))
    return result


def score(f, c, lane, sha, ref, mode, freeze=None):
    d = rate(f, c, lane, sha, ref, mode, freeze)
    n = d['n']
    with np.load(f, allow_pickle=False) as z:
        d.update(ramp(z, c))
        r = z['rows']
        stop = r[n:]
        d.update(approach(stop, ref))
        j = int(np.argmax(abs(stop[:, 4:6]).max(axis=1)))
        phases = z['stages']
        events = np.flatnonzero(phases[1:] != phases[:-1])+1
        order = ' '.join(f'{i-n}:{phases[i][6:]}' for i in events if phases[i].startswith('place_'))
        ready = np.flatnonzero(stop[1:, 9])+1
        first = d['first_violation']
        d.update(plan_hash=sha, complete=bool(d['ticks'] == n+220 and not d['fault']),
                 max_tilt_deg=max(d['roll'], d['pitch']),
                 stop_roll_deg=float(abs(stop[:, 4]).max()), stop_pitch_deg=float(abs(stop[:, 5]).max()),
                 stop_tilt_tick=n+j, stop_min_support_n=float(stop[j, 10:14].min()),
                 stop_support_count=int((stop[j, 10:14] > 5.).sum()),
                 order=order, first_ready_after=int(ready[0]) if len(ready) else None,
                 first_violation_after=first-n if first is not None else None,
                 first_violation_phase=str(phases[first]) if first is not None else '',
                 tracking_error_pp=max(abs(d[k]-100.) for k in ('rx', 'ry', 'rw')))
        for i, leg in enumerate(('FL', 'FR', 'RL', 'RR')):
            d['release_'+leg+'_n'] = float(stop[0, 10+i])
            d['peak_tilt_'+leg+'_n'] = float(stop[j, 10+i])
    d['safe'] = bool(d['complete'] and d['initial'] and d['max_tilt_deg'] <= 10.
                     and not d['recovery'] and not d['reposition'])
    d['verified'] = bool(d['verified'] and d['audited'] and d['independent'] and d['solo'])
    return d


def compare(before, after, c):
    # Unlike a change in foot order, the new controller can change the
    # pre-handoff CTS request during braking. The moving portion stays fixed.
    n = c.get('n', 350)
    compare_pair(before, after, n)
    with np.load(before, allow_pickle=False) as a, np.load(after, allow_pickle=False) as b:
        np.testing.assert_array_equal(a['trace'][:n+1, :3], b['trace'][:n+1, :3])
        request = first_change(a['trace'][:, :3], b['trace'][:, :3])
        motor = first_change(a['write'], b['write'])
        state = first_change(a['rows'][:, 1:56], b['rows'][:, 1:56])
        if request is not None and not n < request < n+24:
            raise ValueError('Command change outside the 24-tick brake')
        if motor is not None and motor < (request if request is not None else n+24):
            raise ValueError('Motor changed before modified request or placement')
        if state is not None and (motor is None or state <= motor):
            raise ValueError('State changed before a different motor output')
        if motor is None and (len(a['write']) != len(b['write']) or str(a['fault']) != str(b['fault'])):
            raise ValueError('Different end without a changed motor output')
        return dict(first_request_change=request, first_motor_change=motor, first_state_change=state,
                    changed_ramp=request is not None, common_end=min(len(a['write']), len(b['write'])))


def pair(base, trial, changes):
    if base['condition'] != trial['condition'] or base['n'] != trial['n']:
        raise ValueError('Not a common condition')
    p = dict(condition=base['condition'], key=base['key'], release=base['n'], **changes)
    for key in ('task_pass', 'stand', 'home', 'safe', 'verified'):
        p[key] = outcome(base[key], trial[key])
    for name, source in [('base', base), ('capture', trial)]:
        for field in ('name', 'sha256', 'ticks', 'task_pass', 'safe', 'verified', 'first_violation',
                      'first_cause', 'fault', 'position_after', 'order', 'rx', 'ry', 'rw', 'roll', 'pitch',
                      'stop_roll_deg', 'stop_pitch_deg', 'stop_tilt_tick', 'stop_support_count',
                      'release_fl_behind_mm', 'release_fr_behind_mm', 'forward_24_mm',
                      'lateral_24_mm', 'speed_24_mps', 'yaw_rate_24_rad_s', 'support_24_count',
                      'peak_cm', 'stop_cm', 'stop_deg', 'stance_mm', 'final_ticks'):
            p[name+'_'+field] = source.get(field)
    p['both_complete'] = base['complete'] and trial['complete']
    for field in ('roll', 'pitch', 'peak_cm', 'stop_cm', 'stop_deg', 'stance_mm', 'final_ticks'):
        # A fall shortens the endpoint window. Never count incomplete travel
        # as a shorter stopping distance than the paired successful trajectory.
        p['delta_'+field] = trial[field]-base[field] if p['both_complete'] else None
    return p


def groups(rows, size):
    if len(rows) != 2*size:
        raise ValueError('Incomplete matched trials')
    result = {}
    for mode in ('base', 'capture'):
        subset = [r for r in rows if r['mode'] == mode]
        if (Counter(r['key'] for r in subset) != {k: size//4 for k in study.KEYS}
                or len({r['condition'] for r in subset}) != size):
            raise ValueError('Missing or duplicate matched conditions')
        result[mode] = {r['condition']: r for r in subset}
    if result['base'].keys() != result['capture'].keys() or any(
            result['base'][k]['key'] != r['key'] for k, r in result['capture'].items()):
        raise ValueError('Mismatched keys or conditions')
    return result


def choose(rows):
    by_mode = groups(rows, 16)
    before = {k for k, r in by_mode['base'].items() if r['task_pass']}
    if len(before) != 12 or not all(r['verified'] for r in by_mode['base'].values()):
        raise ValueError('Unexpected 12/16 D2 reference')
    after = {k for k, r in by_mode['capture'].items() if r['task_pass']}
    if before < after and all(r['verified'] and r['safe'] for r in by_mode['capture'].values()):
        return 'capture'
    return None


def summaries(rows):
    for mode in ('base', 'capture'):
        for axis in ('all', *study.KEYS):
            data = [d for d in rows if d['mode'] == mode and axis in ('all', d['key'])]
            worst = max(data, key=lambda r: r['max_tilt_deg'])
            shortest = min(data, key=lambda r: r['final_ticks'])
            full = [d for d in data if d['complete']]
            longest = max(full, key=lambda r: r['peak_cm']) if full else None
            yield dict(mode=mode, key=axis, cases=len(data), completed=len(full),
                       passed=sum(bool(r['task_pass']) for r in data),
                       gained=sum(r['gained'] for r in data), lost=sum(r['lost'] for r in data),
                       faults=sum(bool(r['fault']) for r in data), safe=sum(r['safe'] for r in data),
                       verified=sum(r['verified'] for r in data),
                       max_roll=max(r['roll'] for r in data), max_pitch=max(r['pitch'] for r in data),
                       worst_tilt_case=worst['condition'], worst_tilt_deg=worst['max_tilt_deg'],
                       shortest_home_case=shortest['condition'], min_home_ticks=shortest['final_ticks'],
                       longest_completed_case=longest['condition'] if longest else None,
                       max_completed_peak_cm=longest['peak_cm'] if longest else None,
                       max_tracking_error_pp=max(r['tracking_error_pp'] for r in data))


def measure(root, refs, cases, results=None, *, validate=False):
    out = root/'capture'
    verify_inputs(out)
    lane = 'captureTest' if validate else 'captureDev'
    sha = study.digest(out/'plans'/(lane+'.json'))
    folder = results or out/'results'
    with np.load(root/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        ref = {k: z[k] for k in ('body', 'feet', 'joints', 'rpy')}
    if len(cases) != 16 or len({c['name'] for c in cases}) != 16:
        raise ValueError('Expected 16 unique registered trials')
    files = {c['name']: folder/(c['name']+'.npz') for c in cases}
    missing = [path for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)}/16 trials including {missing[0]}')
    cohort = {}
    if not validate:
        for control in refs:
            d = score(control.file, control.case, control.lane, control.plan, ref, 'base', control.freeze)
            if d['sha256'] != control.sha256 or d['task_pass'] != control.passed:
                raise ValueError('Earlier D2 score changed '+d['name'])
            cohort[d['condition']] = {'base': (control.case, control.file, d)}
    for c in cases:
        mode = c['event_stop'].get('three_axis', 'base')
        if mode != 'capture' and not (validate and mode == 'base'):
            raise ValueError('Unexpected profile')
        path = files[c['name']]
        d = score(path, c, lane, sha, ref, mode)
        group = cohort.setdefault(c['condition'], {})
        if mode in group:
            raise ValueError('Repeated outcome for '+c['condition'])
        group[mode] = c, path, d
    rows, pairs = [], []
    for group in cohort.values():
        if set(group) != {'base', 'capture'}:
            raise ValueError('Incomplete pair')
        c0, before, base = group['base']
        c, after, trial = group['capture']
        if study.variant(c0) != c:
            raise ValueError('Additional parameter changed')
        contrast = pair(base, trial, compare(before, after, c))
        base.update(lost=False, gained=False)
        trial.update(lost=contrast['task_pass'] == 'lost', gained=contrast['task_pass'] == 'gained')
        rows.extend((base, trial))
        pairs.append(contrast)
    groups(rows, 8 if validate else 16)
    label = 'validation' if validate else 'development'
    checks = out/'checks'
    save_table(checks/(label+'.csv'), rows)
    save_table(checks/(label+'-pairs.csv'), pairs)
    summary = list(summaries(rows))
    save_table(checks/(label+'-summary.csv'), summary)
    for d in summary:
        if d['key'] == 'all':
            print(label, d['mode'], d['passed'], '/', d['cases'], 'gained', d['gained'], 'lost', d['lost'],
                  'safe', d['safe'], 'verified', d['verified'], 'max tilt', d['worst_tilt_deg'],
                  d['worst_tilt_case'], 'min Home', d['min_home_ticks'], d['shortest_home_case'])
    return rows


def development(root, refs, cases, results=None):
    chosen = choose(measure(root, refs, cases, results))
    checks = root/'capture/checks'
    verdict = dict(chosen=chosen, inputs=INPUTS, registration=study.digest(checks/'registration.json'),
                   measurements=study.digest(checks/'development.csv'))
    study.immutable(checks/'candidate.json', verdict, create=True)
    print('Eligible for confirmation', chosen)
    return chosen


def run(root, validate=False, results=None):
    refs, cases, fresh = study.register(root)
    chosen = development(root, refs, cases, results)
    if validate:
        confirmation = study.validation(root, fresh, chosen)
        measure(root, refs, confirmation, results, validate=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path, help='Alternate study NPZ directory')
    run(**vars(parser.parse_args()))
