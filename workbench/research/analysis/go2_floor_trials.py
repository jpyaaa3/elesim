"""Score floor-return trials against the unchanged timed-settle safety and task gates."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ..experiments import go2_floor_trials as study
from . import go2_lead_scope as scope
from . import go2_lead_trials as trial
from . import go2_settle_trials as parent
from .go2_lateral_support import physical
from .go2_precision_trials import save_table
from .go2_robustness_margins import terminal


INPUTS = '6bbfcc394f491eafce4fe47c4fe7b42b623ef259b970ab527f99f65267335058'
REGISTRATION = '9898faf4e305db69a14c6c5be2fb6fda46abf17c4db1e70606198160da99a079'


def verify_inputs(root):
    from . import go2_scope_replay as replay
    out = root/'floor'
    if study.digest(out/'checks/registration.json') != REGISTRATION:
        raise ValueError('Different floor registration')
    for path, sha in [(out, INPUTS),
                      (root/'settle', '4298c0158bc3276d668b2e42af507fff5cc83a8996bcdad08e2586b93e0fcb78')]:
        index = path/'checks/inputs.sha256'
        if study.digest(index) != sha:
            raise ValueError('Changed input index '+path.name)
        for line in index.read_text().splitlines():
            expected, name = line.split('  ', 1)
            if study.digest(path/name) != expected:
                raise ValueError('Changed input '+name)
    for name in ('go2_floor_return', 'go2_timed_settle', 'go2_arm_settle', 'go2_lead_admission',
                 'go2_lateral_damping', 'go2_repair_finish', 'go2_compound_finish', 'go2_observation_lead'):
        source = Path(study.__file__).with_name(name+'.py')
        if study.digest(source) != study.digest(out/'src'/source.name):
            raise ValueError('Changed replay module '+name)
    for module in (replay.controller, replay.equations):
        source = Path(module.__file__)
        if study.digest(source) != study.digest(out/'src/home_gait'/source.name):
            raise ValueError('Changed observation reconstruction')
    if (study.digest(root/'settle/src/home_gait/loaded_stand.npz') !=
            study.digest(out/'src/home_gait/loaded_stand.npz')):
        raise ValueError('Changed Stand reference')


def floor_trace(z, n):
    """Count each low observation once, including the tick that first loses load."""
    rows, stages, data = z['rows'], z['stages'], z['floor_trace']
    m = len(rows)
    if (data.shape != (m, 3) or not np.isfinite(data).all()
            or not np.array_equal(data[:, 0], np.arange(m))
            or not np.array_equal(data[-1, 1:], [0., 1.])
            or (data[:, 2] <= 0.).any() or (data[:, 2] > 1.).any()):
        raise ValueError('Invalid floor trace or terminal marker')
    active = stages[:-1] == 'settle'
    sensed = z['domain_sensed'][:-1, 6:10].min(1)
    low = active & (sensed <= 5.)
    counts = np.cumsum(low)
    if (not np.array_equal(data[:-1, 1], counts) or active[:n+24].any()
            or not (z['write'][active, 1] == 1).all()):
        raise ValueError('Invalid low-load count, phase or position ownership')
    high = active & ~low
    rebound = np.flatnonzero(high[:-2] & high[1:-1] & low[2:])+2
    scaled = np.flatnonzero(active & (data[:-1, 2] < 1.))
    # Hold does not call apply(). Its last recorded scale is not a new intervention.
    changes = np.diff(data[:-1, 2], prepend=1.) != 0.
    if np.any(changes & ~active) or (len(scaled) and (not len(rebound) or scaled[0] < rebound[0])):
        raise ValueError('Floor reduction outside a confirmed re-unload')
    first = int(scaled[0]) if len(scaled) else None
    info = dict(low_observations=int(low.sum()), scaled_ticks=len(scaled), first_scaled=first,
                first_loss=int(np.flatnonzero(low)[0]) if low.any() else None,
                rebound_tick=int(rebound[0]) if len(rebound) else None,
                minimum_scale=float(data[:, 2].min()))
    if first is not None:
        info.update(first_scaled_ms=10*(first-n), scaled_sensed_load_n=float(sensed[first]),
                    scaled_actual_load_n=float(rows[first, 10:14].min()))
    return info


def replay_floor(z, c, ref, enabled):
    """Rebuild every post-release goal from delivered states and the recorded CTS torque."""
    from . import go2_scope_replay as replay
    from ..experiments.go2_floor_return import FloorReturn
    from ..experiments.go2_timed_settle import TimedSettle

    n = c['n']
    rows, writes, stages = z['rows'], z['write'], z['stages']
    trace, floor = z['trace'], z['floor_trace']
    delta = parent.correction_trace(z, True)
    result = floor_trace(z, n)
    result.update(max_write_error=0., max_correction_error=0., four_accepted=None,
                  early_tick=None, added_ticks=int(np.any(delta, axis=1).sum()),
                  peak_added_rad=float(abs(delta).max()))
    if delta[:n].any():
        raise ValueError('Correction during walking')
    if len(rows) <= n:
        return result
    measured = ({k: z['capture_'+k] for k in ('joints', 'feet', 'body', 'rpy')}
                if c['pose'] == 'capture' else ref)
    failed, metric = physical(rows[n:], measured)
    result.update(terminal(rows[n:, 9] > 0, failed, metric, rows[n:, 10:14]))
    if result['complete']:
        result.update(deadline_foot=metric['worst_foot'][121], deadline_xy_mm=metric['max_xy_mm'][121],
                      deadline_omega_rad_s=metric['omega_rad_s'][121], deadline_speed_mm_s=metric['speed_mm_s'][121])
    x = replay.delivered(z, c, rows)
    finish = replay.braking(c, z['stand'], ref, enabled, replay.observation(x[n]))
    floor_control, timed = FloorReturn(), TimedSettle()
    finish.floor_return = floor_control
    entry = accepted = None
    for k in range(n, len(writes)):
        age, s = k-n, replay.observation(x[k])
        if getattr(finish, 'departing', None) is not None:
            finish.observe_release(age, s)
        ramp = finish.ramp_factor(age) if isinstance(finish, replay.RepairFinish) else max(0., 1.-age/24.)
        if abs(trace[k, :3]-ramp*trace[n-1, :3]).max() > 1.e-12:
            raise ValueError('Changed release command')
        if enabled and age >= 24:
            finish.projection = replay.lead.propagate(s)
        tau = trace[k, 15:27]
        raw = finish.command(s, tau) if age >= 24 else None
        if floor[k, 1] != floor_control.losses or abs(floor[k, 2]-floor_control.scale) > 1.e-9:
            raise ValueError('Floor count or scale differs from delayed replay')
        goal = raw
        if raw is not None:
            if entry is None:
                entry = k
            if len(finish.done) == 4 and finish.leg is None and accepted is None:
                accepted = k
            early = timed.early
            goal = timed.apply(finish, s, raw)
            if not early and timed.early:
                result['early_tick'] = k
        if delta[k].any() and (accepted is None or k >= accepted+60 or s.loads.min() <= 5.
                               or goal is None or finish.leg is not None or finish.fault):
            raise ValueError('Timed damping outside the original acceptance window')
        expected = goal-raw if goal is not None else np.zeros(12)
        error = float(abs(expected-delta[k]).max())
        if error > replay.TOLERANCE or bool(expected.any()) != bool(delta[k].any()):
            raise ValueError('Timed damping changed')
        result['max_correction_error'] = max(error, result['max_correction_error'])
        error = replay.check_write(writes[k], tau, goal, finish.phase, stages[k])
        result['max_write_error'] = max(error, result['max_write_error'])
    if int(z['entry']) != (-1 if entry is None else entry):
        raise ValueError('Changed position ownership')
    result['four_accepted'] = accepted
    return result


def scored(file, c, lane, sha, ref):
    if not c.get('floor_return'):
        with np.load(file, allow_pickle=False) as z:
            if 'floor_trace' in z:
                raise ValueError('Unexpected floor intervention on the control')
        return parent.scored(file, c, lane, sha, ref)
    d = scope.scored(file, c, lane, sha, ref)
    with np.load(file, allow_pickle=False) as z:
        d.update(replay_floor(z, c, ref, d['enabled']), policy='floor_return')
        d.update(parent.stop_clock(z, c['n']))
    return d


def check_prefix(a, b, first, scaled):
    if first is None:
        if scope.exact(a, b) or not np.array_equal(a['settle_trace'], b['settle_trace']):
            raise ValueError('Different physical output without a motor change')
        return
    if scaled is None or first < scaled or b['stages'][first] != 'settle':
        raise ValueError('Motor change without a preceding floor reduction')
    for k in ('rows', 'domain_sensed', 'knee_z', 'stages', 'trace', 'lead_trace', 'settle_trace'):
        if k in a or k in b:
            if k not in a or k not in b or not np.array_equal(a[k][:first+1], b[k][:first+1]):
                raise ValueError('Different prefix '+k)
    if (not np.array_equal(a['write'][:first], b['write'][:first])
            or not np.array_equal(a['write'][first, :7], b['write'][first, :7])
            or a['write'][first, 1] != 1):
        raise ValueError('Changed ownership or earlier motor command')


def compare(before, after, c, old, new):
    diff = trial.compare(before, after, c)
    first = diff['first_write_change']
    if old['enabled'] != new['enabled'] or old['four_accepted'] != new['four_accepted']:
        raise ValueError('Changed admission or landing time')
    with np.load(before, allow_pickle=False) as a, np.load(after, allow_pickle=False) as b:
        check_prefix(a, b, first, new['first_scaled'])
        diff.update(parent.response(a['rows'], first, 'base'))
        diff.update(parent.response(b['rows'], first, 'trial'))
        if first is not None:
            diff.update(first_write_after_ms=(first-c['n'])*10,
                        first_delta_rad=float(abs(a['write'][first, 7:]-b['write'][first, 7:]).max()))
    diff.update(activation=new['four_accepted'], response_clock_tick=first,
                margin_to_prior_failure=(old['first_violation']-first
                                         if first is not None and old['first_violation'] is not None else None))
    for key in ('low_observations', 'scaled_ticks', 'first_scaled', 'first_loss', 'rebound_tick',
                'minimum_scale', 'scaled_sensed_load_n', 'scaled_actual_load_n'):
        diff[key] = new.get(key)
    out = trial.pair(old, new, diff)
    for prefix, d in [('base', old), ('trial', new)]:
        for key in ('first_stand', 'revoked_at', 'revoked_cause', 'stable_from', 'deadline_cause',
                    'deadline_xy_mm', 'feet100_gap_mm', 'load100_gap_n', 'max_write_error',
                    'max_correction_error', 'stop_deg', 'stop_cm', 'brake_p95_ms', 'brake_max_ms',
                    'max_air_s', 'added_ticks', 'early_tick', 'peak_added_rad'):
            out[prefix+'_'+key] = d.get(key)
    return out


def allowed(pairs):
    if (len(pairs) != 24 or len({p['condition'] for p in pairs}) != 24
            or {p['condition'] for p in pairs if not p['base_task_pass']} != {'N-settle-X1-AQ'}):
        raise ValueError('Expected 24 development comparisons and one prior failure')
    return all(p['base_verified'] and p['trial_verified'] and p['trial_safe']
               and (not p['base_task_pass'] or p['trial_task_pass']) for p in pairs)


def measure(root, refs, batch, results, validate):
    out = root/'floor'
    folder = results or out/'results'
    lane = 'floorTest' if validate else 'floorDev'
    sha = study.digest(out/'plans'/(lane+'.json'))
    with np.load(out/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        ref = dict(z)
    files = [(c, folder/(c['name']+'.npz')) for c in batch]
    missing = [f.name for _, f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} trials, first {missing[0]}')
    grouped = {}
    for r in refs:
        d = scored(r.file, r.case, r.lane, r.plan, ref)
        if d['sha256'] != r.sha256 or d['task_pass'] != r.passed:
            raise ValueError('Changed timed settling score '+r.case['name'])
        grouped[r.case['condition']] = {'timed_settle': (r.case, r.file, d)}
    for c, file in files:
        d = scored(file, c, lane, sha, ref)
        group = grouped.setdefault(c['condition'], {})
        if d['policy'] in group:
            raise ValueError('Duplicate condition '+c['name'])
        group[d['policy']] = c, file, d
    if len(grouped) != (8 if validate else 24):
        raise ValueError('Incomplete floor comparison')
    records, pairs = [], []
    for group in grouped.values():
        c, before, old = group['timed_settle']
        candidate, after, new = group['floor_return']
        if candidate != study.corrected(c):
            raise ValueError('Non-matching trial '+c['name'])
        records.extend([old, new])
        pairs.append(compare(before, after, candidate, old, new))
    totals = [row for row in trial.summarize(pairs) if row['pairs']]
    name = 'validation' if validate else 'development'
    for suffix, data in [('', records), ('-pairs', pairs), ('-summary', totals)]:
        save_table(out/'checks'/(name+suffix+'.csv'), data)
    row = totals[0]
    print(name, len(pairs), 'changed', row['changed'], 'passed', row['base_task_pass'],
          row['trial_task_pass'], 'lost', row['lost_task_pass'], 'gained', row['gained_task_pass'],
          'safe', row['trial_safe'], 'verified', row['trial_verified'])
    return pairs


def development(root, refs, batch, results=None):
    verify_inputs(root)
    passed = allowed(measure(root, refs, batch, results, False))
    checks = root/'floor/checks'
    decision = dict(chosen='floor_return' if passed else None, inputs=INPUTS, registration=REGISTRATION,
                    measurements=study.digest(checks/'development.csv'),
                    pairs=study.digest(checks/'development-pairs.csv'))
    study.immutable(checks/'candidate.json', decision, create=True)
    return passed


def run(root, validate=False, results=None):
    refs, batch, fresh = study.register(root)
    passed = development(root, refs, batch, results)
    if validate:
        if not passed:
            raise ValueError('Development gate failed')
        measure(root, [], study.validation(root, fresh), results, True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path)
    run(**vars(parser.parse_args()))
