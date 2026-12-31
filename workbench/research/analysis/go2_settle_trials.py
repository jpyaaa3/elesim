"""Replay 20 ms terminal feedback and audit the measured stop independently."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..experiments import go2_settle_trials as study
from . import go2_lead_scope as scope
from . import go2_lead_trials as trial
from .go2_lateral_support import physical
from .go2_precision_trials import save_table
from .go2_robustness_margins import terminal


INPUTS = '2e4014d1e6f07b9a84cdb90ef7d0f2b73f690b69063cb7fa309b31785e713392'


def verify_inputs(root):
    from . import go2_scope_replay as replay
    out = root/'settle'
    scope.verify_inputs(root/'scope')
    lines = (out/'checks/inputs.sha256').read_text().splitlines(keepends=True)
    fixed = [line for line in lines if '  plans/settleCheck' not in line]
    if sha256(''.join(sorted(fixed)).encode()).hexdigest() != INPUTS:
        raise ValueError('Different timed settling source or development inputs')
    for line in fixed:
        expected, name = line.strip().split('  ', 1)
        if study.digest(out/name) != expected:
            raise ValueError('Changed input '+name)
    for name in ('go2_timed_settle', 'go2_arm_settle', 'go2_lead_admission', 'go2_lateral_damping',
                 'go2_repair_finish', 'go2_compound_finish', 'go2_observation_lead'):
        src = Path(study.__file__).with_name(name+'.py')
        active, recorded = study.digest(src), study.digest(out/'src'/src.name)
        # The instrumented controller adds only an opt-in floor_return hook.
        # No instance is attached during this study. The historical input must
        # still match its pinned hash, and replay checks every motor write.
        if name == 'go2_compound_finish' and (recorded,active) == (
                '733a2d1fe13879e237ae87fb2fdad3bd8fdceb9fbc40d0bf880faff8dc2a5d66',
                '897eb156afca54c4b2b8f338c2f3679784b40e68985dd29f85c8e6001985f3f9'):
            continue
        if active != recorded:
            raise ValueError('Different replay source '+name)
    for module in (replay.controller, replay.equations):
        code = Path(module.__file__)
        if study.digest(code) != study.digest(out/'src/home_gait'/code.name):
            raise ValueError('Changed leg order or sensor reconstruction')
    if (study.digest(root/'scope/src/home_gait/loaded_stand.npz') !=
            study.digest(out/'src/home_gait/loaded_stand.npz')):
        raise ValueError('Changed standing reference')


def correction_trace(z, timed):
    k = len(z['rows'])
    if ('settle_trace' in z) != timed:
        raise ValueError('Wrong settling trace presence')
    if not timed:
        return np.zeros((k, 12))
    data = z['settle_trace']
    if (data.shape != (k, 13) or not np.isfinite(data).all()
            or not np.array_equal(data[:, 0], np.arange(k))):
        raise ValueError('Invalid settling trace length, values or timestamps')
    delta = data[:, 1:]
    active = np.any(delta[:-1] != 0., axis=1)
    if (np.max(abs(delta)) > .015000001 or delta[-1].any()
            or not np.all(np.isin(z['stages'][:-1][active], ['settle', 'hold']))
            or not np.all(z['write'][active, 1] == 1)):
        raise ValueError('Invalid terminal correction phase, owner or angle')
    return delta


def replay_stop(z, c, ref, enabled):
    """Rebuild position writes from delayed observations without advancing physics."""
    from . import go2_scope_replay as replay
    from ..experiments.go2_timed_settle import TimedSettle

    n = c['n']
    rows, writes, trace, stages = z['rows'], z['write'], z['trace'], z['stages']
    delta = correction_trace(z, bool(c.get('timed_settle')))
    times = np.flatnonzero(np.any(delta, axis=1))
    first = int(times[0]) if times.size else None
    measured = ({k: z['capture_'+k] for k in ('joints', 'feet', 'body', 'rpy')}
                if c['pose'] == 'capture' else ref)
    result = dict(first_correction=first, added_ticks=len(times),
                  peak_added_rad=float(np.max(abs(delta))), early_tick=None, four_accepted=None,
                  max_write_error=0., max_correction_error=0.)
    if len(rows) <= n:
        if len(times):
            raise ValueError('Changed output before the stop')
        return result
    failures, metrics = physical(rows[n:], measured)
    result.update(terminal(rows[n:, 9] > 0, failures, metrics, rows[n:, 10:14]))
    if result['complete']:
        result.update(deadline_foot=metrics['worst_foot'][121],
                      deadline_xy_mm=metrics['max_xy_mm'][121],
                      deadline_omega_rad_s=metrics['omega_rad_s'][121],
                      deadline_speed_mm_s=metrics['speed_mm_s'][121])
    x = replay.delivered(z, c, rows)
    finish = replay.braking(c, z['stand'], ref, enabled, replay.observation(x[n]))
    policy = TimedSettle() if c.get('timed_settle') else None
    accepted = entry = None
    if delta[:n].any():
        raise ValueError('Changed output before the stop')
    for k in range(n, len(writes)):
        age = k-n
        s = replay.observation(x[k])
        if getattr(finish, 'departing', None) is not None:
            finish.observe_release(age, s)
        scale = finish.ramp_factor(age) if isinstance(finish, replay.RepairFinish) else max(0., 1.-age/24.)
        np.testing.assert_allclose(trace[k, :3], scale*trace[n-1, :3], atol=1.e-12, rtol=0.)
        torque = trace[k, 15:27]
        if enabled and age >= 24:
            finish.projection = replay.lead.propagate(s)
        uncorrected = finish.command(s, torque) if age >= 24 else None
        goal = uncorrected
        if goal is not None:
            if entry is None:
                entry = k
            if len(finish.done) == 4 and finish.leg is None and accepted is None:
                accepted = k
            if policy is not None:
                was_early = policy.early
                goal = policy.apply(finish, s, goal)
                if not was_early and policy.early:
                    result['early_tick'] = k
        if delta[k].any() and (accepted is None or k >= accepted+60 or s.loads.min() <= 5.
                               or goal is None or finish.leg is not None or finish.fault):
            raise ValueError('Correction outside four-foot acceptance')
        expected = goal-uncorrected if goal is not None else np.zeros(12)
        err = float(np.max(abs(expected-delta[k])))
        if err > replay.TOLERANCE or bool(expected.any()) != bool(delta[k].any()):
            raise ValueError('Recorded correction differs from delivered-sensor replay')
        result['max_correction_error'] = max(result['max_correction_error'], err)
        error = replay.check_write(writes[k], torque, goal, finish.phase, stages[k])
        result['max_write_error'] = max(result['max_write_error'], error)
    if int(z['entry']) != (-1 if entry is None else entry):
        raise ValueError('Position controller handover changed')
    result['four_accepted'] = accepted
    if first is not None:
        result.update(first_correction_after=first-n, first_delivered_load_n=float(x[first, 6:10].min()),
                      first_actual_load_n=float(rows[first, 10:14].min()),
                      first_omega_rad_s=metrics['omega_rad_s'][first-n],
                      next_omega_rad_s=metrics['omega_rad_s'][first+1-n])
    return result


def stop_clock(z, n):
    """Control only. Separate the full physics cycle and the brake interval."""
    elapsed, cycle = z['elapsed_ms'], z['cycle_ms']
    if (cycle.shape != elapsed.shape or len(cycle) != len(z['write'])
            or not np.all(np.isfinite(cycle)) or np.any(cycle < elapsed)):
        raise ValueError('Inconsistent 100 Hz clock records')
    result = {}
    for name, times in [('brake', elapsed[n:]), ('cycle', cycle[n:])]:
        if len(times):
            for level in (50, 95, 99):
                result[f'{name}_p{level}_ms'] = float(np.percentile(times, level))
            result[name+'_max_ms'] = float(max(times))
            result[name+'_over10_ticks'] = int(np.sum(times > 10.))
    return result


def scored(file, c, lane, sha, ref):
    d = scope.scored(file, c, lane, sha, ref)
    d['policy'] = 'timed_settle' if c.get('timed_settle') else 'admit'
    with np.load(file, allow_pickle=False) as z:
        d.update(replay_stop(z, c, ref, d['enabled']))
        d.update(stop_clock(z, c['n']))
    return d


def check_prefix(a, b, first):
    """A leg modification at k must be the logged delta and can affect only k+1 onward."""
    if first is None:
        if scope.exact(a, b):
            raise ValueError('Unchanged controller changed physical output')
        return
    for field in ('rows', 'domain_sensed', 'knee_z', 'stages', 'trace', 'lead_trace'):
        if field in a or field in b:
            if not np.array_equal(a[field][:first+1], b[field][:first+1]):
                raise ValueError('Different observation or control before correction '+field)
    if (not np.array_equal(a['write'][:first], b['write'][:first])
            or not np.array_equal(a['write'][first, :7], b['write'][first, :7])
            or not np.array_equal(b['write'][first, 7:]-a['write'][first, 7:],
                                  b['settle_trace'][first, 1:])):
        raise ValueError('First write differs from recorded correction')


def response(rows, first, label):
    """Measure both physical paths on the same clock, starting before the first changed write."""
    if first is None:
        return {}
    data = {}
    for offset in (0, 1, 3, 10):
        if first+offset >= len(rows):
            break
        r = rows[first+offset]
        prefix = f'{label}_at_{offset*10}ms_'
        data[prefix+'omega_rad_s'] = float(np.linalg.norm(r[17:20]))
        data[prefix+'speed_mm_s'] = float(np.linalg.norm(r[14:17])*1000.)
        data[prefix+'min_load_n'] = float(min(r[10:14]))
    return data


def compare(before, after, c, old, new):
    diff = trial.compare(before, after, c)
    first = new['first_correction']
    if (diff['first_write_change'] != first or old['enabled'] != new['enabled']
            or old['four_accepted'] != new['four_accepted']):
        raise ValueError('Changed admission, timeline or first output')
    with np.load(before, allow_pickle=False) as a, np.load(after, allow_pickle=False) as b:
        check_prefix(a, b, first)
        diff.update(response(a['rows'], first, 'base'), response_clock_tick=first)
        diff.update(response(b['rows'], first, 'trial'))
    diff.update(activation=new['four_accepted'], early_tick=new['early_tick'],
                peak_added_rad=new['peak_added_rad'], added_ticks=new['added_ticks'],
                margin_to_prior_failure=(old['first_violation']-first
                                         if first is not None and old['first_violation'] else None))
    result = trial.pair(old, new, diff)
    for label, d in [('base', old), ('trial', new)]:
        for key in ('first_stand', 'revoked_at', 'revoked_cause', 'stable_from', 'deadline_cause',
                    'declared_omega_gap', 'deadline_xy_mm', 'feet100_gap_mm', 'load100_gap_n',
                    'estimate_joint_rad', 'max_write_error', 'stop_deg', 'stop_cm',
                    'brake_p95_ms', 'brake_max_ms', 'brake_over10_ticks'):
            result[label+'_'+key] = d.get(key)
    return result


def allowed(pairs):
    if (len(pairs) != 32 or {(p['domain'], p['key']) for p in pairs} !=
            {(d, k) for d in study.DOMAINS for k in study.KEYS}
            or sum(p['task_pass'] in ('lost', 'retained') for p in pairs) != 30):
        raise ValueError('Incomplete former 30/32 cohort')
    return bool(all(p['base_safe'] and p['base_verified'] and p['trial_safe'] and p['trial_verified']
                    and p['task_pass'] != 'lost' for p in pairs)
                and any(p['task_pass'] == 'gained' for p in pairs))


def measure(root, refs, batches, results, validate):
    out = root/'settle'
    folder = results or out/'results'
    with np.load(out/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        ref = dict(z)
    files = [(c, folder/(c['name']+'.npz'), lane, study.digest(out/'plans'/(lane+'.json')))
             for lane, batch in batches.items() for c in batch]
    missing = [f.name for c, f, lane, sha in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)}/{len(files)} trials, first {missing[0]}')
    grouped = {}
    if not validate:
        for item in refs:
            d = scored(item.file, item.case, item.lane, item.plan, ref)
            if d['sha256'] != item.sha256 or d['task_pass'] != item.passed:
                raise ValueError('Changed admission result '+d['name'])
            grouped[d['condition']] = {'admit': (item.case, item.file, d)}
    for c, path, lane, sha in files:
        d = scored(path, c, lane, sha, ref)
        group = grouped.setdefault(c['condition'], {})
        if d['policy'] in group:
            raise ValueError('Duplicate condition '+c['name'])
        group[d['policy']] = c, path, d
    if len(grouped) != (16 if validate else 32):
        raise ValueError('Incomplete cohorts')
    records, pairs = [], []
    for group in grouped.values():
        c, before, old = group['admit']
        candidate, after, new = group['timed_settle']
        if candidate != study.corrected(c):
            raise ValueError('Inputs differ outside the terminal intervention')
        records.extend([old, new])
        pairs.append(compare(before, after, candidate, old, new))
    name = 'validation' if validate else 'development'
    totals = list(trial.summarize(pairs))
    for suffix, data in [('', records), ('-pairs', pairs), ('-summary', totals)]:
        save_table(out/'checks'/(name+suffix+'.csv'), data)
    summary = totals[0]
    print(name, len(pairs), 'changed', summary['changed'], 'passed', summary['base_task_pass'],
          summary['trial_task_pass'], 'lost', summary['lost_task_pass'], 'gained', summary['gained_task_pass'],
          'safe', summary['trial_safe'], 'verified', summary['trial_verified'])
    return pairs


def development(root, refs, batches, results=None):
    verify_inputs(root)
    passed = allowed(measure(root, refs, batches, results, False))
    checks = root/'settle/checks'
    decision = dict(chosen='timed_settle' if passed else None, inputs=INPUTS,
                    registration=study.digest(checks/'registration.json'),
                    measurements=study.digest(checks/'development.csv'),
                    pairs=study.digest(checks/'development-pairs.csv'))
    study.immutable(checks/'candidate.json', decision, create=True)
    return passed


def run(root, validate=False, results=None):
    refs, batches, fresh = study.register(root)
    passed = development(root, refs, batches, results)
    if validate:
        if not passed:
            raise ValueError('No eligible timed settling candidate')
        measure(root, [], study.validation(root, fresh), results, True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path)
    run(**vars(parser.parse_args()))
