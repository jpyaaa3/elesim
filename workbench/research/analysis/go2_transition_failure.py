"""Read-only probe of terminal T braking and an earlier tripod selection.

This does not run the controller on new physics. Reconstructed writes and
decision points are conditional on the original measured state sequence.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .go2_arm_settle import yaw_entry
from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_transitions import score, write_table
from .go2_lateral_revoke import sample
from .go2_lateral_support import FEET, physical
from .go2_repair_audit import first_violation, match
from ..experiments.go2_arm_settle import ArmSettle, footprint
from ..experiments.go2_repair_finish import RepairFinish


FOCUS = ('T00r1-D2-WE', 'T01r1-D2-WE', 'T05r0-D2-WQ')
CONTROLS = ('T03r1-D2-WE', 'T10r1-D2-WE', 'T00r1-D2-WQ',
            'T04r0-D2-WQ', 'T06r0-D2-WQ')


def prefer_hind(margins, travel):
    """Both samples must be feasible, with a shorter, better supported hind move."""
    if margins.shape != (2, 2) or travel.shape != (2, 2):
        raise ValueError('Expected two measured instants and two candidates')
    return bool(np.isfinite(margins).all() and np.isfinite(travel).all()
                and (margins >= 0.).all() and (margins[:, 1] > margins[:, 0]).all()
                and (travel[:, 1] < travel[:, 0]).all())


def candidate(brake, previous, current, duration):
    """Probe the second diagonal at its decision tick. The plan stays unchanged."""
    fore = next(i for i in range(2) if i not in brake.done)
    hind = 3-fore
    legs = [fore, hind]
    margins = np.array([[brake._support(s, i) for i in legs] for s in (previous, current)])
    travel = np.array([np.linalg.norm(brake.targets[legs, :2]-s.feet[0, legs, :2], axis=1)
                       for s in (previous, current)])
    long_swing = bool(brake.swing_speed and duration > brake.front_ticks)
    eligible = bool(brake.done == [fore+2, fore ^ 1] and brake.leg == fore and long_swing)
    row = dict(fore=FEET[fore], hind=FEET[hind], proposed=eligible and prefer_hind(margins, travel),
               extended_swing=long_swing, nominal_ticks=brake.front_ticks, second_ticks=duration)
    for t, key in enumerate(('previous', 'current')):
        for i, label in enumerate(('fore', 'hind')):
            row[f'{label}_{key}_support_mm'] = margins[t, i]*1000.
            row[f'{label}_{key}_travel_mm'] = travel[t, i]*1000.
    return row


def front_only_ticks(loads):
    """LongitudinalFinish needs at least two front-only samples before its catch."""
    count = 0
    for load in loads:
        if (load > 5.).sum() >= 3:
            break
        count = count+1 if min(load[:2]) > 5. and max(load[2:]) <= 5. else 0
    return count


def state_trace(r):
    return np.c_[r[:, 1:4], np.deg2rad(r[:, 4:7]), r[:, 10:56]]


def heading_peak(case, r):
    # All the measured oldT transitions used even physics ticks. The trim
    # history resets between fixed requests because the yaw command changes.
    ticks = [0] + [i for i, _ in case['switch']] + [case['n']]
    if any(t%2 for t in ticks):
        raise ValueError('Expected even switch timestamps')
    s = state_trace(r)
    rates = [yaw_entry(s[t:end], r[t, 56:59]) for t, end in zip(ticks, ticks[1:])]
    return max((hit['max_rate'] for hit in rates if hit and hit['max_rate'] is not None),
               default=None)


def probe(case, r, w, tr, stand, ref):
    n = case['n']
    observations = state_trace(r[n:])
    if 'domain' in case or case.get('delay') or case.get('gyro_sigma'):
        raise ValueError('Raw samples are usable only on the original unperturbed T trials')
    brake = RepairFinish(ref, stand, case['event_stop'])
    if r[n-1, 58]:
        brake.swing_speed = case['turn_swing_speed']
    brake.prepare_release(sample(observations[0]))
    for t in range(24):
        if brake.departing is not None:
            brake.observe_release(t, sample(observations[t]))
    laws = {mode: ArmSettle(dict(mode=mode)) for mode in ('shape', 'predict')}
    trace, lifts = {}, []
    diagnostics = dict(trim_rate_rad_s=heading_peak(case, r),
                       both_front_ticks=front_only_ticks(observations[24:, 6:10]),
                       release_offset=brake.release_offset, proposed=False)
    last_duration = None
    for t in range(24, len(w)-n):
        s = sample(observations[t])
        goal = brake.command(s, tr[n+t, 15:27])
        if goal is None:
            if w[n+t, 1]:
                raise ValueError('Servo catch timing changed')
            continue
        if not w[n+t, 1]:
            raise ValueError('Missing position write')
        row = dict(done=len(brake.done), hold=brake.hold, damping_age=brake.landing_age,
                   error_rad=abs(goal-w[n+t, 7:]).max(),
                   footprint_mm=1000.*np.linalg.norm(
                       footprint(s.feet[0], ref['feet'], s.rot[0]), axis=1).max())
        for mode, law in laws.items():
            row[mode+'_rad'] = abs(law.apply(brake, s, goal)-goal).max()
        if brake.leg is not None and not brake.step:
            i = brake.leg
            lifts.append(FEET[i])
            slot = len(brake.done)+1
            diagnostics[f'lift{slot}'] = t
            diagnostics[f'travel{slot}_mm'] = 1000.*np.linalg.norm(
                brake.targets[i, :2]-s.feet[0, i, :2])
            diagnostics[f'duration{slot}'] = brake.swing_ticks
            if len(brake.done) == 2 and sum(brake.done) == 3:
                diagnostics.update(candidate(brake, sample(observations[t-1]), s, last_duration))
            last_duration = brake.swing_ticks
        if len(brake.done) == 2 and len(lifts) >= 3:
            toe = FEET.index(lifts[1])
            diagnostics.setdefault('second_landing_miss_mm',
                1000.*np.linalg.norm(brake.targets[toe, :2]-s.feet[0, toe, :2]))
        trace[t] = row
    error = max(d['error_rad'] for d in trace.values())
    if error > 1.e-5:
        raise ValueError(f"Unreproduced baseline {case['name']} {error}")
    diagnostics.update(replay_error_rad=error, order=' '.join(lifts),
                       damped_from=next((t for t, d in trace.items() if d['damping_age'] > 0), None))
    for mode in laws:
        active = [t for t, d in trace.items() if d[mode+'_rad'] > 0]
        diagnostics[mode+'_ticks'] = len(active)
        diagnostics[mode+'_first'] = active[0] if active else None
        diagnostics[mode+'_peak_rad'] = max(d[mode+'_rad'] for d in trace.values())
    return diagnostics, trace


def detail(file, ref, audit, replay):
    if fingerprint(file) != audit['sha256']:
        raise ValueError('Stale trial hash '+file.stem)
    d, segments, edges = score(file)
    with np.load(file, allow_pickle=False) as z:
        case = json.loads(str(z['case']))
        rows, stages = z['rows'], z['stages']
        extra, effects = (probe(case, rows, z['write'], z['trace'], z['stand'], ref)
                          if replay else ({}, {}))
    n = case['n']
    d['n'] = n
    t, cause = first_violation(d, rows, segments, edges)
    if replay and (str(t if t is not None else '') != audit['first_violation'] or
                   cause != audit['first_cause']):
        raise ValueError('Violation disagrees with parent '+file.stem)
    r = rows[n:]
    failures, metrics = physical(r, ref)
    ready = r[:, 9] > 0
    first = np.flatnonzero(ready[1:])+1
    first = int(first[0]) if len(first) else None
    order = ' '.join(stage[6:] for i, stage in enumerate(stages[n:])
                     if stage.startswith('place_') and (not i or stages[n+i-1] != stage))
    if replay and extra['order'] != order:
        raise ValueError('Unexpected lift sequence')
    row = dict(name=d['name'], command=d['key'], reverse=d['reverse'], phase=d['phase'],
               passed=audit['task_pass']=='True', n=n, stop_order=order,
               tracking=d['tracking'], interruptions=d['interruptions'], stand=audit['stand']=='True',
               home=d['home'], first_ready=first, first_tick=t, first_cause=cause,
               first_relative=None if t is None else t-n,
               tail_ticks=int(np.cumprod(ready[:0:-1]).sum()) if len(ready)==221 else None,
               first_omega_max=max(metrics['omega_rad_s'][first:]) if first else None,
               first_speed_max=max(metrics['speed_mm_s'][first:]) if first else None,
               max_xy121_mm=metrics['max_xy_mm'][121] if len(r)>121 else None,
               peak_cm=audit['peak_cm'], roll_deg=d['roll'], pitch_deg=d['pitch'],
               sha256=audit['sha256'], **extra)
    ticks = []
    for i, state in enumerate(r):
        ticks.append(dict(name=d['name'], tick=n+i, after_release=i, stage=stages[n+i],
                          ready=bool(state[9]), failed=' '.join(k for k, mask in failures.items() if mask[i]),
                          omega_x=state[17], omega_y=state[18], omega_z=state[19],
                          **{k: v[i] for k, v in metrics.items()}, **effects.get(i, {})))
    return row, ticks


def run(root, prior):
    verify_registry(root)
    verify_registry(prior)
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    with (prior/'audit/trials.csv').open(newline='') as f:
        old = {d['name']: d for d in csv.DictReader(f)}
    with (root/'audit/trials.csv').open(newline='') as f:
        records = {d['name']: d for d in csv.DictReader(f)
                   if d['group']=='T' and d['cohort']=='old' and d['path']=='D2' and d['key'][0]=='W'}
    if not set(FOCUS+CONTROLS) <= records.keys():
        raise ValueError('Missing focus or control trial')
    results, ticks = [], []
    for name, audit in sorted(records.items()):
        file = root/'results'/(name+'.npz')
        candidate, trace = detail(file, ref, audit, True)
        results.append(candidate)
        if name in FOCUS+CONTROLS:
            ticks.extend(trace)
        if name in FOCUS:
            control = audit['prior']
            before = prior/'results'/(control+'.npz')
            if not match(file, before):
                raise ValueError('Mismatched historical pair')
            previous, raw = detail(before, ref, old[control], False)
            results.append(previous)
            ticks.extend(raw)
    out = root/'sequential/early'
    out.mkdir(parents=True, exist_ok=True)
    write_table(out/'cases.csv', results)
    write_table(out/'ticks.csv', ticks)
    print('forward controls', len(records), 'proposed', [d['name'] for d in results if d.get('proposed')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('prior', type=Path)
    run(**vars(parser.parse_args()))
