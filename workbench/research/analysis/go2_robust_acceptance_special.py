"""Raw validators for pre-existing D manual and G handover/automatic-pivot formats."""
from __future__ import annotations

import numpy as np

from .go2_compound_audit import measured_stop
from .go2_robust_acceptance_registry import digest, parse, require
from .go2_robust_acceptance_trials import stand_window


def _result(events, ticks, fault, **kw):
    if fault:
        events.append((ticks, fault))
    events = sorted(set((int(at), str(reason)) for at, reason in events))
    t, why = min(events, default=(None, ''))
    values = {k:v.item() if isinstance(v,np.generic) else v for k,v in kw.items()}
    return dict(status='FAIL' if events else 'PASS', first_violation=t, reason=why,
                violations=events, execution='aborted' if fault else 'finished',
                ticks=int(ticks), fault=str(fault), **values)


def _common(z, case, expected, stand, command_fields):
    rows = z['rows']
    require(all(case[f] == expected[f] for f in (*command_fields, 'mu', 'seed')),
            'changed special schedule')
    require(np.isfinite(rows).all() and rows.shape == (len(rows), 59)
            and np.array_equal(rows[:, 0], np.arange(len(rows))) and
            np.array_equal(rows[:, 9], measured_stop(rows, stand)), 'unknown state history')
    return dict(initial_hash=digest([rows[0, 1:56].tolist(), z['arm0'].tolist(),
                                     z['stand'].tolist(), z['mu'].tolist()]),
                command_hash=digest([case[k] for k in command_fields]),
                environment_hash=digest([case['mu'], case['seed']]),
                owners=sorted(set(z['source'][:, 0].tolist())))


def manual_schedule(c, rows, sample, stage, phase, trace, fault):
    """Replay the 50 ms packet cadence and the measured inter-command hold."""
    from ..experiments.go2_repair_home_manual import MeasuredSequence, Request, profiles, RESERVED
    segments = profiles(RESERVED if c['novel'] else None)[c['profile']]
    require([tuple(s) for s in c['segments']] == segments, 'manual duration or order')
    n = len(rows)-1
    require(sample.shape == (n, 9) and np.isfinite(sample).all() and
            len(stage) == len(phase) == n+1, 'manual packet timeline')
    seq, packet = MeasuredSequence(segments), Request()
    age = 0
    for tick, row in enumerate(rows):
        adopted = stage[tick] == 'stand' and phase[tick] in ('idle', 'mpc')
        key, offset = seq.next(tick, bool(row[9]), adopted)
        previous = packet.sequence
        number, _, vector = packet.receive(key or 'Stand', offset)
        age = age+1 if previous == number else 1
        require(np.array_equal(row[56:], vector), 'manual intent or release')
        if tick == n:
            require(bool(fault) or key is None and not seq.fault, 'shortened manual tail')
        else:
            require(key and tuple(sample[tick, :2]) == (number, age),
                    'stale, missing or extra manual packet')
    require([list(x) for x in seq.trace] == trace, 'wrong manual hold or request')


def manual(path, expected, stand):
    from .go2_repair_home_manual import inspect
    with np.load(path, allow_pickle=False) as z:
        c, rows, w = parse(str(z['case'])), z['rows'], z['write']
        base = _common(z, c, expected, stand, ('segments', 'profile', 'novel'))
        k = len(rows)-1
        require(w.shape == (k, 19) and np.isfinite(w).all() and
                z['source'].shape == (k, 7) and np.isfinite(z['source']).all(), 'manual writers')
        require(all(np.array_equal(z['r_ref_'+key], stand[key]) for key in
                    ('body', 'feet', 'joints', 'rpy')), 'changed manual Stand')
        require(np.allclose(z['mu'], .8*c['mu'], rtol=0, atol=1.e-6), 'manual friction')
        trace = parse(str(z['requests']))
        manual_schedule(c, rows, z['sample'], z['stage'], z['phase'], trace, str(z['fault']))
        legs = list(inspect(z))
        events = []
        details = []
        if not str(z['fault']):
            require(len(trace) == 2*len(c['segments']), 'missing manual release')
        for leg in legs:
            detail = {k:v.item() if isinstance(v,np.generic) else v for k,v in leg.items()
                      if k in ('key', 'begin', 'end', 'final', 'commanded_s', 'entry_s', 'stand_s',
                               'complete', 'adopted', 'reached', 'travel_m','cruise_m_s', 'stop_m',
                               'slip_mm', 'cycle_net_deg', 'max_brake_m', 'front_pair_air_ms',
                               'anchored_request_mm', 'lost_from_request', 'from_entry_mm', 'error_mm',
                               'last_second_drift_mm', 'return_mm', 'max_tilt_deg', 'first_failure_tick',
                               'first_failure', 'home_ticks', 'entry_motor_tick', 'return_motor_tick')}
            details.append(detail)
            if not leg['complete']:
                events.append((leg.get('first_failure_tick', k), leg.get('first_failure', 'manual')))
            if 'end' in leg and leg['end']+220 <= leg['final']:
                end = leg['end']
                hold, bad = stand_window(rows[end+1:end+221, 9] > 0, end)
                detail.update(hold)
                events.extend(bad)
                if hold['first_stand'] is not None:
                    lost = np.flatnonzero(rows[end+221:leg['final']+1, 9] == 0)
                    if lost.size:
                        events.append((end+221+int(lost[0]), 'stand_revoked'))
                if leg['key'] in ('PW','PS','PA','PD'):
                    if not leg.get('from_entry_mm') or leg['from_entry_mm'] < 0:
                        events.append((end, 'manual_shift_direction'))
                elif leg.get('travel_m', 0.) <= 0.:
                    events.append((end, 'manual_no_progress'))
                if leg['key'] in ('W', 'S') and leg.get('cycle_net_deg', np.inf) > .25:
                    events.append((end+220, 'straight_net_yaw'))
        for mask, reason in (((abs(rows[:, 4:6]) > 10).any(1), 'tilt'),
                             (rows[:, 7] != 0, 'recovery'), (rows[:, 8] != 0, 'reposition'),
                             (rows[:, 3] < .2, 'body_height')):
            hit = np.flatnonzero(mask)
            if hit.size:
                events.append((int(hit[0]), reason))
        source = z['source']
        bad = np.flatnonzero((w[:, 0] != 1) | w[:, 2:7].any(1) | (source[:, 4] >= 0)
                             | ~np.isin(source[:, 0], [1, 2, 3]))
        if bad.size:
            events.append((int(bad[0]), 'manual_ownership'))
        return _result(events, k, str(z['fault']), segments=len(legs), commands=details, **base)


def transfer(path, expected, stand, role):
    from .go2_repair_transfer import analyze, load
    a = load(path)
    c, k = a['case'], a['k']
    base = _common(a, c, expected, stand, ('edges', 'profile', 'key', 'n', 'tail'))
    branch = c['path']
    require(branch == dict(MPPI='mpc', candidate='D2', mixed='mixed').get(role, branch)
            and (role != 'hybrid' or branch not in ('D2', 'mpc', 'mixed', 'retained')),
            'wrong handover controller')
    status, edges, _ = analyze(a)
    events = [(int(status[label]), label) for label in (
        'first_tilt_tick', 'first_recovery_tick', 'first_reposition_tick', 'first_deadline_tick',
        'first_missed_request_tick', 'first_no_response_end', 'first_stand_loss_tick',
        'first_home_miss_tick', 'first_bad_segment_end') if status[label] is not None]
    if not status['passed']:
        events.append((k, 'transfer'))
    if role == 'hybrid':
        requested = len(c['edges'])
        require(requested in (2, 4), 'wrong number of requests')
        if status['live'] != requested or status['first_mppi'] != requested//2:
            events.append((k, 'missing_bidirectional_transfer'))
        for e in edges:
            if e['target'] == 'MPPI' and e['status'] == 'live':
                if e['first_with_physics_ms'] > 10.:
                    events.append((e['owner_tick'], 'return_deadline'))
    return _result(events, k, str(a['fault']), **base, requests=len(edges),
                   live=status['live'], first_mppi=status['first_mppi'],
                   first_tick_over10=status['first_tick_over10'],
                   first_tick_peak_ms=status['first_tick_peak_ms'],
                   no_response=status['no_response'], independent=status['independent_boot'])


def pivot_pass(summary, role):
    """A denial must safely hold; it cannot count as successful motion."""
    if role in ('hold', 'reject'):
        return bool(summary['path'] == role and summary['hold250'])
    if role == 'handoff':
        return bool(summary['path'] == 'handoff' and summary['handoff_ok']
                    and summary['residual_tracking'] and summary['residual_brake_ok']
                    and summary['stand100'] and abs(np.deg2rad(summary['residual_error_deg'])) <= .085
                    and summary['residual_stop_mm'] <= 10. and summary['mpc_submits'] > 0)
    if role == 'original':
        return bool(summary['blocked'] >= 0 and not summary['home_outputs'])
    if role in ('direct','gated','delayed'):
        # The historical comparison separately checks the full recorded arrays.
        return bool(summary['path']==role and not summary['fault']
                    and max(summary['max_roll'],summary['max_pitch'])<=10.
                    and not summary['recovery'])
    require(role == 'candidate', 'unknown pivot role')
    return bool(summary['passed'] and summary['all_tripods'] and summary['home_outputs'] > 0)


def pivot(path, expected, initial, role, *, stand):
    from .go2_repair_pivot import read, summarize
    a = read(path, initial)
    s = summarize(path, a)
    require(s['seed'] == expected['seed'] and s['motion']==expected['motion'] and
            bool(a.get('original_route',False)) == (role=='original') and
            np.allclose(a['mu'], expected['friction'], atol=1e-6, rtol=0),
            'wrong automatic pivot seed or friction')
    r = np.zeros((s['ticks']+1,59))
    r[:,1:7] = np.c_[a['pos'],a['rpy']]
    r[:,10:56] = np.c_[a['loads'],a['vel'],a['omega'],a['q'],a['dq'],a['feet'].reshape(len(r),12)]
    ready = measured_stop(r,stand)
    require(np.array_equal(ready,a['stand']),'pivot Stand differs from physical measurements')
    events = []
    if role=='original' and s['blocked']>=0:
        k=s['blocked']
        if (s['ticks']!=k+250 or s['fault'] or s['recovery']
                or not np.all(a['loads'][k+1:]>5.) or not a['planted'][-100:].all()
                or np.any(a['yaw_target'][k:]) or not (a['writer'][k:]=='MPC').all()):
            events.append((k,'unloaded_or_unblocked_refusal'))
    if role=='handoff':
        from .go2_robust_pivot import ownership, residual_issues, damping_evidence
        events.extend(residual_issues(a))
        if not ownership(a):
            events.append((s['ticks'],'missing_or_incomplete_solver_receipt'))
        damping_evidence(a)
    if role=='candidate' and s['tail']>=0 and s['ticks']==s['tail']+220:
        _,bad = stand_window(ready[s['tail']+1:],s['tail'])
        events.extend(bad)
    if not pivot_pass(s, role):
        events.append((s['ticks'], 'pivot_'+role))
        for key in ('first_tilt', 'first_rejected_cost', 'reason_tick'):
            if key=='reason_tick' and s['reason']=='stand':
                continue
            if s[key] is not None:
                events.append((int(s[key]), key))
    return _result(events, s['ticks'], s['fault'], owners=sorted(set(a['writer'].tolist())),
                   initial_hash=digest([a[name][0].tolist() for name in
                                        ('q', 'dq', 'pos', 'rpy', 'vel', 'omega', 'feet', 'loads')]),
                   command_hash=digest(expected), environment_hash=digest(a['mu'].tolist()),
                   pivot_entry=s['begin'], blocked=s['blocked'], residual_tracking=s['residual_tracking'],
                   turn_deg=s['pivot_deg'], brake_mm=s['brake_mm'], residual_error_deg=s['residual_error_deg'],
                   residual_stop_mm=s['residual_stop_mm'], stand100=s['stand100'])
