"""Read historical or current transfer NPZs as data, never as executable code."""
import argparse
import ast
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from workbench.research.experiments.go2_repair_transfer import PROFILES, STRESS, schedule
from .go2_compound_score import history, solver_audit


SINGLE = {'mpc': 'mpc_only', 'retained': 'retained', 'D2': 'solo'}


@lru_cache(maxsize=32)
def audit_source(directory, digest):
    """Inspect archived text only. The manual runner imports just trial.Audit."""
    for file in sorted(directory.glob('*/src/go2_compound_trial.py')):
        source = file.read_bytes()
        if sha256(source).hexdigest() != digest:
            continue
        tree = ast.parse(source)
        # Include module-scope constants and imports used by Audit. The
        # separate compound rollout function never runs in this benchmark.
        relevant = [node for node in tree.body if isinstance(node, (
            ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)) or
            (isinstance(node, ast.ClassDef) and node.name == 'Audit')]
        if sum(isinstance(x, ast.ClassDef) for x in relevant) == 1:
            return sha256(''.join(ast.dump(x) for x in relevant).encode()).hexdigest()
    return None


def solo(data, case):
    """Read a solverless compound trial without simulating an owner change.

    The compound runner records the selected actuator *before* its physics
    step. Hold first takes effect in the following measured frame.
    """
    ms, elapsed, timing = data['ms'], data['elapsed_ms'], data['timing']
    k = len(data['rows'])-1
    history(data, case, data['rows'], data['write'], ms, str(data['fault']))
    if (not solver_audit(data, case, data['write'])[-1] or not case.get('boot')
            or json.loads(str(data['solver_meta'])) or case.get('r_home')
            or timing.shape != (k, 4) or elapsed.shape != (k,)
            or np.any(timing[:, 1]) or np.any(elapsed < 0.) or np.any(timing < 0.)
            or not np.isfinite(timing).all() or not np.isfinite(elapsed).all()
            or not np.allclose(timing[:, 3], ms[:, 1], atol=1.e-6, rtol=0.)
            or np.any(ms[:, 0]+ms[:, 1] > elapsed+1.e-6)):
        raise ValueError('D2 requires audited independent boot, exclusive writes and a full clock')
    stage = data['stages'].astype('<U32', copy=True)
    stage[1:] = data['stages'][:-1]
    # A hold is a servo command, not the measured Stand declaration. The
    # common D2 criterion starts at the first measured Home after release.
    stage[(stage == 'hold') & (data['rows'][:, 9] > 0)] = 'stand'
    return dict(data, phase=data['stages'], stage=stage, wait=np.zeros(k, int), reasons='[]',
                infer=(timing[:, 0] > 0.).astype(int),
                timing_names=['controller', 'contacts', 'physics', 'infer', 'solver', 'write'],
                timing_ms=np.column_stack((elapsed, ms[:, 4], ms[:, 2], timing[:, :3])))


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive if key not in ('pos', 'quat')}
    case = json.loads(str(data['case']))
    independent = case['path'] == 'D2'
    if independent:
        data = solo(data, case)
    elif path.parent.parent.name == 'results' and 'pins' in data:
        inputs = path.parent.parent.parent/'inputs'
        pins = json.loads(str(data['pins']))
        driver = next((h for name, h in pins.items() if name.endswith('/go2_compound_trial.py')), None)
        if driver and inputs.is_dir():
            data['audit_source'] = audit_source(inputs, driver)
    n = case['n']
    k = len(data['rows'])-1
    timings = list(data['timing_names'])
    if (case['name'] != path.stem or k < 1 or k > n+case['tail'] or case['tail'] != 220 or
            (case['profile'] in PROFILES and PROFILES[case['profile']] != (case['edges'], n))):
        raise ValueError(f'{path}: altered trial schedule')
    for key, shape in (('source', (k, 7)), ('rows', (k+1, 59)), ('write', (k, 19)),
                       ('infer', (k,)), ('wait', (k,)), ('timing_ms', (k, len(timings)))):
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f'{path}: invalid {key}')
    if 'history' in data and (data['history'].shape != (k, 9) or data['packet_error'].shape != (k, 8)
                              or not np.isfinite(data['history']).all()
                              or not np.isfinite(data['packet_error']).all()):
        raise ValueError(f'{path}: missing control history')
    if ('mu' in data and (data['mu'].shape != (4,) or
                          not np.allclose(data['mu'], .8*case.get('mu', 1.), rtol=1.e-6))):
        raise ValueError(f'{path}: wrong measured friction')
    r, s, w = data['rows'], data['source'], data['write']
    owner = s[:, 0]
    cmd, _ = schedule(case)
    if (not np.array_equal(cmd[:k+1], r[:, 56:59]) or not np.array_equal(r[:, 0], np.arange(k+1))
            or not np.isin(owner, [1, 2, 3]).all() or not (w[:, 0] == 1).all()
            or not np.array_equal(np.diff(s[:, 1], prepend=0), owner == 1)
            or np.any(np.diff(w[:, 2:7], axis=0) < 0) or np.any(data['timing_ms'] < 0)
            or len(data['phase']) != k+1 or len(data['stage']) != k+1
            or (case['path'] == 'mpc' and (data['infer'].any() or np.any(owner != 1)))
            or np.any(owner[:n] == 3)):
        raise ValueError(f'{path}: inconsistent request, ownership or clock')
    heading = np.unwrap(np.deg2rad(r[:, 6]))
    mid = .5*(heading[:-1]+heading[1:])
    dx, dy = np.diff(r[:, 1:3], axis=0).T
    vel = 100.*np.column_stack((dx*np.cos(mid)+dy*np.sin(mid), dy*np.cos(mid)-dx*np.sin(mid),
                                np.diff(heading)))
    times = dict(zip(timings, data['timing_ms'].T))
    control = times['controller'] + times['contacts']
    if 'extra_ms' in data:
        extra = data['extra_ms']
        if extra.shape != (k, 3) or not np.isfinite(extra).all() or np.any(extra < 0.):
            raise ValueError(f'{path}: invalid observer clock')
        data['instrumented'] = control+times['physics']+extra.sum(axis=1)
        times.update(dict(zip(('arm', 'observer_state', 'observer_loads'), extra.T)))
    if independent and 'cycle_ms' in data:
        # The solverless runner includes both arm and telemetry capture in
        # its cycle clock. That clock is not interchangeable with extra_ms.
        if (data['cycle_ms'].shape != (k,) or not np.isfinite(data['cycle_ms']).all()
                or np.any(data['cycle_ms']+1.e-6 < control+times['physics'])):
            raise ValueError(f'{path}: invalid solverless cycle clock')
    return dict(data, case=case, k=k, t=times, control=control, tick=control+times['physics'],
                v=vel, u=cmd, owner=owner, change=np.diff(owner, prepend=2 if independent else 1) != 0,
                complete=bool(k == n+case['tail'] and not str(data['fault'])))


def stats(a, mask):
    v = a[mask]
    if not len(v):
        return dict(ticks=0, over10=0)
    boundaries = np.diff(np.r_[False, (a > 10.) & mask, False].astype(int))
    longest = np.max(np.flatnonzero(boundaries == -1)-np.flatnonzero(boundaries == 1), initial=0)
    return dict(ticks=len(v), p50_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)),
                max_ms=float(v.max()), over10=int(np.count_nonzero(v > 10.)),
                longest_over10=int(longest), sum_ms=float(v.sum()))


def streak(values, at):
    """Contiguous deadline misses, including the transition itself."""
    if values[at] <= 10.:
        return 0
    before = np.flatnonzero(values[:at] <= 10.)
    after = np.flatnonzero(values[at:] <= 10.)
    return int((at+after[0] if len(after) else len(values))-(before[-1]+1 if len(before) else 0))


def segment(a, start, end):
    if a['k'] < end or end-start < 50:
        return dict(tracked=False)
    x, _, yaw = a['u'][start]
    v = a['v'][end-50:end]
    forward = 100.*v[:, 0].mean()/x
    turning = 100.*v[:, 2].mean()/yaw if yaw else None
    leak = abs(v[:, 2]).mean()
    return dict(x_pct=float(forward), yaw_pct=None if turning is None else float(turning),
                abs_yaw=float(leak), abs_y=float(abs(v[:, 1]).mean()),
                tracked=bool(90. <= forward <= 110. and (90. <= turning <= 110. if yaw else leak <= .08)))


def segments(a):
    """Do not drop the approach or the last unfinished leg of an interrupted trial."""
    c = a['case']
    for start, end in zip([0]+c['edges'], c['edges']+[c['n']]):
        yield dict(name=c['name'], start=start, stop=end, x=a['u'][start, 0],
                   yaw=a['u'][start, 2], complete=a['k'] >= end, **segment(a, start, end))


def edge(a, start, end, forced):
    k, owner, r, w = a['k'], a['owner'], a['rows'], a['write']
    goal = 1 if a['u'][start, 2] else 2
    row = dict(request_tick=start, target='MPPI' if goal == 1 else 'CTS',
               status='not_reached', **segment(a, start, end))
    if k <= start:
        return row
    window = slice(start-10, min(k, start+30))
    speed = a['v'][window, 0]*np.sign(a['u'][start, 0])
    yaw_step = a['v'][start:end, 2]
    hit = []
    if len(yaw_step) >= 5:
        smooth = np.convolve(yaw_step, np.full(5, .2), 'valid')
        turn = a['u'][start, 2]
        hit = np.flatnonzero(smooth*np.sign(turn) >= .4 if turn else abs(smooth) <= .4)
    row.update(interrupted=bool(speed.min() <= 0.), speed_min_mps=float(speed.min()),
               response_ms=int(hit[0]+5)*10 if len(hit) else None, no_response=not len(hit) and k >= end,
               tilt_max_deg=float(abs(r[window, 4:6]).max()), window_max_ms=float(a['control'][window].max()),
               prior_owner=int(owner[start-1]), support_n=r[start, 10:14].round(2).tolist())
    row['request_control_ms'] = float(a['control'][start])
    row['request_tick_ms'] = float(a['tick'][start])
    issued = np.flatnonzero((a['infer'][start:end] > 0) & (owner[start:end] == 2)
                            & (w[start:end, 1] == 0))
    row['first_active_actor_delay_ms'] = 10*int(issued[0]) if len(issued) else None
    # Report body response even when staying with one owner. End a window at
    # the next command, and never replace a missing measurement with zero.
    for span in (5, 10, 25, 50):
        if start+span <= min(k, end):
            values = a['v'][start:start+span]
            row[f'vx_at_{10*span}ms'] = float(values[-5:, 0].mean())
            row[f'yaw_at_{10*span}ms'] = float(values[-5:, 2].mean())
            row[f'angle_{10*span}ms_deg'] = float(np.rad2deg(.01*values[:, 2].sum()))
    if not forced:
        row['status'] = SINGLE[a['case']['path']]
        return row
    actual = np.flatnonzero(a['change'][start:end] & (owner[start:end] == goal))
    if owner[start-1] == goal or not len(actual):
        row['status'] = 'already_owned' if owner[start-1] == goal else ('missed' if k >= end else 'short')
        return row
    j = start+int(actual[0])
    normal = r[j, 10:14]
    planted = [0, 3] if normal[[0, 3]].sum() >= normal[[1, 2]].sum() else [1, 2]
    loaded = r[:j+1, 10:14][:, planted] > 5.
    unloaded = r[:j+1, 10:14][:, [i for i in range(4) if i not in planted]] <= 5.
    def recent(mask):
        gaps = np.flatnonzero(~np.all(mask, axis=1))
        return j-int(gaps[-1]) if len(gaps) else j+1
    position = bool(w[j-1:j+1, 1].any())
    direct = (not position and np.all(a['stage'][start:j+2] == 'walk')
              and a['phase'][j+1] == ('travel' if goal == 2 else 'mpc'))
    row.update(status='live' if direct else 'indirect', owner_tick=j, wait_ms=10*(j-start),
               first_ms=float(a['control'][j]), first_with_physics_ms=float(a['tick'][j]),
               control_overrun_streak=streak(a['control'], j),
               physics_included_streak=streak(a['tick'], j),
               waiting_ms=float(a['control'][start:j].sum()), infer_wait=int(a['infer'][start:j].sum()),
               submit_wait=int(w[j-1, 5]-w[start-1, 5]), support_first_n=r[j, 10:14].round(2).tolist(),
               leading_pair='FL/RR' if planted[0] == 0 else 'FR/RL',
               leading_pct=100.*float(normal[planted].sum()/max(normal.sum(), 1.e-9)),
               both_loaded_ticks=recent(loaded), opposite_unloaded_ticks=recent(unloaded),
               submit_first=int(w[j, 5]-w[j-1, 5]), source_first=int(a['source'][j, 4]),
               jump_nm=None if position else float(np.max(abs(w[j, 7:]-w[j-1, 7:]))))
    if 'instrumented' in a:
        row.update(first_with_observer_ms=float(a['instrumented'][j]),
                   observer_included_streak=streak(a['instrumented'], j))
    return row


def analyze(a):
    case, k, r, w = a['case'], a['k'], a['rows'], a['write']
    n, edges, path = case['n'], case['edges'], case['path']
    ident = {key: case[key] for key in ('name', 'profile', 'key', 'seed', 'path')}
    forced = path not in SINGLE
    events = [dict(ident, **edge(a, start, end, forced))
              for start, end in zip(edges, edges[1:]+[n])]
    live = [e for e in events if e['status'] == 'live']
    tracking = [segment(a, 0, edges[0]), *events]
    ticks = np.arange(k)
    moving = ticks < n
    owner = a['owner']
    back = moving & a['change'] & (owner == 1)
    handoff = moving & a['change']
    infer = a['infer'] > 0
    submit = np.diff(w[:, 5], prepend=0) > 0
    force = (owner == 1) & (w[:, 1] == 0)
    accepted = np.diff(a['source'][:, 3], prepend=-1) > 0
    earlier = (a['source'][:, 4] >= 0) & (a['source'][:, 4] < ticks)
    unprepared = back & (~submit | ~accepted | ~force | (a['source'][:, 4] != ticks))
    times = a['t']
    windows = np.zeros(k, bool)
    for t in edges:
        windows[t-10:t+30] = True
    costs = []
    for label, mask in [('all', ticks >= 0), ('moving', moving), ('warm', moving & (ticks > 0)),
                        ('first', ticks == 0), ('request_windows', windows), ('live_switch', handoff),
                        ('first_mppi', back), ('first_cts', handoff & (owner == 2)),
                        ('mpc_owner', moving & (owner == 1)), ('cts_owner', moving & (owner == 2)),
                        ('overlap', moving & infer & submit), ('release', ~moving)]:
        for key in ('control', 'tick', 'instrumented', 'cycle_ms'):
            if key not in a:
                continue
            costs.append(dict(ident, group=label, timer=key, **stats(a[key], mask)))
    for key, value in times.items():
        costs.append(dict(ident, group='component', timer=key, **stats(value, moving & (value > 0.))))
    declared = np.flatnonzero(a['stage'][n:] == 'stand')
    ready = np.flatnonzero(r[n+1:, 9])+1
    departure = bool(len(declared) and (np.any(a['stage'][n+declared[0]:] != 'stand')
                      or not np.all(r[n+declared[0]:, 9])))
    revoked = bool(len(ready) and not r[n+ready[0]:, 9].all())
    complete = a['complete']
    status = dict(ident, complete=complete, end=k, fault=str(a['fault']), reason=str(a['reasons']),
            requests=len(edges), switches=int(handoff.sum()), live=len(live),
            interruptions=sum(bool(e.get('interrupted')) for e in events),
            no_response=sum(bool(e.get('no_response')) for e in events),
            peak_roll=float(abs(r[:, 4]).max()), peak_pitch=float(abs(r[:, 5]).max()),
            recovery=int((np.diff(r[:, 7], prepend=0) > 0).sum()),
            reposition=int((np.diff(r[:, 8], prepend=0) > 0).sum()),
            midstand=int(np.sum(r[edges[0]:n, 9] > 0)), tracking=all(e['tracked'] for e in tracking),
            x_worst_pp=max((abs(e['x_pct']-100.) for e in tracking if 'x_pct' in e), default=None),
            yaw_worst_pp=max((abs(e['yaw_pct']-100.) for e in tracking if e.get('yaw_pct') is not None), default=None),
            zero_peak=max((e['abs_yaw'] for e in tracking if e.get('yaw_pct') is None and 'abs_yaw' in e), default=None),
            stage50=bool(complete and np.all(a['stage'][-50:] == 'stand')),
            stand50=bool(complete and r[-50:, 9].all()), home100=bool(complete and r[-100:, 9].all()),
            first_stand=int(declared[0]) if len(declared) else None,
            first_ready=int(ready[0]) if len(ready) else None,
            left_stand=departure or revoked, revoked=revoked, left_declared=departure,
            infer=int(a['infer'][moving].sum()), infer_and_submit=int((infer & submit & moving).sum()),
            submit=int(w[-1, 5]), receive=int(w[-1, 6]),
            measured=int(np.sum(force & accepted & (a['source'][:, 4] == ticks))),
            lookahead=int(np.sum(force & accepted & earlier)),
            source_reused=int(np.sum(force & ~accepted & earlier)),
            return_without_fresh_solve=int(unprepared.sum()),
            cts_ticks=int(np.sum(moving & (owner == 2))), release_ticks=int((owner == 3).sum()),
            independent_boot=path == 'D2',
            first_mppi=int(back.sum()), first_over10=int(np.sum(a['control'][back] > 10.)),
            first_peak_ms=float(a['control'][back].max()) if back.any() else None,
            first_tick_over10=int(np.sum(a['tick'][back] > 10.)),
            first_tick_peak_ms=float(a['tick'][back].max()) if back.any() else None,
            moving_tick_ms=float(a['tick'][moving].sum()),
            wall_s=float(a['wall']) if 'wall' in a else None,
            moving_ms=float(a['control'][moving].sum()), moving_over10=int(np.sum(a['control'][moving] > 10.)),
            with_physics_over10=int(np.sum(a['tick'][moving] > 10.)))
    for key, mask in (
            ('tilt', np.max(abs(r[:, 4:6]), axis=1) > 10.),
            ('recovery', r[:, 7] > 0), ('reposition', r[:, 8] > 0),
            ('slow', (ticks >= edges[0]-10) & moving & (a['v'][:, 0]*a['u'][:k, 0] <= 0.)),
            ('deadline', back & (a['tick'] > 10.))):
        status['first_'+key+'_tick'] = int(np.argmax(mask)) if np.any(mask) else None
    status['first_missed_request_tick'] = next((e['request_tick'] for e in events
            if forced and e['status'] != 'live'), None)
    status['first_no_response_end'] = next((end for end, e in zip(edges[1:]+[n], events)
            if e.get('no_response')), None)
    status['first_stand_loss_tick'] = (int(n+ready[0]+np.argmax(r[n+ready[0]:, 9] == 0.))
                                       if revoked else None)
    status['first_home_miss_tick'] = (int(n+case['tail']-99+np.argmax(r[-100:, 9] == 0.))
                                      if complete and not status['home100'] else None)
    status['first_bad_segment_end'] = next((end for end, tr in zip(edges+[n], tracking)
            if end <= k and not tr['tracked']), None)
    if k > n:
        catch = np.flatnonzero((owner[n:] == (2 if path == 'D2' else 3)) & (w[n:, 1] == 1))
        if path == 'D2':
            hold = np.flatnonzero(a['stages'][n:-1] == 'hold')
            status['hold_effective_tick'] = int(hold[0]+1) if len(hold) else None
        status.update(release_speed=float(np.linalg.norm(r[n, 14:16])),
                      release_roll_deg=float(r[n, 4]), release_pitch_deg=float(r[n, 5]),
                      braking_max_m=float(np.linalg.norm(r[n:, 1:3]-r[n, 1:3], axis=1).max()),
                      speed_240=float(np.linalg.norm(r[n+24, 14:16])) if k >= n+24 else None,
                      catch_tick=int(catch[0]) if len(catch) else None,
                      catch_speed=float(np.linalg.norm(r[n+catch[0], 14:16])) if len(catch) else None)
    if 'history' in a:
        h = a['history']
        status.update(deferred=int(h[:, 2].max()), accepted=int(h[-1, 3]), failures=int(h[-1, 4]),
                      injected=int(a['injected']), expired=int(h[:, 6].sum()),
                      packet_count=int(a['packet_error'][:, 0].sum()),
                      packet_delta=float(a['packet_error'][:, 1:].max()))
    status['motion_ok'] = (complete and status['live'] == (len(events) if forced else 0)
              and status['switches'] == status['live'] and status['peak_roll'] <= 10.
              and status['peak_pitch'] <= 10. and not any(status[key] for key in (
                  'recovery', 'reposition', 'interruptions', 'midstand', 'no_response', 'left_stand'))
              and status['home100'] and status['stage50'])
    status['passed'] = bool(case['profile'] not in STRESS and status['motion_ok']
                            and status['tracking'] and not status['first_tick_over10']
                            and not status['return_without_fresh_solve'])
    if case['profile'] in STRESS:
        if case['profile'] == 'failure':
            j = status['injected']
            status['protocol_ok'] = bool(j >= 0 and status['failures'] == 1 and
                     j == k-1 and owner[j] == 1 and w[j, 1] and a['source'][j, 6]
                     and a['stage'][-1] == 'fault' and 'injected' in status['fault']
                     and owner[j-1] == 2 and a['source'][j, 4] == -1 and submit[j] and not accepted[j])
        elif case['profile'] == 'expiry':
            status['protocol_ok'] = bool(k > n and (a['history'][:n, 6] == 0).all()
                     and (a['history'][n:, 6] == 1).all() and a['history'][n, 5] == 51
                     and owner[n] == 3 and not (owner[n:] == 2).any() and not submit[n:].any())
        else:
            status['protocol_ok'] = bool(k > 310 and np.all(owner[210:234] == 1)
                     and not a['wait'][215:225].any() and events[2]['status'] == events[3]['status'] == 'live'
                     and status['switches'] == 2)
        status['diagnostic_ok'] = status['protocol_ok'] and (case['profile'] == 'failure' or
            (status['home100'] and status['stage50'] and not status['left_stand']
             and max(status['peak_roll'], status['peak_pitch']) <= 10.
             and not status['recovery'] and not status['reposition']))
    return status, events, costs


def same_bench(a, b):
    """Require the same plant, solver and CTS. Record changes to tested paths."""
    if str(a['pins']) == str(b['pins']):
        return True
    try:
        first, second = (json.loads(str(item['pins'])) for item in (a, b))
    except ValueError:
        return False
    if not all(isinstance(m, dict) for m in (first, second)):
        return False
    extra = {'go2_repair_transfer_reach.py', 'go2_repair_transfer_bearing.py',
             'go2_repair_transfer_fast.py', 'foot_workspace.py'}
    shared = set(first) & set(second)
    required = {'robot.physics.urdf', 'go2_repair_transfer.py', 'go2_repair_transfer_control.py',
                'config.yaml', 'diagonal_cts.pt', 'pympc_controller.py'}
    def consistent(p):
        if first[p] == second[p]:
            return True
        if Path(p).name in ('go2_compound_boot.py', 'go2_repair_finish.py'):
            # These variants split friction readback from its setter and
            # introduce optional braking rules. They require identical
            # measured friction, exact approach and unchanged brake options.
            t = a['case']['edges'][0]
            return (a.get('mu') is not None and a.get('stand') is not None
                    and np.array_equal(a['mu'], b.get('mu'))
                    and a['case'].get('brake') == b['case'].get('brake')
                    and np.array_equal(a['rows'][:t+1], b['rows'][:t+1])
                    and np.array_equal(a['write'][:t], b['write'][:t])
                    and np.array_equal(a['source'][:t], b['source'][:t]))
        return (Path(p).name == 'go2_compound_trial.py' and a.get('audit_source') is not None
                and a.get('audit_source') == b.get('audit_source'))
    return (required <= {Path(p).name for p in shared}
            and all(consistent(p) for p in shared)
            and all(Path(p).name in extra for p in set(first) ^ set(second)))


def compare(a, b):
    n = a['case']['n']
    separate_boot = 'D2' in (a['case']['path'], b['case']['path'])
    same = (a['case']['edges'] == b['case']['edges'] and n == b['case']['n']
            and np.array_equal(a['u'], b['u']) and np.array_equal(a['rows'][0], b['rows'][0])
            and np.array_equal(a['arm0'], b['arm0']) and (separate_boot or same_bench(a, b))
            and np.array_equal(a.get('mu'), b.get('mu')) and np.array_equal(a.get('stand'), b.get('stand')))
    first = a['case']['edges'][0]
    same_approach = (same and min(a['k'], b['k']) >= first
                     and np.array_equal(a['rows'][:first+1], b['rows'][:first+1])
                     and np.array_equal(a['write'][:first], b['write'][:first])
                     and np.array_equal(a['source'][:first], b['source'][:first]))
    # D2 owns locomotion from tick zero, so a diverging approach is expected.
    paired = same if separate_boot else same_approach
    ok = paired and a['complete'] and b['complete']
    moving = paired and min(a['k'], b['k']) >= n
    changed = []
    if not separate_boot and str(a['pins']) != str(b['pins']):
        try:
            old, new = (json.loads(str(item['pins'])) for item in (a, b))
            changed = sorted(Path(p).name for p in old.keys() | new.keys() if old.get(p) != new.get(p))
        except (ValueError, AttributeError):
            changed = ['unknown']
    return dict(before=a['case']['name'], after=b['case']['name'], same_start=same,
                identical_source=None if separate_boot else str(a['pins']) == str(b['pins']),
                source_changes=' '.join(changed),
                audit_signature_a=a.get('audit_source'), audit_signature_b=b.get('audit_source'),
                scope='from_start' if separate_boot else 'after_common_approach',
                same_approach=same_approach, comparable=ok, comparable_motion=moving,
                movement_delta_ms=float(b['control'][:n].sum()-a['control'][:n].sum()) if moving else None,
                movement_tick_delta_ms=float(b['tick'][:n].sum()-a['tick'][:n].sum()) if moving else None,
                total_delta_ms=float(b['control'].sum()-a['control'].sum()) if ok else None,
                wall_delta_s=float(b['wall']-a['wall']) if ok and 'wall' in a and 'wall' in b else None)


def aggregate(data, items, edges):
    """Retain all scheduled commands in denominators, including unreachable ones."""
    for path in sorted(set(i['path'] for i in items)):
        rows = [s for s in items if s['path'] == path and s['profile'] not in STRESS]
        if not rows:
            continue
        changes = [e for e in edges if e['path'] == path and e['profile'] not in STRESS]
        observed = [data[(r['profile'], r['key'], r['seed'], path)] for r in rows]
        unique = {sha256(a['rows'].tobytes()).digest() for a in observed}
        summary = dict(path=path, cases=len(rows), unique_records=len(unique),
                       max_roll=max(s['peak_roll'] for s in rows), max_pitch=max(s['peak_pitch'] for s in rows))
        for key in ('complete', 'tracking', 'requests', 'switches', 'live', 'interruptions', 'no_response',
                    'recovery', 'reposition', 'stage50', 'stand50', 'home100', 'left_stand', 'motion_ok',
                    'passed', 'first_mppi', 'first_over10', 'first_tick_over10', 'return_without_fresh_solve',
                    'submit', 'receive', 'infer', 'infer_and_submit', 'source_reused'):
            summary[key] = sum(s[key] for s in rows)
        for target in ('CTS', 'MPPI'):
            subset = [e for e in changes if e['target'] == target]
            summary[target+'_requests'] = len(subset)
            summary[target+'_live'] = sum(e['status'] == 'live' for e in subset)
            for metric in ('wait_ms', 'response_ms', 'waiting_ms', 'jump_nm',
                           'first_active_actor_delay_ms', 'request_control_ms', 'request_tick_ms'):
                valid = [e[metric] for e in subset if e.get(metric) is not None]
                prefix = target+'_'+metric
                summary[prefix+'_count'] = len(valid)
                summary[prefix+'_median'] = float(np.median(valid)) if valid else None
                summary[prefix+'_max'] = max(valid, default=None)
        for metric in ('control_overrun_streak', 'physics_included_streak', 'observer_included_streak'):
            summary[metric] = max((e[metric] for e in changes
                                   if e['target'] == 'MPPI' and metric in e), default=None)
        yield summary


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def pool(data):
    """Separate all observed returns from full-length movement comparisons."""
    rows = []
    for path in sorted(set(key[-1] for key in data)):
        candidates = [a for key, a in data.items() if key[-1] == path and key[0] not in STRESS]
        for label in ('motion', 'warm', 'first_mppi', 'all_returns'):
            cases = [a for a in candidates if a['k'] >= a['case']['n'] or label == 'all_returns']
            if not cases:
                continue
            for timer in ('control', 'tick', 'instrumented', 'cycle_ms'):
                if not all(timer in a for a in cases):
                    continue
                values, masks = [], []
                for a in cases:
                    n = min(a['case']['n'], a['k'])
                    v = a[timer][:n]
                    if label in ('first_mppi', 'all_returns'):
                        mask = a['change'][:n] & (a['owner'][:n] == 1)
                    else:
                        mask = np.arange(n) >= int(label == 'warm')
                    # Pad between cases so streaks do not cross trials.
                    values.append(np.r_[v, 0.])
                    masks.append(np.r_[mask, False])
                rows.append(dict(path=path, cases=len(cases), group=label, timer=timer,
                                 **stats(np.concatenate(values), np.concatenate(masks))))
    return rows


def report(items, pooled, groups=()):
    lines = ['# 수동 MPPI와 CTS 인계', '',
             '의도 변경과 실측 인계는 따로 집계한다. 직접 인계는 양쪽 다리 출력이 토크이며 '
             '요청부터 인계까지 walk 상태가 이어진 경우다. retained는 같은 방향의 회전과 직진을 MPPI가 계속 담당한다.']
    if groups:
        lines += ['', '|경로|조건 / 고유 궤적|완주|직접 / 요청|중단|회복|Stand / Home|추종|운동 기준|종합|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for g in groups:
            changes = '유지' if g['path'] in SINGLE else f"{g['live']}/{g['requests']}"
            lines.append(f"|{g['path']}|{g['cases']} / {g['unique_records']}|{g['complete']}|{changes}|"
                         f"{g['interruptions']}|{g['recovery']}|{g['stand50']} / {g['home100']}|"
                         f"{g['tracking']}|{g['motion_ok']}|{g['passed']}|")
        lines += ['', '고유 궤적은 매 틱 59개 물리 상태와 명령 열 전체가 일치한 중복만 제거한다. '
                  '중단은 명령 변경 구간 수, 회복은 진입 횟수다. 운동 기준은 완주·인계·진행·자세·회복 및 '
                  '실측 정지를 합친다. 종합은 해당 경로의 운동 기준과 추종, 인계 시 현재 접촉으로 푼 해와 '
                  '물리 적분 포함 MPPI 복귀 첫 틱 10ms를 함께 요구한다.']
    lines += ['', '|일정|명령|시드|경로|직접 인계 / 요청|중단|회복|최대 롤 / 피치 °|실측 Stand / Home|추종|복귀 10ms 초과 제어·물리포함 / 복귀|고장|',
              '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for s in items:
        transfers = '유지' if s['path'] in SINGLE else f"{s['live']}/{s['requests']}"
        lines.append(f"|{s['profile']}|{s['key']}|{s['seed']}|{s['path']}|{transfers}|"
                     f"{s['interruptions']}|{s['recovery']}|{s['peak_roll']:.2f} / {s['peak_pitch']:.2f}|"
                     f"{int(s['stand50'])} / {int(s['home100'])}|{int(s['tracking'])}|"
                     f"{s['first_over10']}·{s['first_tick_over10']}/{s['first_mppi']}|{s['fault'] or '-'}|")
    diagnostics = [s for s in items if 'protocol_ok' in s]
    if diagnostics:
        lines += ['', '## 취소와 재요청, 만료, 풀이 실패 진단', '',
                  '|진단|경로|명령|요청 처리|Home 100틱|전체 진단|', '|---|---|---|---:|---:|---:|']
        for s in diagnostics:
            home = '해당 없음' if s['profile'] == 'failure' else str(int(s['home100']))
            lines.append(f"|{s['profile']}|{s['path']}|{s['key']}|{int(s['protocol_ok'])}|{home}|{int(s['diagnostic_ok'])}|")
        lines += ['', '취소 후에는 새 요청으로 관측을 모아 양방향으로 인계해야 한다. 만료는 51번째 틱에 '
                  '제동을 시작하고 이후 새 풀이를 요청하지 않아야 한다. 두 경우 모두 자세와 정지 기준을 검사한다. '
                  '실패 주입은 첫 MPPI 결과를 폐기한 틱에 토크를 쓰지 않고 한 번의 자세 유지 출력을 낸 뒤 '
                  '고장을 기록하는지 본다. 실패 주입 직후 중단하므로 이후 자세 안정은 미측정이다.']
    lines += ['', '## 이동 구간 계산 시간', '',
              '정지 명령 전까지 이동을 모두 기록한 경우를 집계했다. 제동 중 고장이 난 경우도 포함한다. '
              'warm은 각 실행의 첫 틱을 제외하고 first_mppi는 CTS에서 MPPI로 돌아온 틱만 센다. '
              'all_returns에는 이동 중 고장으로 중단한 조건의 복귀 시도도 포함한다.', '',
              '|경로|조건|구간|측정|틱|p50 / p95 / 최대 ms|10ms 초과 / 최장 연속|',
              '|---|---:|---|---|---:|---:|---:|']
    for p in pooled:
        if p['ticks'] and p['group'] != 'motion':
            lines.append(f"|{p['path']}|{p['cases']}|{p['group']}|{p['timer']}|{p['ticks']}|"
                         f"{p['p50_ms']:.2f} / {p['p95_ms']:.2f} / {p['max_ms']:.2f}|"
                         f"{p['over10']} / {p['longest_over10']}|")
    if groups:
        lines += ['', '위 표의 연속 길이는 해당 구간 안에서만 센다. 아래 복귀 연속 초과는 MPPI 복귀 틱의 '
                  '직전·직후까지 이어지는 10ms 초과 구간 전체의 최장 길이다.', '',
                  '|경로|실제 MPPI 복귀|연속 초과 제어 / 물리 포함 / 감사 포함|대기 중앙 / 최대 ms|'
                  '회전 응답 중앙 / 최대 ms|추론·풀이 중첩 틱|새 풀이 없는 복귀|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for g in groups:
            metric = ' / '.join(str(g[key]) if g[key] is not None else '—' for key in
                ('control_overrun_streak', 'physics_included_streak', 'observer_included_streak'))
            wait, response = [
                f"{g[key+'_median']:.0f} / {g[key+'_max']:.0f}" if g[key+'_count'] else '—'
                for key in ('MPPI_wait_ms', 'MPPI_response_ms')]
            lines.append(f"|{g['path']}|{g['first_mppi']}|{metric}|{wait}|{response}|"
                         f"{g['infer_and_submit']}|{g['return_without_fresh_solve']}|")
        lines += ['', '## 의도 변경 후 실제 몸통 응답', '',
                  '새 명령부터 몸체축 회전속도 5틱 이동평균이 직선이면 절댓값 0.4rad/s 이하, '
                  '선회면 요청 방향 0.4rad/s 이상에 처음 도달할 때까지 센다. 미관측과 미도달은 '
                  '시간 중앙값에서 제외하지만 요청 수에는 포함한다. 첫 50·100·250·500ms의 전후진·회전속도와 '
                  '누적 회전각은 [요청별 기록](edges.csv)에 있다.', '',
                  '|경로|변경|응답 / 요청|응답 중앙 / 최대 ms|변경 틱 물리 포함 중앙 / 최대 ms|',
                  '|---|---|---:|---:|---:|']
        for g in groups:
            for target, label in (('CTS', '직선'), ('MPPI', '선회')):
                count = g[target+'_response_ms_count']
                reaction, cost = [
                    f"{g[key+'_median']:.2f} / {g[key+'_max']:.2f}" if g[key+'_count'] else '—'
                    for key in (target+'_response_ms', target+'_request_tick_ms')]
                lines.append(f"|{g['path']}|{label}|{count}/{g[target+'_requests']}|{reaction}|{cost}|")
    lines += ['', '비용의 control은 요청 처리부터 실제 다리 출력과 접지 수집까지의 벽시계 합계다. '
              'tick은 물리 적분까지 더한다. 둘 다 실제 제어용 관측을 포함한다. '
              'instrumented는 팔 제어와 감사용 중복 상태·접지 수집도 포함한다. 영상 기록과 저장은 제외한다. '
              '실제 대기는 물리 틱당 10ms로 계산한다. 단계 선언은 실측 마지막 50틱 및 Home 100틱과 구분한다.',
              '', 'D2는 독립 기동부터 솔버 없이 같은 명령을 받는다. D2의 제어 시간은 관측 시작부터 출력까지의 '
              '검사와 접지 수집을 포함한다. 다른 경로와 출발 조건이 같은 경우만 비교하며, 접근 궤적은 다를 수 있다. '
              'D2의 cycle_ms에는 팔 제어와 감사 기록 및 영상용 링크 조회가 들어가 다른 경로의 instrumented와 직접 '
              '비교할 수 없다. D2와 retained의 명령 변경은 양방향 인계 성공으로 세지 않는다.',
              '', '추종은 각 구간 마지막 0.5초의 전진축·회전 비율 90~110%와 직선 시 '
              '평균 절대 회전속도 0.08rad/s 이내를 함께 요구한다. 고장 주입·취소·만료는 별도 진단으로 분리한다.']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--extra', type=Path, action='append', default=[], help='Additional forced variants')
    parser.add_argument('--solo', type=Path, help='Separate solverless D2 results')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data, items, edges, costs, pairs, windows = {}, [], [], [], [], []
    files = list(args.root.glob('transfer-*.npz'))
    for directory in args.extra:
        more = list(directory.glob('transfer-*.npz'))
        if not more:
            raise ValueError(f'No transfer records in {directory}')
        files.extend(more)
    if args.solo:
        solo_files = list(args.solo.glob('transfer-*-D2.npz'))
        if not solo_files:
            raise ValueError('No independent D2 cases found')
        files.extend(solo_files)
    for file in sorted(files, key=lambda p: p.name):
        a = load(file)
        status, events, timers = analyze(a)
        case = a['case']
        key = (case['profile'], case['key'], case['seed'], case['path'])
        if key in data:
            raise ValueError(f'Duplicate case {key}')
        data[key] = a
        items.append(status)
        edges.extend(events)
        costs.extend(timers)
        windows.extend(segments(a))
    if not items:
        raise ValueError('No transfer cases found')
    for key, a in data.items():
        baselines = ['mpc', 'mixed']
        if key[-1] in ('prepared', 'D2', 'reach', 'reserve', 'bearing'):
            baselines.append('catch')
        if key[-1] == 'bearing':
            baselines.append('reserve')
        if key[-1] == 'D2':
            baselines.extend(('reserve', 'bearing'))
        if key[-1] == 'packet':
            baselines.append('prepared')
        for baseline in baselines:
            b = data.get((*key[:3], baseline))
            if b and a is not b and key[-1] != 'mpc':
                pairs.append(compare(b, a))
    args.out.mkdir(exist_ok=True, parents=True)
    pooled = pool(data)
    groups = list(aggregate(data, items, edges))
    for name, rows in (('summary', items), ('edges', edges), ('segments', windows), ('cost', costs),
                       ('pairs', pairs), ('pooled', pooled), ('groups', groups)):
        write(args.out/(name+'.csv'), rows)
    text = report(items, pooled, groups)
    (args.out/'report.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
