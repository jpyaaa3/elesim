"""Paired 100 Hz controller timing from go2_compound_trial archives.

One result per measured motor tick. No async request, receipt or write is
added to its enclosing controller interval. Only the contact interval is
external to it. Input files must belong to one experiment cohort.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import zipfile

import numpy as np

DEFAULT_PATHS = ('A', 'B', 'D0')
NOTES = {
    'units': 'ms/tick, wall_s in seconds, over10_pct is strictly >10 ms',
    'native': 'A controller incl. internal observations + MPC contacts. '
              'CTS sensor through final write + gait contacts.',
    'elapsed': 'elapsed_ms includes trial safety checks, excludes state serialization.',
    'split': 'No elapsed_ms. CTS is observation + control, excluding the unmeasured gap. '
             'Split and elapsed cohorts are separate.',
    'instrumented': 'Includes research gait observation and both contact intervals on A.',
    'cycle': 'Measured headless Sim loop including arm, logging and physics. Excludes cameras and DDS.',
    'longest_over10': 'Consecutive motor ticks within a single trial and window. Never bridges trials.',
    'excluded': 'Arm setup, knee/link logging, state serialization, physics, rendering, '
                'encoding and archive writes excluded from native. Wall includes loop '
                'overheads and physics but excludes setup and archive storage.',
    'other_control': 'Remainder after measured inference or solver calls and motor write. '
                     'Includes PD/brake and control overhead. Not a direct PD timer.',
    'compute': 'CTS inference or A synchronous solve, async submission or result receipt. '
               'Async solver time is measured host call/wait time, not GPU kernel duration.',
    'windows': 'first k=0, warm 1<=k<N, warm_compute excludes the first actual compute, '
               'steady 150<=k<N, released N<=k<N+tail. '
               'First is per trial, not necessarily a cold process. Final state has no write.',
    'relative': 'Reference divided by candidate, pooled over the same complete matched cases. '
                'Compare all ticks only. Compute schedules may differ. No quality verdict.',
}


@dataclass
class Trial:
    name: str
    path: str
    condition: str
    profile: str
    n: int
    wall: float
    setup: float
    boot: bool
    initial: np.ndarray
    command: np.ndarray
    metrics: dict[str, np.ndarray]
    events: dict[str, np.ndarray]
    counts: dict[str, int]


def _array(z, key, shape):
    a = z[key]
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'{key}: shape {a.shape}, expected finite {shape}')
    return a


def _condition(case):
    # Match experiments on external conditions. Policy configuration and
    # boot method may differ, but the measured initial state must match.
    omit = {'name', 'path', 'boot', 'scales', 'checkpoint', 'finish', 'r_home'}
    omit.update({'reflect','reflect_current','joint_response','stride_mm','event_stop','lateral_stop',
                 'lateral_limit','reverse_stop','reverse_turn','turn_swing_speed','brake','correction'})
    fields = {k: v for k, v in case.items() if k not in omit}
    defaults = dict(n=350, tail=220, settle=180, seed=1215000, film=True, mu=1., pose='home')
    return json.dumps({**defaults, **fields}, sort_keys=True, allow_nan=False)


def _read(z, case):
    path = case['path']
    mpc = path == 'A'
    n, tail = case.get('n', 350), case.get('tail', 220)
    total = n+tail
    if n <= 0 or tail < 0 or str(z['fault']):
        raise ValueError(f"invalid length or fault {z['fault']}")
    rows = _array(z, 'rows', (total+1, 59))
    if not np.array_equal(rows[:, 0], np.arange(total+1)) or rows[n:, 56:].any():
        raise ValueError('invalid tick sequence or nonzero post-release command')
    ms = _array(z, 'ms', (total, 5))
    timing = _array(z, 'timing', (total, 4))
    source = _array(z, 'source', (total, 7))
    write = _array(z, 'write', (total, 19))
    obs, control, physics, mpc_contact, gait_contact = ms.T
    inference, solver, motor, envelope = timing.T
    wall = float(_array(z, 'wall', ()))
    setup = float(_array(z, 'setup_seconds', ()))
    if (wall <= 0 or setup < 0 or np.min(ms) < 0 or np.min(timing) < 0
            or not np.allclose(control, envelope, atol=1e-8, rtol=1e-7)
            or np.any(inference+solver+motor > control+1e-7)):
        raise ValueError('invalid interval or inconsistent nested timing')
    if not np.all(write[:, 0] == 1) or not np.all(source[:, 0] == (1 if mpc else 2)):
        raise ValueError('missing, duplicate or unexpected motor writer')
    counts = write[:, 2:7]
    diff = np.diff(counts, axis=0, prepend=np.zeros((1, 5)))
    if np.any(diff < 0) or not np.array_equal(diff, diff.astype(int)):
        raise ValueError('non-monotonic call counter')
    solve, measured, prediction, submit, receive = diff.T
    if mpc:
        if inference.any() or not (solve.any() or submit.any()):
            raise ValueError('missing MPC solve/submission or mixed inference')
        if (not np.array_equal(source[:, 1], np.arange(1, total+1))
                or np.any(source[:, 2] > np.arange(total))
                or np.any(source[:, 4] > np.arange(total))
                or np.any(source[:, 6]) or np.any(counts[:, 4] > counts[:, 3])):
            raise ValueError('inconsistent MPC call or source timing')
    else:
        entry = int(z['entry'])
        expected = np.arange(total) % 2 == 0
        if entry >= 0:
            expected[entry+1:] = False
        if (counts.any() or solver.any() or np.any(source[:, 1] != 0)
                or np.any(source[:, 2:5] != -1) or source[:, 5:].any()
                or not np.array_equal(inference > 0., expected)):
            raise ValueError('mixed controller or missing inference')
    if 'elapsed_ms' in z:
        elapsed = _array(z, 'elapsed_ms', (total,))
        if np.any(elapsed+1e-7 < obs+control):
            raise ValueError('elapsed excludes an enclosed interval')
        profile = 'elapsed'
    else:
        elapsed = obs+control
        profile = 'split'
    native = control if mpc else elapsed
    contact = mpc_contact if mpc else gait_contact
    metrics = dict(native=native+contact, without_contact=native, contact=contact,
                   instrumented=elapsed+mpc_contact+gait_contact, sensor_to_write=elapsed,
                   observation=obs, control=control, motor_write=motor,
                   other_control=np.maximum(0., control-inference-solver-motor),
                   mpc_contact=mpc_contact, gait_contact=gait_contact)
    if profile == 'elapsed':
        metrics['safety_and_gap'] = np.maximum(0., elapsed-obs-control)
    metrics['physics'] = physics
    metrics['native_physics'] = metrics['native'] + physics
    if 'cycle_ms' in z:
        cycle = _array(z, 'cycle_ms', (total,))
        if np.any(cycle+1e-7 < metrics['instrumented']+physics) or cycle.sum()>1000*wall+1e-5:
            raise ValueError('cycle does not enclose the measured intervals')
        metrics['cycle'] = cycle
    if mpc:
        metrics['solver_host'] = solver
        events = dict(solve=solve > 0, submit=submit > 0, receive=receive > 0)
    else:
        metrics['inference'] = inference
        events = dict(infer=inference > 0)
    compute = np.logical_or.reduce(list(events.values()))
    events.update(compute=compute, other=~compute)
    initial = np.concatenate([rows[0, 1:56], z['arm0'].ravel(), z['stand'].ravel(), z['mu'].ravel()])
    if not np.isfinite(initial).all():
        raise ValueError('invalid initial state')
    names = ('solve', 'dispatch_measured', 'prepare_prediction', 'submit', 'receive')
    calls = dict(zip(names, map(int, counts[-1])))
    calls.update(infer=int(np.count_nonzero(inference)),
                 earlier_force_ticks=int(np.count_nonzero((source[:, 4] >= 0)
                                                         & (source[:, 4] < np.arange(total)))))
    return Trial(case['name'], path, _condition(case), profile, n, wall, setup, bool(z['boot']),
                 initial, rows[:, 56:], metrics, events, calls)


def _longest(mask):
    indices = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return int(np.max(indices[1::2]-indices[::2],initial=0))


def _summarize(x):
    p50, p95 = np.percentile(x, [50, 95])
    return dict(ticks=len(x), p50_ms=float(p50), p95_ms=float(p95), max_ms=float(x.max()),
                mean_ms=float(x.mean()), over10_pct=float((x > 10.).mean()*100.),
                over10=int((x>10.).sum()),total_ms=float(x.sum()),longest_over10=_longest(x>10.))


def _windows(t):
    k = np.arange(len(t.command)-1)
    active = t.events['compute']
    first_compute = np.flatnonzero(active)[0]
    yield 'first_compute', 'compute', k == first_compute
    warmed = active & (k > first_compute) & (k < t.n)
    if warmed.any():
        yield 'warm_compute', 'compute', warmed
    windows = dict(all=k >= 0, first=k == 0, warm=(k > 0) & (k < t.n),
                   steady=(k >= 150) & (k < t.n), released=k >= t.n)
    for window, mask in windows.items():
        if mask.any():
            yield window, 'all', mask
        if window == 'first':
            continue
        for event, active in t.events.items():
            if event not in ('compute', 'other') and window != 'all':
                continue
            if np.any(mask & active):
                yield window, event, mask & active


def _aggregate(trials, report):
    groups = {}
    for t in trials:
        native = t.metrics['native']
        first = int(np.flatnonzero(t.events['compute'])[0])
        report['cases'].append(dict(name=t.name, path=t.path, profile=t.profile, boot=t.boot,
                                    ticks=len(native), n=t.n, wall_s=t.wall, setup_s=t.setup,
                                    first_ms=float(native[0]), first_compute_tick=first,
                                    first_compute_ms=float(native[first]), **t.counts,
                                    condition=t.condition))
        for phase, event, mask in _windows(t):
            groups.setdefault((phase, event), []).append((t, mask))
            if event == 'all':
                report['case_summary'].append(dict(name=t.name, path=t.path, profile=t.profile,
                                                   phase=phase, **_summarize(native[mask])))
    for (phase, event), group in groups.items():
        first = group[0][0]
        head = dict(profile=first.profile, path=first.path, phase=phase, event=event, cases=len(group))
        for label in first.metrics:
            if not all(label in item.metrics for item, mask in group):
                continue
            values = np.concatenate([item.metrics[label][mask] for item, mask in group])
            stats = _summarize(values)
            stats['longest_over10'] = max(_longest(mask & (item.metrics[label]>10.))
                                          for item, mask in group)
            if label == 'native':
                report['summary'].append(dict(**head, **stats))
            report['breakdown'].append(dict(**head, metric=label, **stats))


def analyze(files, paths=DEFAULT_PATHS):
    """Return JSON-serializable, complete-case timing tables and all exclusion reasons."""
    paths = tuple(paths)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('distinct paths required')
    report = dict(notes=NOTES, paths=list(paths), cases=[], case_summary=[], excluded=[], summary=[],
                  breakdown=[], relative=[], totals=[])
    groups = {}
    for filename in files:
        try:
            with np.load(filename, allow_pickle=False) as z:
                case = json.loads(str(z['case']))
                if case['path'] not in paths:
                    continue
                t = _read(z, case)
                groups.setdefault(t.condition, {}).setdefault(t.path, []).append(t)
        except (ValueError, KeyError, TypeError, OSError, EOFError, zipfile.BadZipFile) as exc:
            report['excluded'].append(dict(name=str(filename), reason=str(exc)))
    cohorts = {}
    for group in groups.values():
        trials = [t for values in group.values() for t in values]
        first = trials[0]
        missing = [p for p in paths if p not in group]
        if missing:
            reason = 'missing '+','.join(missing)
        elif len(trials) != len(paths):
            reason = 'duplicate path for condition'
        elif any(t.profile != first.profile for t in trials):
            reason = 'different timing profile'
        elif any(('cycle' in t.metrics)!=('cycle' in first.metrics) for t in trials):
            reason = 'different loop instrumentation'
        elif any(not np.array_equal(t.command, first.command) for t in trials):
            reason = 'different external command'
        elif any(not np.array_equal(t.initial, first.initial) for t in trials):
            reason = 'different initial state, stand, arm or friction'
        else:
            cohorts.setdefault(first.profile, []).append(group)
            continue
        report['excluded'].extend(dict(name=t.name, reason=reason) for t in trials)
    for profile, cohort in cohorts.items():
        for path in paths:
            trials = [group[path][0] for group in cohort]
            _aggregate(trials, report)
            report['totals'].append(dict(profile=profile, path=path, cases=len(trials),
                                         wall_s=sum(t.wall for t in trials),
                                         setup_s=sum(t.setup for t in trials)))
        for base in report['summary']:
            if base['profile'] != profile or base['event'] != 'all':
                continue
            for row in report['summary']:
                if (row['profile'] != profile or row['phase'] != base['phase']
                        or row['event'] != 'all' or paths.index(row['path']) <= paths.index(base['path'])):
                    continue
                ratios = {k[:-3]+'_ratio': base[k]/row[k] if row[k] else None
                          for k in ('mean_ms', 'p50_ms', 'p95_ms', 'max_ms')}
                report['relative'].append(dict(profile=profile, phase=base['phase'],
                    reference=base['path'], candidate=row['path'], cases=len(cohort),
                    ticks=row['ticks'], **ratios))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='+')
    parser.add_argument('--paths', default=','.join(DEFAULT_PATHS))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.files, args.paths.split(','))
    args.out.mkdir(parents=True, exist_ok=True)
    for table in ('cases', 'case_summary', 'excluded', 'totals', 'summary', 'breakdown', 'relative'):
        rows = report[table]
        with (args.out/(table+'.csv')).open('w', newline='') as out:
            if rows:
                writer = csv.DictWriter(out, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (args.out/'timing.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Matched', len(report['cases']), 'excluded', len(report['excluded']))
    if not report['summary']:
        parser.error('No complete matched cohort, see excluded.csv')


if __name__ == '__main__':
    main()
