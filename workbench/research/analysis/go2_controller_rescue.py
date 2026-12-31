"""Matched standalone MPPI, D0 and D2 trials. No switching is simulated here."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_repair_audit as audit
from .go2_compound_score import stable, within
from .go2_compound_timing import _longest, _summarize
from .go2_compound_transitions import write_table


PATHS = ('A', 'D0', 'D2')
LANES = ('oldF', 'newF', 'oldMPC', 'newMPC')


def ticket_events(writes, source):
    """Receive counts increment on entry. The accepted ticket changes only on return."""
    counts = writes[:, 2:7]
    diff = np.diff(counts, axis=0, prepend=np.zeros((1, 5)))
    solve, measured, predicted, submit, receive = diff.T
    ids = np.maximum(0, source[:, 3])
    committed = np.diff(ids, prepend=0)
    # In this sealed comparison there is no lookahead or asynchronous backlog.
    # If that changes, a submit and receive may no longer refer to the same job.
    if (solve.any() or predicted.any() or not np.array_equal(measured, submit)
            or not np.array_equal(receive, submit) or not np.isin(submit, [0, 1]).all()
            or not np.isin(committed, [0, 1]).all() or np.any(committed > receive)):
        raise ValueError("Unexpected MPPI schedule or ticket order")
    force = (writes[:, 1] == 0)
    old = force & (source[:, 4] >= 0) & (source[:, 4] < np.arange(len(source)))
    age = np.arange(len(source))[old] - source[old, 4]
    return submit.astype(bool), dict(
        submit=int(submit.sum()), receive_calls=int(receive.sum()),
        accepted=int(committed.sum()), unsuccessful=int((receive-committed).sum()),
        prior_force_ticks=int(old.sum()), max_prior_age=int(age.max(initial=0)),
        no_ticket_force_ticks=int(np.sum(force & (source[:, 4] < 0))),
        controller_fault_ticks=int(np.count_nonzero(source[:, 6])))


def stand_components(rows, ref):
    """Identify overlapping physical Stand violations on the measured final second."""
    rpy = np.deg2rad(rows[:, 4:6])
    rot = Rotation.from_euler('xyz', rows[:, 4:7], degrees=True).inv().as_matrix()
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    local = np.einsum('tij,tfj->tfi', rot, feet-rows[:, None, 1:4])
    xy = np.linalg.norm(local[:, :, :2]-ref['feet'][:, :2], axis=2).max(1)
    joint = abs(rows[:, 20:32]-ref['joints']).max(1)
    failed = dict(load=(rows[:, 10:14] <= 5).any(1), level=np.ptp(feet[:, :, 2], axis=1) >= .01,
                  tilt=abs(rpy).max(1) > .06, speed=np.linalg.norm(rows[:, 14:17], axis=1) >= .02,
                  angular=np.linalg.norm(rows[:, 17:20], axis=1) >= .08, joint=joint > np.deg2rad(3),
                  foot=xy > .01, height=abs(rows[:, 3]-ref['body'][2]) > .01,
                  angle=abs(rpy-ref['rpy'][:2]).max(1) > np.deg2rad(1))
    if not np.array_equal(~np.logical_or.reduce(list(failed.values())), rows[:, 9]):
        raise ValueError("Stand reasons differ from recorded physical gate")
    return dict(foot_peak_mm=1000*xy.max(), joint_peak_deg=np.rad2deg(joint.max()),
                **{k+'_bad_ticks': int(v.sum()) for k, v in failed.items()})


def movement(d, rows):
    """Separate tracking and measured tilt before release from full task success."""
    n = d['n']
    moving = rows[:n+1]
    track = d.get('track_windows')
    if track is None:
        track = len(rows) > 350 and all(within(x, d[k]) for x, k in zip(
            rows[0, 56:59], ('rx', 'ry', 'rw'), strict=True))
    return dict(tracking=bool(track), motion_tilt=float(abs(moving[:, 4:6]).max()),
                motion_recovery=int(np.any(moving[:, 7])), motion_reposition=int(np.any(moving[:, 8])),
                motion_complete=bool(len(rows) > n and not (d['ticks'] == n and d['fault'])))


@dataclass
class Trace:
    record: dict
    stage: np.ndarray
    parts: dict
    submitted: np.ndarray

    def windows(self):
        k = np.arange(len(self.submitted))
        n = self.record['n']
        yield 'all', k >= 0
        yield 'first', k == 0
        yield 'moving', k < n
        yield 'after150', (k >= 150) & (k < n)
        yield 'released', k >= n
        if self.record['path'] == 'A':
            yield 'submit_receive', self.submitted
            yield 'no_submit', ~self.submitted


def components(z, d):
    """Apply go2_compound_timing's native definition, including interrupted runs.

    A D2 reversal can hold Stand between commands. audit.trial has already
    checked actual inference ticks against stride_trace, including that pause.
    """
    obs, control, _, mpc_contact, gait_contact = z['ms'].T
    inferred, host, motor, envelope = z['timing'].T
    elapsed = z['elapsed_ms']
    if (not np.allclose(control, envelope, atol=1e-8, rtol=1e-7)
            or np.any(inferred+host+motor > control+1e-7) or np.any(elapsed+1e-7 < obs+control)):
        raise ValueError("Inconsistent nested timing")
    mpc = d['path'] == 'A'
    if (mpc and inferred.any()) or (not mpc and host.any()):
        raise ValueError("Unexpected mixed controller")
    contact = mpc_contact if mpc else gait_contact
    return dict(native=(control if mpc else elapsed)+contact, contact=contact,
                observation_and_gap=np.zeros_like(elapsed) if mpc else elapsed-control,
                control=control, solver_host=host, inference=inferred, motor=motor,
                other_control=np.maximum(0., control-inferred-host-motor))


def read_trial(root, spec, freeze, reg, ref, cached):
    case, lane, sha = spec
    file = root/'results'/(case['name']+'.npz')
    d, _, _, _, _ = audit.trial(file, case, lane, sha, freeze, ref, reg)
    if d['sha256'] != cached['sha256'] or str(d['task_pass']) != cached['task_pass']:
        raise ValueError('Changed trial or verdict '+case['name'])
    with np.load(file, allow_pickle=False) as z:
        rows = z['rows']
        record = {k:d.get(k) for k in (
            'name', 'condition', 'lane', 'path', 'group', 'domain', 'key', 'ticks', 'n',
            'rx', 'ry', 'rw', 'roll', 'pitch', 'recovery', 'reposition', 'stand', 'home',
            'first_violation', 'first_cause', 'fault', 'task_pass', 'reason', 'command_boot',
            'prepared_mp', 'solo', 'independent', 'sha256')}
        record.update(movement(d, rows), expected=d['n']+case.get('tail',220))
        submitted = np.zeros(d['ticks'], dtype=bool)
        if d['path'] == 'A':
            if json.loads(str(z['solver_meta']))['lookahead']:
                raise ValueError("Expected no lookahead")
            submitted, calls = ticket_events(z['write'], z['source'])
            if calls['submit'] != d['submits'] or calls['receive_calls'] != d['receives']:
                raise ValueError("Solver call mismatch")
            record.update(calls, internal_stand=stable(z['stages'][d['n']+1:] == 'stand', 50))
        if d['ticks'] == record['expected'] and not d['fault']:
            target = ref
            if case.get('pose') == 'capture':
                target = {k:z['capture_'+k] for k in ref}
            record.update(stand_components(rows[-100:], target))
        return Trace(record, z['stages'][:-1], components(z, d), submitted)


def matched(records):
    return all(d['ticks'] == d['expected'] and not d['fault'] for d in records)


def comparisons(traces, lane):
    by_path = {t.record['path']:t.record for t in traces}
    a, d0, d2 = [by_path[k] for k in PATHS]
    return dict(condition=a['condition'], lane=lane, group=a['group'], key=a['key'],
                matched_length=matched(by_path.values()),
                a_only_success=bool(a['task_pass'] and not d2['task_pass']),
                a_avoids_abort=bool(d2['fault'] and not a['fault'] and a['ticks'] == a['expected']),
                **{path+'_'+k:by_path[path][k] for path in PATHS for k in
                   ('name','task_pass','ticks','tracking','motion_tilt','roll','pitch','stand',
                    'home','fault','first_violation','first_cause','reason')})


def peak(trace, metric, mask):
    data = trace.parts[metric]
    i = int(np.argmax(np.where(mask, data, -1.)))
    return dict(name=trace.record['name'], tick=i, stage=trace.stage[i],
                released=i >= trace.record['n'], submit_receive=trace.submitted[i],
                **{k+'_ms':val[i] for k,val in trace.parts.items()})


def summarize(traces, scope):
    """Concatenate only for distribution statistics. Streaks reset per trial."""
    active = defaultdict(list)
    for t in traces:
        for phase, mask in t.windows():
            if mask.any():
                active[t.record['path'], phase].append((t, mask))
    for (path, phase), batch in active.items():
        for metric in ('native', 'solver_host' if path == 'A' else 'inference'):
            values = [t.parts[metric][mask] for t, mask in batch]
            stats = _summarize(np.concatenate(values))
            lengths = [_longest(mask & (t.parts[metric] > 10.)) for t, mask in batch]
            stats['longest_over10'] = max(lengths)
            stats['longest_name'] = batch[int(np.argmax(lengths))][0].record['name'] if max(lengths) else ''
            t, mask = batch[int(np.argmax([x.max() for x in values]))]
            yield dict(scope=scope, path=path, window=phase, metric=metric, trials=len(batch),
                       **stats, **peak(t, metric, mask))


def audit_controllers(root):
    freeze, queue = audit.verify_registry(root)
    if audit.fingerprint(root/'checks/novel.json') != audit.PIN:
        raise ValueError("Changed reserved conditions")
    reg = {c['condition']:c for c in json.loads((root/'checks/novel.json').read_text())['conditions']}
    with np.load(root/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        ref = {k:z[k] for k in ('body','feet','joints','rpy')}
    with (root/'audit/trials.csv').open() as f:
        cached = {r['name']:r for r in csv.DictReader(f)}
    index = {}
    for spec in queue.values():
        case, lane, _ = spec
        if case['path'] in PATHS and case['group'] != 'handover':
            key = (case['condition'], case['path'])
            if key in index:
                raise ValueError('Duplicate '+str(key))
            index[key] = spec
    tables, groups = defaultdict(list), defaultdict(list)
    for (condition, path), (_, lane, _) in index.items():
        if path != 'A' or lane not in LANES:
            continue
        specs = [index[condition, p] for p in PATHS]
        files = [root/'results'/(s[0]['name']+'.npz') for s in specs]
        if not all(audit.match(files[0], f) for f in files[1:]):
            raise ValueError("Different initial conditions or commands "+condition)
        traces = [read_trial(root, spec, freeze, reg, ref, cached[spec[0]['name']]) for spec in specs]
        comparison = comparisons(traces, lane)
        tables['conditions'].append(comparison)
        groups['MPPI_all_observed'].append(traces[0])
        for t in traces:
            t.record.update(mp_lane=lane, matched_length=comparison['matched_length'])
            tables['trials'].append(t.record)
            tables['peaks'].append(dict(path=t.record['path'], matched_length=comparison['matched_length'],
                                        **peak(t, 'native', np.ones(len(t.submitted), dtype=bool))))
        if comparison['matched_length']:
            for group in (lane, 'all_matched', 'F_matched' if lane.endswith('F') else 'other_matched'):
                groups[group].extend(traces)
    for group, traces in groups.items():
        tables['timing'].extend(summarize(traces, group))
    for (condition,path), (case, lane, _) in index.items():
        if path == 'D2' and (condition,'A') not in index:
            row = cached.get(case['name'])
            if row and row['task_pass'] == 'False':
                tables['without_mp'].append({k:row[k] for k in
                    ('name','condition','lane','first_violation','first_cause','reason','sha256')})
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output directory')
    tables = audit_controllers(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        write_table(args.out/(key+'.csv'), rows)
        print(key, len(rows))


if __name__ == '__main__':
    main()
