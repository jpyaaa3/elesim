"""Read the sealed 32 x 6 flat-ground draw. Only write robustness-*.csv.

Existing gates own acceptance. Signed gaps, four half-second subwindows,
and policy-pair differences below are descriptive diagnostics.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_score import velocity
from .go2_compound_transitions import write_table
from .go2_lateral_support import physical
from .go2_repair_audit import trial
from ..experiments.go2_repair_evaluation import BLIND, EVALUATED


POLICIES = ('D0', 'fixed', *EVALUATED)


def tracking(v, command):
    axis = np.flatnonzero(command[:2])
    if len(axis) != 1 or not command[2]:
        raise ValueError('Expected translation and yaw')
    if len(v) < 350:
        return dict(tracking=None)
    i = int(axis[0])
    span = v[150:350]
    ratio = 100.*span.mean(axis=0)[[i, 2]]/command[[i, 2]]
    rates = 100.*span.reshape(4, 50, 3).mean(axis=1)[:, [i, 2]]/command[[i, 2]]
    gaps = 10.-abs(ratio-100.)
    windows = 10.-abs(rates-100.)
    return dict(tracking=bool(min(gaps) >= -1.e-8), speed_pct=ratio[0], yaw_pct=ratio[1],
                speed_gap_pp=gaps[0], yaw_gap_pp=gaps[1], tracking_gap_pp=min(gaps),
                zero_axis='yx'[i], zero_abs_mean_m_s=abs(span[:, 1-i]).mean(),
                half_speed_min_pct=rates[:, 0].min(), half_speed_max_pct=rates[:, 0].max(),
                half_yaw_min_pct=rates[:, 1].min(), half_yaw_max_pct=rates[:, 1].max(),
                half_outside_count=int((windows.min(axis=1) < -1.e-8).sum()),
                half_min_gap_pp=windows.min())


def terminal(ready, failures, metrics, loads):
    """Indices are relative to release, zero is excluded from Stand."""
    if len(ready) != 221:
        return dict(complete=False, observed_stop_ticks=len(ready)-1)
    hits = np.flatnonzero(ready[1:])+1
    first = int(hits[0]) if len(hits) else None
    revoked = np.flatnonzero(ready[1:-1] & ~ready[2:])+2
    tail = int(np.cumprod(ready[:0:-1]).sum())
    start = 221-tail if tail else None
    def reasons(t):
        return ' '.join(key for key, mask in failures.items() if mask[t])
    last = 220-tail
    return dict(complete=True, observed_stop_ticks=220, first_stand=first,
                stable_from=start, tail_ticks=tail, home_gap_ticks=tail-100,
                stand50_tail_gap_ticks=tail-50, revocations=len(revoked),
                revoked_at=int(revoked[0]) if len(revoked) else None,
                revoked_cause=reasons(revoked[0]) if len(revoked) else '',
                declared_omega_gap=.08-max(metrics['omega_rad_s'][first:]) if first else None,
                deadline_cause=reasons(121), last_unstable=last or None,
                last_unstable_cause=reasons(last) if last else '',
                speed100_gap_mm_s=20.-max(metrics['speed_mm_s'][121:]),
                omega100_gap_rad_s=.08-max(metrics['omega_rad_s'][121:]),
                feet100_gap_mm=10.-max(metrics['max_xy_mm'][121:]),
                joints100_gap_deg=3.-max(metrics['max_joint_deg'][121:]),
                load100_gap_n=float(loads[121:].min())-5.)


def margins(d, x, r, ref):
    n = d['n']
    if len(r) <= n:
        raise ValueError('No stop request in this archive')
    failures, metrics = physical(r[n:], ref)
    tilt = abs(r[:, 4:6]).max()
    air = round(100*d['max_air_s'])
    out = dict(name=d['name'], condition=d['condition'], domain=d['domain'], key=d['key'],
               path=d['diagnostic'] or ('fixed' if d['path'] == 'D2' else d['path']),
               sha256=d['sha256'], n=n, ticks=d['ticks'], passed=d['task_pass'],
               fault=d['fault'], first_tick=d['first_violation'], first_cause=d['first_cause'],
               stand=d['stand'], home=d['home'], arm_path=x['arm_path_ok'],
               roll_deg=d['roll'], pitch_deg=d['pitch'], tilt_gap_deg=10.-tilt,
               envelope_angle_gap_deg=np.rad2deg(.55)-tilt,
               envelope_height_gap_mm=1000*(min(r[:, 3])-.20),
               airborne_ticks=air, support_stop_gap_ticks=10-air,
               knee_mm=1000*d['min_knee_m'], brake_peak_cm=d['peak_cm'],
               recovery=d['recovery'], reposition=d['reposition'], independent=d['independent'])
    out.update(tracking(velocity(r), r[0, 56:59]))
    out.update(terminal(r[n:, 9] > 0, failures, metrics, r[n:, 10:14]))
    return out


def equal_inputs(inputs, labels):
    """Check like-for-like streams, comparing prefixes on two aborted runs."""
    if set(inputs) != set(labels):
        raise ValueError('Missing paired policies')
    base = inputs['fixed']
    count = min(len(value['noise']) for value in inputs.values())
    for item in inputs.values():
        for key in ('state', 'arm0', 'stand', 'history', 'mu', 'gain', 'mass', 'links'):
            if not np.array_equal(item[key], base[key]):
                raise ValueError('Different physical start or plant '+key)
        for key in ('noise', 'cmd', 'arm_target'):
            n = min(len(item[key]), len(base[key]))
            if not n or not np.array_equal(item[key][:n], base[key][:n]):
                raise ValueError('Different paired sequence '+key)
    return count


def pair(before, after):
    if before['condition'] != after['condition']:
        raise ValueError('Different physical conditions')
    change = int(after['passed']) - int(before['passed'])
    row = dict(condition=before['condition'], before=before['path'], after=after['path'],
               before_ok=before['passed'], after_ok=after['passed'], gain=change == 1,
               loss=change == -1, delta=change, before_first=before['first_cause'],
               after_first=after['first_cause'], before_short=not before['complete'],
               after_short=not after['complete'])
    for key in ('speed_gap_pp', 'yaw_gap_pp', 'tilt_gap_deg', 'home_gap_ticks',
                'declared_omega_gap', 'feet100_gap_mm'):
        vals = before.get(key), after.get(key)
        row['delta_'+key] = vals[1]-vals[0] if None not in vals else None
    return row


def audit_index(path):
    out = {}
    with path.open(newline='') as f:
        for item in csv.DictReader(f):
            k = item['name']
            if not k.startswith('N-random-'):
                continue
            if k in out:
                raise ValueError('Repeated audit record '+k)
            out[k] = item
    if len(out) != 192:
        raise ValueError('Missing randomization audit records')
    return out


def signals(z, c):
    r = z['rows']
    if 'correction' in c:
        label = c['diagnostic']
        action = z['draw_action']
        intended = np.array([r[0, 57] != 0., r[0, 57] != 0., r[0, 56] > 0.])
        if (c['correction']['weights'] != EVALUATED[label] or bool(z['draw_explore']) or
                action.shape != (len(z['draw_tick']), 3) or not np.isfinite(action).all() or
                np.any(action[:, ~intended])):
            raise ValueError('Policy identity or action mismatch')
        maximum = np.max(abs(action), axis=0)
    else:
        maximum = np.zeros(3)
    return dict(state=r[0, :56], rows=r, arm0=z['arm0'], stand=z['stand'],
                history=z['history0'], mu=z['mu'], gain=z['servo_gain'],
                mass=z['domain_mass'], links=z['domain_live_links'], noise=z['domain_gyro_noise'],
                cmd=r[:, 56:59], arm_target=z['arm_target'], maximum=maximum)


def audit_case(root, spec, reg, freeze, ref, reports):
    c, lane, sha = spec
    name = c['name']
    file = root/'results'/(name+'.npz')
    d, _, x, _, _ = trial(file, c, lane, sha, freeze, ref, reg)
    a, b, p = (table[name] for table in reports)
    if (a['sha256'] != d['sha256'] or b['initial_sha256'] != x['initial_sha256'] or
            b['noise_sha256'] != x['noise_sha256'] or a['task_pass'] != str(d['task_pass']) or
            p['ok'] != a['task_pass'] or not d['independent']):
        raise ValueError('Archive mismatch '+name)
    for key in ('parameters_ok', 'mu_ok', 'arm_command_ok', 'arm_tracking_ok', 'sensed_ok',
                'noise_sequence_ok', 'servo_verified', 'gain_ok', 'mass_ok', 'push_verified',
                'capture_reference_ok', 'capture_stand_flags_ok', 'arm_path_ok', 'variation_ok'):
        if key in x and str(x[key]) != b[key]:
            raise ValueError('Audit drift '+key+' '+name)
        if key not in ('arm_path_ok', 'variation_ok') and key in x and not x[key]:
            raise ValueError('Unverified physical input '+key+' '+name)
    with np.load(file, allow_pickle=False) as z:
        sample = signals(z, c)
        if c['pose'] == 'capture':
            ref = {k: z['capture_'+k] for k in ('feet', 'body', 'joints', 'rpy')}
    out = margins(d, x, sample['rows'], ref)
    if (out['path'] != p['path'] or str(out['tracking']) != p['tracking'] or
            not np.allclose([out['speed_pct'], out['yaw_pct']],
                            [float(p['speed_pct']), float(p['yaw_pct'])], atol=1.e-8, rtol=0)):
        raise ValueError('Changed tracking or policy '+name)
    out.update(initial_sha256=x['initial_sha256'], noise_sha256=x['noise_sha256'],
               sensor_error=x['sensor_max_error'], gain_error_nm=x['gain_writer_error_nm'],
               arm_error_ratio=x['arm_max_ratio'], arm_contacts=x['arm_contacts'],
               arm_observations=d.get('arm_observations'), arm_obs_error=d.get('arm_observation_error'),
               push_impulse_ns=x.get('push_scalar_impulse_ns'),
               lost_sign_ticks=x.get('lost_direction_ticks'), verified_variation=x['variation_ok'])
    return out, sample, x


def analyze(root):
    audit = root/'audit'
    reports = [audit_index(audit/(label+'.csv')) for label in ('trials', 'domains', 'blind_conditions')]
    freeze, queue = verify_registry(root)
    if freeze['weights'] or fingerprint(root/'checks/blind.json') != BLIND:
        raise ValueError('Expected selected fixed D2 and unchanged 32-condition draw')
    reg = {c['condition']: c for c in json.loads((root/'checks/blind.json').read_text())}
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref = {k: z[k] for k in ('feet', 'body', 'joints', 'rpy')}
    grouped = defaultdict(list)
    for spec in queue.values():
        case, lane, _ = spec
        if lane.startswith('blind'):
            grouped[case['condition']].append(spec)
    if len(reg) != 32 or set(grouped) != set(reg):
        raise ValueError('Incomplete physical registration')
    table, changes, controls = [], [], []
    for cond, specs in sorted(grouped.items()):
        cases, samples, evidence = {}, {}, {}
        for spec in specs:
            row, sample, x = audit_case(root, spec, reg, freeze, ref, reports)
            k = row['path']
            if k in cases:
                raise ValueError('Duplicate policy '+k)
            cases[k], samples[k], evidence[k] = row, sample, x
        prefix = equal_inputs(samples, POLICIES)
        n = reg[cond]['n']
        baseline = samples['fixed']['rows']
        for label in POLICIES:
            row, sample = cases[label], samples[label]
            r = sample['rows']
            row.update(same_to_release=np.array_equal(r[:n+1], baseline[:n+1]),
                       same_full=np.array_equal(r, baseline),
                       max_normalized_y_joint=sample['maximum'][0],
                       max_normalized_y_force=sample['maximum'][1],
                       max_normalized_brake=sample['maximum'][2])
            if str(row['same_full']) != reports[2][row['name']]['same_as_fixed']:
                raise ValueError('Trajectory identity mismatch')
            table.append(row)
        x = evidence['fixed']
        item = reg[cond]
        controls.append(dict(condition=cond, n=n, matched_routes=len(samples), noise_prefix=prefix,
                 distinct_noise_hashes=len({d['noise_sha256'] for d in evidence.values()}),
                 initial_sha256=x['initial_sha256'], noise_seed=item['noise_seed'],
                 delay_ticks=item['delay'], gyro_sigma=item['gyro_sigma'],
                 mu_scale=item['mu'], measured_mu=x['mu'][0], gain=item['gain'],
                 live_mass_kg=x['mass_kg'], upper_kg=x.get('upper_kg'),
                 upper_com_mm=None if 'upper_com_dx_m' not in x else 1000*x['upper_com_dx_m'],
                 arm_pose=item['pose'], dynamic=item['dynamic'], push_m_s2=item['push'],
                 max_sensor_error=max(d['sensor_max_error'] for d in evidence.values()),
                 max_gain_error_nm=max(d['gain_writer_error_nm'] for d in evidence.values()),
                 max_arm_error_ratio=max(d['arm_max_ratio'] for d in evidence.values()),
                 verified_variations=sum(bool(d['variation_ok']) for d in evidence.values()),
                 **{p: int(cases[p]['passed']) for p in POLICIES}))
        changes.append(pair(cases['D0'], cases['fixed']))
        for label in EVALUATED:
            changes.append(pair(cases['fixed'], cases[label]))
            if label.endswith('-guided'):
                changes.append(pair(cases[label.replace('-guided', '-plain')], cases[label]))
    return table, changes, controls


def summarize(rows, changes):
    result = []
    for path in POLICIES:
        group = [d for d in rows if d['path'] == path]
        done = [d for d in group if d['complete']]
        passed = [d for d in group if d['passed']]
        paired = [p for p in changes if p['before'] == 'fixed' and p['after'] == path]
        row = dict(path=path, tested=len(group), passed=len(passed), complete=len(done),
                   tracking=sum(d['tracking'] for d in group),
                   half_outside=sum(d['half_outside_count'] > 0 for d in group),
                   half_outside_passed=sum(d['half_outside_count'] > 0 for d in passed),
                   stand=sum(d['stand'] for d in group), home=sum(d['home'] for d in group),
                   revoked=sum(d['revocations'] > 0 for d in done),
                   identical_full=sum(d['same_full'] for d in group),
                   identical_to_release=sum(d['same_to_release'] for d in group))
        if paired:
            row.update(gain=sum(p['gain'] for p in paired), loss=sum(p['loss'] for p in paired),
                       net=sum(p['delta'] for p in paired))
        for key in ('speed_gap_pp', 'yaw_gap_pp', 'tracking_gap_pp', 'tilt_gap_deg',
                    'envelope_angle_gap_deg', 'envelope_height_gap_mm', 'support_stop_gap_ticks',
                    'home_gap_ticks', 'declared_omega_gap', 'feet100_gap_mm', 'speed100_gap_mm_s'):
            eligible = [d for d in group if d.get(key) is not None]
            worst = min(eligible, key=lambda d: d[key])
            row[key+'_min'] = worst[key]
            row[key+'_case'] = worst['condition']
            row[key+'_pass_min'] = min(d[key] for d in passed)
            row[key+'_pass_median'] = np.median([d[key] for d in passed])
        result.append(row)
    return result


def run(root):
    rows, changes, controls = analyze(root)
    summary = summarize(rows, changes)
    for label, records in (('inputs', controls), ('margins', rows), ('pairs', changes),
                           ('summary', summary)):
        write_table(root/'audit'/('robustness-'+label+'.csv'), records)
        print(label, len(records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
