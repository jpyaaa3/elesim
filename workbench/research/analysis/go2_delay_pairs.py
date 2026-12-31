"""Paired 10 vs 20 ms comparison on the original 32 fixed-D2 inputs.

The alternate delay is a post-freeze control, never a second blind draw.
Call with ROOT pointing to the parent archive, not its delay/ directory.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_transitions import write_table
from .go2_repair_audit import trial
from .go2_robustness_margins import equal_inputs, margins, signals
from ..experiments.go2_delay_pairs import opposite, registered


RESERVED = 'dda83a40e3884daea92353160a050494e020ec8c4444f049dd63f2d36cbed2b6'


def verify(root, freeze):
    """Refuse a different source tree or a reshuffled, edited launch plan."""
    parent, plans = registered(root)
    directory = root/'delay'
    for path, sha in freeze['files'].items():
        if path.startswith(('src/', 'd100/')) or path == 'go2_repair_gpu.sh':
            if fingerprint(directory/path) != sha:
                raise ValueError('Different trial source '+path)
    expected = [c for lane in plans.values() for c in lane]
    reserve = directory/'checks/reserved.json'
    if fingerprint(reserve) != RESERVED or json.loads(reserve.read_text()) != expected:
        raise ValueError('Changed pre-registration')
    for name, cases in plans.items():
        if json.loads((directory/'plans'/(name+'.json')).read_text()) != cases:
            raise ValueError('Changed trial list '+name)
    return parent, plans


def first_change(a, b):
    """First differing observed row, without interpreting a shorter tail."""
    n = min(len(a), len(b))
    if not n or a.shape[1:] != b.shape[1:]:
        raise ValueError('Incompatible samples')
    changed = np.flatnonzero(np.any(a[:n] != b[:n], axis=1))
    return int(changed[0]) if len(changed) else None


def body_force(r, request):
    if not request.size:
        return np.empty((0, 3))
    if request.shape != (10, 4) or not np.array_equal(request[:, 0], np.arange(100, 110)):
        raise ValueError('Different force interval')
    return Rotation.from_euler('xyz', r[100:110, 4:7], degrees=True).inv().apply(request[:, 1:])


def compare_inputs(old, new):
    """The original noise stream is drawn on output ticks, not sensor timestamps."""
    count = equal_inputs({'fixed': old, 'paired': new}, ('fixed', 'paired'))
    if old['pulse'].shape != new['pulse'].shape or not np.allclose(
            old['pulse'], new['pulse'], rtol=0, atol=1.e-6):
        raise ValueError('Different body-frame wrench')
    first_sensor = first_change(old['sensed'], new['sensed'])
    first_output = first_change(old['write'], new['write'])
    first_state = first_change(old['rows'][:, 1:56], new['rows'][:, 1:56])
    if first_sensor is None or first_sensor < 2:
        raise ValueError('No valid difference from delivery delay')
    if ((first_output is not None and first_output < first_sensor) or
            (first_state is not None and (first_output is None or first_state <= first_output))):
        raise ValueError('Trajectory diverged before delay could affect motor output')
    return dict(equal_noise_samples=count, first_sensor_difference=first_sensor,
                first_leg_difference=first_output, first_state_difference=first_state,
                max_body_pulse_error_n=float(np.max(abs(new['pulse']-old['pulse']), initial=0.)))


def inspect(file, case, lane, sha, manifest, ref):
    # The supplemental lane's NPZ carries its own plan hash and an empty
    # freeze ID. Never attribute it to the original pre-selection freeze.
    reg = {case['condition']: case}
    d, _, variation, _, _ = trial(file, case, lane, sha, manifest, ref, reg)
    if not d['independent']:
        raise ValueError('Solver ownership changed')
    checks = ['parameters_ok', 'sensed_ok', 'noise_sequence_ok', 'gain_ok', 'servo_verified',
              'arm_command_ok', 'mu_ok']
    if case['domain'] in ('H3', 'H4'):
        checks.append('mass_ok')
    if case['pose'] == 'capture':
        checks.extend(['capture_reference_ok', 'capture_stand_flags_ok'])
    if case['push'] and d['ticks'] >= 110:
        checks.append('push_verified')
    if any(not variation.get(key) for key in checks):
        raise ValueError('Unproved physical settings '+file.stem)
    with np.load(file, allow_pickle=False) as z:
        inputs = signals(z, case)
        r = inputs['rows']
        inputs.update(sensed=z['domain_sensed'], write=z['write'][:, 7:19],
                      pulse=body_force(r, z['domain_force']))
        if case['pose'] == 'capture':
            ref = {k: z['capture_'+k] for k in ('feet', 'joints', 'body', 'rpy')}
    if d['ticks'] <= d['n']:
        # A physical abort still counts. The terminal gate lacks a full window.
        row = dict(name=d['name'], condition=d['condition'], domain=case['domain'], key=case['key'],
                   passed=False, first_tick=d['first_violation'], first_cause=d['first_cause'],
                   ticks=d['ticks'], n=d['n'], complete=False, stand=False, home=False,
                   fault=d['fault'], sha256=d['sha256'], tilt_gap_deg=10.-max(d['roll'], d['pitch']))
    else:
        row = margins(d, variation, r, ref)
    row.update(delay_ms=10*case['delay'], source='frozen' if manifest['id'] else 'opposite',
               initial_sha256=variation['initial_sha256'], noise_sha256=variation['noise_sha256'],
               plan_hash=sha, sensor_error=variation['sensor_max_error'],
               gain_write_error_nm=variation['gain_writer_error_nm'], mu=variation['mu'][0],
               gain=case['gain'], gyro_sigma=case['gyro_sigma'], mass_kg=variation['mass_kg'],
               push_impulse_ns=variation.get('push_scalar_impulse_ns'),
               arm_path_ok=variation['arm_path_ok'], arm_tracking_ok=variation['arm_tracking_ok'],
               arm_max_ratio=variation['arm_max_ratio'], variation_ok=variation['variation_ok'])
    return row, inputs


def paired(a, b):
    if (a['condition'] != b['condition'] or a['initial_sha256'] != b['initial_sha256'] or
            {a['delay_ms'], b['delay_ms']} != {10, 20} or {a['source'], b['source']} != {'frozen', 'opposite'}):
        raise ValueError('Not a matched delay pair')
    fast, slow = sorted((a, b), key=lambda r: r['delay_ms'])
    out = dict(condition=a['condition'], domain=a['domain'], key=a['key'],
               original_ms=next(t['delay_ms'] for t in (a, b) if t['source'] == 'frozen'),
               improved_at_10=fast['passed'] and not slow['passed'],
               lost_at_10=slow['passed'] and not fast['passed'],
               both_passed=fast['passed'] and slow['passed'],
               both_failed=not fast['passed'] and not slow['passed'])
    for label, t in [('10', fast), ('20', slow)]:
        for field in ('name', 'passed', 'first_tick', 'first_cause', 'fault', 'stand', 'home',
                      'tracking', 'tail_ticks', 'deadline_cause', 'revoked_at', 'revoked_cause',
                      'speed_pct', 'yaw_pct', 'tilt_gap_deg', 'complete'):
            out[field+'_'+label] = t.get(field)
    for field in ('speed_gap_pp', 'yaw_gap_pp', 'tilt_gap_deg', 'home_gap_ticks',
                  'feet100_gap_mm', 'declared_omega_gap'):
        values = fast.get(field), slow.get(field)
        out[field+'_10_minus_20'] = values[0]-values[1] if None not in values else None
    return out


def summary(rows):
    out = []
    for domain in ('all', 'X1', 'X2', 'H3', 'H4'):
        subset = [r for r in rows if domain == 'all' or r['domain'] == domain]
        record = dict(domain=domain, planned=32 if domain == 'all' else 8, matched=len(subset))
        for key in ('both_passed', 'both_failed', 'improved_at_10', 'lost_at_10'):
            record[key] = sum(r[key] for r in subset)
        for delay in ('10', '20'):
            for key in ('passed', 'tracking', 'stand', 'home', 'complete', 'fault'):
                col = key+'_'+delay
                record[col] = sum(bool(r[col]) for r in subset)
            record['tracking_unmeasured_'+delay] = sum(r['tracking_'+delay] is None for r in subset)
            causes = Counter(r['first_cause_'+delay] or 'unknown' for r in subset
                             if not r['passed_'+delay])
            record['first_cause_'+delay] = json.dumps(causes, sort_keys=True)
        out.append(record)
    return out


def run(root, partial=False):
    freeze, queue = verify_registry(root)
    parent, plans = verify(root, freeze)
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref = {k: z[k] for k in ('joints', 'feet', 'body', 'rpy')}
    with (root/'audit/trials.csv').open(newline='') as f:
        controls = {r['name']: r for r in csv.DictReader(f) if r['name'].startswith('N-random-')}
    dest = root/'delay'
    outcomes, pairs, missing = [], [], []
    for tag, cases in plans.items():
        plan_hash = fingerprint(dest/'plans'/(tag+'.json'))
        for case in cases:
            c = parent[case['condition']]
            if case != opposite(c):
                raise ValueError('Difference beyond sensor delay')
            file = dest/'results'/(case['name']+'.npz')
            if not file.is_file():
                missing.append(dict(name=case['name'], lane=tag))
                continue
            _, lane, sha = queue[c['name']]
            old, inputs = inspect(root/'results'/(c['name']+'.npz'), c, lane, sha, freeze, ref)
            prior = controls[c['name']]
            if old['sha256'] != prior['sha256'] or str(old['passed']) != prior['task_pass']:
                raise ValueError('Historical result mismatch')
            current, other = inspect(file, case, lane, plan_hash, dict(id='', boot=[lane]), ref)
            row = paired(old, current)
            row.update(compare_inputs(inputs, other))
            pairs.append(row)
            outcomes.extend((old, current))
    if missing and not partial:
        raise ValueError(f'Missing {len(missing)} paired results')
    stats = summary(pairs)
    for label, records in [('trials', outcomes), ('pairs', pairs), ('summary', stats), ('missing', missing)]:
        write_table(dest/'checks'/('delay-'+label+'.csv'), records)
    print(stats[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--partial', action='store_true')
    run(**vars(parser.parse_args()))
