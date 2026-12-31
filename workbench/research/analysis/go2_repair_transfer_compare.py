"""Audit exact replays, performance equivalence and paired outcome changes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_repair_transfer import analyze, compare, load, stats, write
from workbench.research.experiments.go2_repair_transfer import STRESS


def historical(a, b):
    """The earlier NPZ has no per-foot friction readback or standing servo array."""
    before, after = (json.loads(str(t['pins'])) for t in (a, b))
    pins = [p for p in before if p.endswith(('/config.yaml', '/robot.physics.urdf', '/diagonal_cts.pt'))]
    fields = {k: np.array_equal(a[k], b[k]) for k in
              ('rows', 'source', 'write', 'arm0', 'stage', 'phase', 'wait', 'infer', 'fault')}
    same = len(pins) == 3 and all(after.get(key) == before[key] for key in pins)
    return dict(name=a['case']['name'], config_model_actor=same, exact=all(fields.values()) and same, **fields)


def changed(a, b):
    first, second = (analyze(t)[0] for t in (a, b))
    pair = compare(a, b)
    keys = ('complete', 'motion_ok', 'tracking', 'stage50', 'stand50', 'home100', 'passed')
    loss, gain = [], []
    for key in keys:
        if first[key] != second[key]:
            (loss if first[key] else gain).append(key)
    return dict(pair, lost=' '.join(loss), gained=' '.join(gain),
                live_change=second['live']-first['live'], recovery_change=second['recovery']-first['recovery'],
                interruption_change=second['interruptions']-first['interruptions'],
                first_tick_deadline_change=second['first_tick_over10']-first['first_tick_over10'])


def paired_windows(trials):
    """Compare like-length wall-clock windows. A missed pair costs no credit."""
    by_path = {}
    for trial in trials.values():
        case = trial['case']
        if case['profile'] in STRESS:
            continue
        ident = (case['profile'], case['key'], case['seed'])
        by_path.setdefault(case['path'], {})[ident] = trial
    for before, after in [('mpc', 'mixed'), ('catch', 'prepared'), ('prepared', 'packet'),
                          ('catch', 'D2'), ('catch', 'reach'), ('catch', 'reserve'), ('reserve', 'bearing'),
                          ('reserve', 'D2'), ('bearing', 'D2'),
                          *(('mixed', path) for path in sorted(set(by_path)-{'mixed', 'mpc'}))]:
        first, second = by_path.get(before, {}), by_path.get(after, {})
        shared = sorted(first.keys() & second.keys())
        checks = {key: compare(first[key], second[key]) for key in shared}
        for phase in ('cold', 'warm', 'moving', 'release', 'total'):
            gate = 'comparable' if phase in ('release', 'total') else 'comparable_motion'
            ids = [key for key in shared if checks[key][gate]]
            if not ids:
                continue
            for path, records in ((before, first), (after, second)):
                full = [records[key] for key in ids]
                for timer in ('control', 'tick', 'instrumented'):
                    if not all(timer in first[key] and timer in second[key] for key in ids):
                        continue
                    values, masks = [], []
                    for a in full:
                        n = a['case']['n']
                        interval = dict(cold=slice(0, 1), warm=slice(1, n), moving=slice(n),
                                        release=slice(n, None), total=slice(None))[phase]
                        v = a[timer][interval]
                        values.append(np.r_[v, 0.])
                        masks.append(np.r_[np.ones(len(v), bool), False])
                    wall = (sum(float(a['wall']) for a in full)
                            if phase == 'total' and all('wall' in a for a in full) else None)
                    yield dict(before=before, after=after, path=path, phase=phase, timer=timer,
                               same_schedules=len(shared), paired=len(ids), wall_s=wall,
                               **stats(np.concatenate(values), np.concatenate(masks)))


def first_impulse(trial):
    """Diagnose fresh support, leaving the measured recovery flag authoritative.

    Reconstruct the nominal first-swing forecast only while the same diagonal
    carries load. The internal gait clock is not telemetry and can be held.
    """
    n = min(trial['case']['n'], trial['k'])
    owner, rows, write = trial['owner'], trial['rows'], trial['write']
    for j in np.flatnonzero(trial['change'][:n] & (owner[:n] == 1)):
        if write[j, 1] or write[j-1, 1] or trial['stage'][j+1] != 'walk':
            continue
        first_pair = np.array([0, 3] if rows[j, 10]+rows[j, 13] > rows[j, 11]+rows[j, 12] else [1, 2])
        for k in range(j, min(j+10, n)):
            if owner[k] != 1 or write[k, 1]:
                break
            row = rows[k]
            rpy = np.deg2rad(row[4:7])
            local = Rotation.from_euler('xyz', rpy).inv().apply(row[44:56].reshape(4, 3)-row[1:4])
            rate = np.rad2deg(np.cos(rpy[0])*row[18]-np.sin(rpy[0])*row[19])
            forecast = None
            if (k > j and np.all(row[10+first_pair] > 5.) and not np.any(rows[j:k+1, 7])):
                until_loaded = .10 + (.4 / 2.2) - .01*(k-j-1)
                forecast = row[5]+until_loaded*rate
            yield dict(name=trial['case']['name'], return_tick=j, tick=k,
                       pitch_deg=row[5], pitch_rate_deg_s=rate, nominal_pitch_deg=forecast,
                       recovery_next=bool(rows[k+1, 7]), vx_m_s=trial['v'][k, 0],
                       max_delta_nm=np.max(abs(write[k, 7:]-write[k-1, 7:])),
                       **{f'{leg}_N': row[10+i] for i, leg in enumerate(('FL', 'FR', 'RL', 'RR'))},
                       **{f'{leg}_x_m': local[i, 0] for i, leg in enumerate(('FL', 'FR', 'RL', 'RR'))})


def profile_rows(trials, log):
    raw = {}
    audit = {}
    for line in log.read_text().splitlines():
        if line.startswith('TRANSFER_PROFILE '):
            row = json.loads(line.split(' ', 1)[1])
            if row['name'] in raw:
                raise ValueError(f"Repeated profile {row['name']}")
            raw[row['name']] = row
        elif line.startswith('TRANSFER_PACKET '):
            packet = json.loads(line.split(' ', 1)[1])
            if packet['name'] in audit:
                raise ValueError(f"Repeated packet audit {packet['name']}")
            audit[packet['name']] = packet
    if set(raw) != set(trials):
        raise ValueError('Timing log does not cover exactly the supplied trials')
    paired_packet = any(a['case']['path'] == 'packet' for a in trials.values())
    if paired_packet and set(audit) != set(trials):
        raise ValueError('Required single-packet audit is missing')
    before, after = ('prepared', 'packet') if paired_packet else ('catch', 'prepared')
    rows = []
    for name, a in sorted(trials.items()):
        case = a['case']
        profile = raw[name]
        owners = a['owner'][:case['n']]
        first = np.flatnonzero((owners[1:] == 1) & (owners[:-1] == 2))+1
        if set(map(int, profile['first'])) != set(first):
            raise ValueError(f'Wrong return number or tick {name}')
        if paired_packet and (set(map(int, audit[name]['first'])) != set(first)
                              or set(audit[name]['hits'])-set(first)):
            raise ValueError(f'Packet audit does not match actual owner changes {name}')
        if case['path'] == after:
            base = trials[name.removesuffix(after)+before]
            differs = [k for k in ('rows', 'source', 'write', 'phase', 'history', 'stage', 'stand',
                                   'arm0', 'mu', 'pins', 'fault', 'finish', 'packet_error')
                       if not np.array_equal(base[k], a[k])]
            if differs:
                raise ValueError(f'Physical records diverge {name} {differs}')
        for k in first:
            spans = profile['first'][str(k)]
            if paired_packet:
                packet = audit[name]
                reads, calls, payload = packet['first'][str(k)]
                if reads != 1 or calls != 1 or payload <= 0:
                    raise ValueError(f'Expected one control snapshot and matching arm state {name} {k}')
                spans.update(packet_reads=reads, sample_calls=calls, payload_calls=payload,
                             command_preview_reused=int(k in packet['hits']),
                             setup_per_case_ms=packet['ready_ms'])
            rows.append(dict(name=name, path=case['path'], tick=int(k), profile=case['profile'],
                key=case['key'], seed=case['seed'], measured=bool(a['source'][k, 4] == k),
                reset_reuse=int(k in profile['solver_resets']), static_reuse=int(k in profile['static_reuse']),
                packet_reuse=int(k in profile['sample_reuse']),
                control_ms=float(a['control'][k]), step_ms=float(a['tick'][k]),
                observer_ms=float(a['instrumented'][k]), physics_ms=float(a['t']['physics'][k]),
                solver_ms=float(a['t']['solver'][k]), motor_ms=float(a['t']['write'][k]),
                exit_ms=float(a['t']['exit'][k]), **spans))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--legacy', type=Path)
    parser.add_argument('--profile-log', type=Path)
    parser.add_argument('--solo', type=Path)
    parser.add_argument('--extra', type=Path, action='append', default=[])
    parser.add_argument('--candidate', default='catch')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    trials = {}
    for root in [args.root, *args.extra] + ([args.solo] if args.solo else []):
        for file in sorted(root.glob('transfer-*.npz')):
            if file.stem in trials:
                raise ValueError(f'Duplicate trial {file}')
            trials[file.stem] = load(file)
    if not trials:
        raise ValueError('No trials')
    write(args.out/'paired_cost.csv', list(paired_windows(trials)))
    write(args.out/'first_impulse.csv', [row for trial in trials.values() for row in first_impulse(trial)])
    if args.legacy:
        paired = []
        for file in sorted(args.legacy.glob('transfer-*.npz')):
            paired.append(historical(load(file), trials[file.stem]))
        if len(paired) != 24:
            raise ValueError('The legacy regression has 24 records')
        write(args.out/'replay24.csv', paired)
        print('Historical replay', sum(p['exact'] for p in paired), '/', len(paired))
    if args.profile_log:
        details = profile_rows(trials, args.profile_log)
        write(args.out/'first_cost.csv', details)
        variants = ('prepared', 'packet') if any(r['path'] == 'packet' for r in details) else ('catch', 'prepared')
        for path in variants:
            selected = [row for row in details if row['path'] == path]
            if not selected:
                raise ValueError(f'No {path} returns')
            metrics = ('control_ms', 'step_ms', 'observer_ms', 'exit_ms', 'solver_reset', 'payload',
                       '_sample', 'prediction_actual' if 'packet' in variants
                       else '_predict_touchdowns', 'solver_ms', '_torques', 'physics_ms')
            print(path, len(selected), {k: round(float(np.median([r.get(k, 0.) for r in selected])), 3)
                                       for k in metrics})
    pairs = []
    for name, a in trials.items():
        if a['case']['path'] != 'mixed':
            continue
        for path in (args.candidate, 'retained', 'D2'):
            other = trials.get(name.removesuffix('mixed')+path)
            if other is not None:
                pairs.append(changed(a, other))
    if pairs:
        write(args.out/'changes.csv', pairs)
        if not all(row['same_start'] for row in pairs):
            raise ValueError('At least one physical start differs')
        print('Changed outcomes', len(pairs), 'pairs')


if __name__ == '__main__':
    main()
