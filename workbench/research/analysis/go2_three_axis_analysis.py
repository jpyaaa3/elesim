"""Reconstruct three-axis braking choices from registered 100 Hz trials.

Replay ends at each candidate's first different choice. Only an independent
simulation file can be scored as a post-change physical result.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_score import score, velocity
from ..experiments.go2_three_axis_finish import ThreeAxisFinish


STRATEGIES = ('reserve', 'bridge', 'mate')
LEGS = ('FL', 'FR', 'RL', 'RR')


def sample(row):
    """Restore the sensor packet precision used by the position handoff."""
    rpy = np.deg2rad(row[None, 4:7])
    return SimpleNamespace(rpy=rpy, rot=Rotation.from_euler('xyz', rpy).inv(),
                           pos=row[None, 1:4].astype(np.float32),
                           world_velocity=row[None, 14:17].astype(np.float32),
                           omega=row[None, 17:20], loads=row[None, 10:14].astype(np.float32),
                           q=row[None, 20:32].astype(np.float32), dq=row[None, 32:44].astype(np.float32),
                           feet=row[44:56].reshape(1, 4, 3))


def drift(rows, start, end):
    """Signed trunk motion and forefoot-centre excursion in world space."""
    window = rows[start:end+1]
    if start < 0 or end < start or len(window) != end-start+1:
        raise ValueError('Incomplete drift interval')
    yaw = np.deg2rad(window[0, 6])
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    toes = window[:, 44:56].reshape(-1, 4, 3)[:, :2, :2]
    return dict(trunk_mm=float(1000.*((window[-1, 1:3]-window[0, 1:3]) @ axis)),
                minimum_n=window[:, 10:12].min(axis=0).tolist(),
                toe_mm=(1000*np.linalg.norm(toes[-1]-toes[0], axis=1)).tolist())


def summary(path):
    state = score(path)
    with np.load(path, allow_pickle=False) as z:
        case, rows, phases = json.loads(str(z['case'])), z['rows'], z['stages']
        n = case.get('n', 350)
        changes = np.flatnonzero(phases[1:] != phases[:-1])+1
        order = [f'{j-n} {phases[j][6:]}' for j in changes if phases[j].startswith('place_')]
        ready = rows[n+1:, 9].astype(bool)
        last = int(len(ready)-np.flatnonzero(~ready)[-1]-1) if (~ready).any() else len(ready)
        return dict(**{k: state[k] for k in ('name', 'rx', 'ry', 'rw', 'roll', 'pitch',
                                            'first_tilt', 'ticks', 'fault', 'peak_cm',
                                            'stand', 'home', 'strict')},
                    order=order, final_ticks=last, held=int(z['held_transfers']),
                    rearranged=int(z['reordered']), mu=float(z['mu'][0]))


def replay(path, ref):
    with np.load(path, allow_pickle=False) as z:
        c = json.loads(str(z['case']))
        if c.get('domain') or c.get('switch') or c['path'] != 'D2' or 'three_axis' in c['event_stop']:
            raise ValueError('Expected the original undelayed three-axis fixed controller')
        n = c.get('n', 350)
        rows, tau, write = z['rows'], z['trace'][:, 15:27], z['write']
        stand = z['stand']
        onset = int(z['entry'])
    if onset < n+24:
        raise ValueError('Missing full release and position handoff')
    variants = {}
    for key in ('original', *STRATEGIES):
        cfg = dict(c['event_stop'])
        if key != 'original':
            cfg['three_axis'] = key
        brake = ThreeAxisFinish(ref, stand, cfg)
        brake.swing_speed = c['turn_swing_speed']
        brake.prepare_release(sample(rows[n]))
        variants[key] = brake
    original = variants['original']
    decisions, changed = [], {}
    max_error = 0.
    horizontal = velocity(rows)
    for k in range(n+24, len(write)):
        s = sample(rows[k])
        actual = original.command(s, tau[k])
        if (actual is None) != (k < onset) or write[k, 1] != (k >= onset):
            raise ValueError('Inconsistent release ownership')
        if actual is not None:
            max_error = max(max_error, float(np.max(abs(actual-write[k, 7:]))))
        first = original.leg is not None and original.step == 0
        if first or (original.phase == 'transfer' and original.age >= 5 and
                     (not decisions or decisions[-1]['phase'] != 'transfer')):
            axis = original._forward()
            lag = (original.targets[:2, :2]-s.feet[0, :2, :2]) @ axis
            supported = [original._support(s, leg) for leg in range(4)]
            forecast = None
            if first and original.leg >= 2:
                forecast = (1000*original.fore_margins(s, original.leg)).round(3).tolist()
            decisions.append(dict(tick=k, since_stop=k-n, phase=original.phase,
                                  forward_m_s=round(float(horizontal[k, 0]), 5),
                                  loads_n=s.loads[0].astype(float).round(2).tolist(),
                                  fore_lag_mm=(1000*lag).round(2).tolist(),
                                  support_mm=[round(1000.*float(v), 3) if np.isfinite(v) else None
                                              for v in supported],
                                  after_hind_mm=forecast))
        for key in STRATEGIES:
            if key in changed:
                continue
            probe = variants[key]
            test = probe.command(s, tau[k])
            if probe.changed:
                if not first or probe.leg == original.leg or probe._support(s, probe.leg) < 0.:
                    raise ValueError('Unexpected change or unsafe immediate support')
                changed[key] = dict(tick=k, since_stop=k-n, leg=LEGS[probe.leg])
            elif not np.array_equal(test, actual):
                raise ValueError('Output changed before a different landing decision')
    if max_error > 1.e-8:
        raise ValueError(f'Motor replay mismatch {max_error}')
    tilt = np.flatnonzero(abs(rows[:, 4:6]).max(axis=1) > 10.)
    approach = drift(rows, onset, int(tilt[0])) if len(tilt) and tilt[0] >= onset else None
    return dict(name=path.stem, error_rad=max_error, decisions=decisions, changed=changed,
                drift_to_first_tilt=approach)


def paired(baseline, candidate, first_tick):
    """Do not attribute a difference in approach dynamics to the brake."""
    with np.load(baseline, allow_pickle=False) as old, np.load(candidate, allow_pickle=False) as new:
        before, after = (json.loads(str(x['case'])) for x in (old, new))
        if (after['key'] != before['key'] or after['cmd'] != before['cmd'] or
                after.get('n', 350) != before.get('n', 350) or
                after.get('tail', 220) != before.get('tail', 220)):
            raise ValueError('Changed external request or deadline')
        for key in ('stand', 'arm0', 'mu'):
            np.testing.assert_array_equal(old[key], new[key])
        end = first_tick if first_tick is not None else len(old['write'])
        np.testing.assert_array_equal(old['rows'][:end+1], new['rows'][:end+1])
        np.testing.assert_array_equal(old['write'][:end], new['write'][:end])
        if first_tick is None:
            np.testing.assert_array_equal(old['rows'], new['rows'])
            np.testing.assert_array_equal(old['write'], new['write'])
    return summary(candidate)


def run(root, candidates):
    directory = root/'results'
    registry = json.loads((root/'sealed/freeze.json').read_text())
    library = Path(__file__).resolve().parents[3]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
    with np.load(library/'loaded_stand.npz', allow_pickle=False) as z:
        ref = dict(z)
    comparisons = {}
    files = sorted(directory.glob('N-V3-D[02]-W??.npz'))+sorted(directory.glob('V3-D2-W??.npz'))
    if len(files) != 12:
        raise ValueError('Missing original forward controls')
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            case = json.loads(str(z['case']))
            if str(z['freeze']) != registry['id']:
                raise ValueError('Unregistered original')
        print(json.dumps(summary(path), allow_nan=False))
        if case['path'] == 'D2':
            result = replay(path, ref)
            print(json.dumps(result, allow_nan=False))
            comparisons[tuple(case['cmd'])] = path, result
    for candidate in candidates:
        with np.load(candidate, allow_pickle=False) as z:
            case = json.loads(str(z['case']))
        mode = case['event_stop']['three_axis']
        if mode not in STRATEGIES:
            raise ValueError('Unknown brake')
        path, baseline = comparisons[tuple(case['cmd'])]
        first = baseline['changed'].get(mode, {}).get('tick')
        print(json.dumps(paired(path, candidate, first), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--candidates', nargs='*', type=Path, default=[])
    run(**vars(parser.parse_args()))
