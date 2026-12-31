"""Read frozen X1/X2 archives and replay delivered inputs without simulation.

Controller differences establish when a change can act. Only a new physical
trajectory can establish a change in the measured task outcome.
"""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint
from .go2_compound_score import score
from .go2_lateral_revoke import sample
from .go2_lateral_support import physical
from .go2_repair_audit import match
from ..experiments.go2_arm_settle import ArmSettle, footprint
from ..experiments.go2_lateral_damping import LateralSupport, LateralDamping, LoadedFinish
from ..experiments.go2_repair_finish import RepairFinish


NAMES = ('final-X1-D2-WE', 'final-X1-D2-AQ', 'N-final-X2-D2-WQ')


def delivered(z, case, r):
    if 'domain_sensed' in z:
        observed = z['domain_sensed']
        if observed.shape != (len(r), 52) or not np.isfinite(observed).all():
            raise ValueError('Invalid delivery trace')
        return observed
    if case['delay'] or case['gyro_sigma']:
        raise ValueError('A corrupted or delayed stream requires recorded delivery')
    return np.c_[r[:, 1:4], np.deg2rad(r[:, 4:7]), r[:, 10:56]]


def yaw_entry(sensed, u):
    """Only evaluate the first trim threshold on constant forward turns."""
    vx, vy, yaw = u
    if not (vx > .55 and not vy and abs(yaw) >= .66):
        return None
    contacts, rates = deque(maxlen=7), []
    for t in range(0, len(sensed), 2):
        if contacts and t-contacts[-1][0] > 100:
            contacts.clear()
        loads = sensed[t, 6:10]
        side = int(loads[1]+loads[2] > loads[0]+loads[3])
        if contacts and contacts[-1][1] == side:
            continue
        pair = loads[[side, 3-side]]
        if min(pair) <= 5. or sum(pair) < .70*loads.sum():
            continue
        contacts.append((t, side, sensed[t, 5]))
        if len(contacts) == 7:
            start, _, before = contacts[-5]
            turn = sensed[t, 5]-before
            rate = np.sign(yaw)*np.arctan2(np.sin(turn), np.cos(turn))/(.01*(t-start))
            rates.append((t, float(rate)))
    return dict(max_rate=max((v for _, v in rates), default=None), threshold=1.08*abs(yaw),
                first_trim=next((t for t, v in rates if v > 1.08*abs(yaw)), None))


def effects(values):
    ids = np.flatnonzero(values)
    return dict(count=len(ids), first=int(ids[0]) if len(ids) else None,
                last=int(ids[-1]) if len(ids) else None, peak_rad=float(max(values)))


def probe(z):
    c, r = json.loads(str(z['case'])), z['rows']
    if c['name'] not in NAMES or c['path'] != 'D2':
        raise ValueError('Probe is defined only on the three fixed baseline controls')
    n, stand = c['n'], z['stand']
    x, tau, w = delivered(z, c, r), z['trace'][n:, 15:27], z['write'][n:]
    if len(tau) != 220 or len(w) != 220 or not np.all(w[24:, :2] == [1., 1.]):
        raise ValueError('Incomplete servo execution')
    return c, r, stand, x, tau, w


def replay(file, ref):
    with np.load(file, allow_pickle=False) as z:
        c, r, stand, x, tau, w = probe(z)
    n = c['n']
    features = dict(name=c['name'], trim=yaw_entry(x[:n], r[0, 56:59]))
    observed = x[n:]
    extra = {}
    if r[0, 56] > 0:
        base = RepairFinish(ref, stand, c['event_stop'])
        extra['no_damp'] = RepairFinish(ref, stand, dict(c['event_stop'], damp=0.))
        for f in (base, *extra.values()):
            f.swing_speed = c['turn_swing_speed']
            f.prepare_release(sample(observed[0]))
        # Both forefeet alone must support at least two pre-catch ticks.
        loads = observed[24, 6:10]
        if (loads > 5.).sum() < 3:
            raise ValueError('Cannot rule out a front-only catch')
        features['front_pair_ticks'] = 0
    else:
        base = LoadedFinish(ref, stand)
        extra['load'] = LateralSupport(ref, stand, dict(mode='load'))
        extra['landing'] = LateralSupport(ref, stand, dict(mode='landing'))
        extra['damped'] = LateralDamping(ref, stand, dict(mode='landing', damp=True))
    laws = {mode: ArmSettle(dict(mode=mode)) for mode in ('shape', 'predict', 'both')}
    deltas = {mode: np.zeros(220) for mode in ('reference', *extra, *laws)}
    residual = []
    for t in range(24, 220):
        s = sample(observed[t])
        goal = base.command(s, tau[t])
        if goal is None or base.fault:
            raise ValueError('Inconsistent command phase')
        deltas['reference'][t] = abs(goal-w[t, 7:]).max()
        for mode, method in extra.items():
            deltas[mode][t] = abs(method.command(s, tau[t])-goal).max()
        for mode, law in laws.items():
            deltas[mode][t] = abs(law.apply(base, s, goal)-goal).max()
        if len(base.done) == 4 and len(residual) < 8:
            err = footprint(s.feet[0], ref['feet'], s.rot[0])
            residual.append(np.linalg.norm(err, axis=1).max())
    if deltas['reference'].max() > 1.e-5:
        raise ValueError('Position reconstruction differs from recorded D2')
    features['first8_shape_mm'] = 1000.*float(max(residual))
    features.update({mode: effects(values) for mode, values in deltas.items()})
    return features


def summary(file, ref):
    with np.load(file, allow_pickle=False) as z:
        c = json.loads(str(z['case']))
        n = c['n']
        r, stages = z['rows'][n:], z['stages'][n:]
        if c.get('pose') == 'capture':
            ref = {k: z['capture_'+k] for k in ('feet', 'rpy', 'body', 'joints')}
    if len(r) != 221:
        raise ValueError('Missing terminal samples')
    failures, metrics = physical(r, ref)
    stand = np.flatnonzero(np.diff(np.r_[False, r[1:, 9] > 0., False]))+1
    d = score(file)
    order = [phase[6:] for t, phase in enumerate(stages)
             if phase.startswith('place_') and (not t or stages[t-1] != phase)]
    result = dict(name=c['name'], command_ticks=n, arm=c['pose'], moving=c['dynamic'],
                  order=' '.join(order), stand_ranges=stand.tolist(),
                  stand=d['stand'], home=d['home'], fault=d['fault'],
                  last_good_ticks=int(np.cumprod(r[:0:-1, 9]).sum()),
                  width_loss_mm=[float(metrics[a+'_y_mm'][121]-metrics[b+'_y_mm'][121])
                                 for a, b in [('FR', 'FL'), ('RR', 'RL')]])
    for t in (83, 121):
        result[t] = dict(speed_mm_s=float(metrics['speed_mm_s'][t]),
                         omega=float(metrics['omega_rad_s'][t]),
                         max_xy_mm=float(metrics['max_xy_mm'][t]),
                         worst_foot=str(metrics['worst_foot'][t]),
                         min_load_n=float(min(r[t, 10:14])),
                         failed=[k for k, mask in failures.items() if mask[t]])
    return result


def run(root, prior):
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    for name in NAMES:
        control = name.replace('-D2-', '-D0-')
        parent = root if name.startswith('N-') else prior
        base, file = parent/'results'/(control+'.npz'), root/'results'/(name+'.npz')
        if not match(base, file):
            raise ValueError('Different starting conditions')
        for path in (base, file):
            with (path.parent.parent/'audit/trials.csv').open() as stream:
                record = next(d for d in csv.DictReader(stream) if d['name'] == path.stem)
            if fingerprint(path) != record['sha256']:
                raise ValueError('Inconsistent archive hash')
            print(json.dumps(dict(summary(path, ref), task_pass=record['task_pass'] == 'True')))
        print(json.dumps(replay(file, ref)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('prior', type=Path)
    run(**vars(parser.parse_args()))
