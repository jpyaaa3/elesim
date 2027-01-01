"""Offline restart audit. Positive longitudinal values point backwards.

Use --base bound320 --out NEW_DIR. No physics or optimizer runs. Forces
reconstructed from the motor writer are equivalent forces, not sensor values.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments import go2_teacher96_action as a
from .go2_teacher96_compare import _data, contents, require
from .go2_teacher96_preview import history
from .go2_compound_score import velocity

START, END = 392, 587
RUNS = {1262: 'verified', 1267: 'verified', 1268: 'check-5', 1269: 'check-5'}


def com(z):
    mass = z['g2_mass'].astype(float)
    t = z['held_ticks'] >= 0
    samples = z['held_samples'][t, 14:]
    np.testing.assert_array_equal(z['held_ticks'][t], np.arange(len(z['rows'])))
    xyz = samples[:, :3*len(mass)].reshape(len(samples), -1, 3)
    q = samples[:, 3*len(mass):].reshape(-1, 4)
    rot = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix().reshape(len(samples), -1, 3, 3)
    return np.average(xyz + np.einsum('tlij,lj->tli', rot, z['held_centers']), axis=1, weights=mass)


def analyze(z, packets, parent):
    x, fb, targets = z['rows'], z['robust_feedback'], z['robust_targets']
    mask, gate = history(fb, z['robust_phase'])
    np.testing.assert_array_equal(mask, z['teacher_support'])
    np.testing.assert_allclose(z['gen2_reaction'][:, :, 2], x[1:, 10:14], atol=1e-5)
    speed = -velocity(x)[:, 0]
    v = np.diff(com(z), axis=0)*100.
    vp = np.diff(com(parent), axis=0)*100.
    base_speed = -velocity(parent['rows'])[:, 0]
    mass = z['g2_mass'].astype(float).sum()
    plans = {p['k']: p for p in packets}
    for k in range(START, END, 2):
        if k in plans:
            plan = plans[k]
        obs = fb[k]
        dt = min(2, END-k)
        direction = -np.array([np.cos(obs[5]), np.sin(obs[5]), 0.])
        # Same world axis at both endpoints. Centre differences on tick boundaries.
        def accel(u):
            return ((u[k+dt-1]+u[k+dt])-(u[k-1]+u[k])) @ direction * (50./dt)
        reaction = z['gen2_reaction'][k:k+dt].mean(0)
        row = dict(tick=k, seconds=(k-START)/100., ticks=dt, mass=mass,
                   support=''.join(map(str, mask[k].astype(int))),
                   speed=speed[k:k+dt].mean(), parent_speed=base_speed[k:k+dt].mean(),
                   measured_N=reaction.sum(0) @ direction, acceleration=accel(v),
                   parent_acceleration=accel(vp), active=bool(z['teacher_active'][k]))
        for leg, f in zip(a.LEGS, reaction, strict=True):
            row[leg+'_N'] = f @ direction
            row[leg+'_vertical_N'] = f[2]
        if row['active']:
            j = (k-plan['k'])//2
            require(0 <= j < 4 and plan['status']=='finite' and not targets[k, 1], 'wrong plan')
            force = np.asarray(plan['forces'][j])*np.asarray(plan['loads'][j])[:, None]
            prior = targets[k-1, 14:26]
            target = a.target_row(k, False, targets[k, 2:14], targets[k, 26:38], prior)
            neutral = a.project_action(np.zeros(9), obs, fb[k-1], str(z['robust_phase'][k]), target,
                                       previous_delta=prior, base_position=x[k, 1:4],
                                       allowed=mask[k], loads=gate[k])
            delta = (Rotation.from_euler('z', -obs[5]).apply(force)-neutral.nominal)*mask[k, :, None]
            raw = a.wrench_from_forces(neutral.arms, delta)
            clipped = z['teacher_action'][k, :6]
            selected = [entry for entry in plan.get('limited', []) if entry['stage'] == j and entry.get('applied', True)]
            if selected:
                audit, = selected
                np.testing.assert_allclose(audit['delta'], targets[k, 14:26], atol=1e-9)
                require(audit['cost'] <= audit['nominal_cost'] and audit['horizon'] >= 1,
                        'invalid feasible selection')
            proposal = audit['input'][:6] if selected else clipped
            np.testing.assert_allclose(proposal, np.clip(raw, -a.LIMITS[:6], a.LIMITS[:6]), atol=1e-6)
            actual = z['write'][k, 7:]
            np.testing.assert_allclose(actual, a.motor_write(obs, False, targets[k, 38:]), atol=3e-6)
            tau = (actual-a.motor_write(obs, False, neutral.output)).reshape(4, 3)
            np.testing.assert_allclose(tau[~mask[k]], 0, atol=3e-6)
            maps = a._torque_maps(obs)[mask[k]]
            equivalent = np.linalg.solve(maps, tau[mask[k], :, None])[..., 0]
            changes = np.zeros((4, 3))
            changes[mask[k]] = equivalent
            realized = a.wrench_from_forces(neutral.arms, changes)
            if selected:
                np.testing.assert_allclose(realized, audit['predicted'], atol=1.e-4)
            unit = raw/a.LIMITS[:6]
            def share(y):
                return 100.*(y/a.LIMITS[:6] @ unit)/(unit @ unit)
            row.update(plan_N=force.sum(0) @ direction, raw_N=-raw[0], clip_N=-clipped[0],
                       limited_N=-realized[0], clip_pct=share(clipped), limited_pct=share(realized),
                       peak_Nm=np.abs(tau).max(), bounded_nominal_joints=int((np.abs(target[2:14]-target[14:26])>1e-10).sum()),
                       planned_Fz=force[:, 2].sum(), actual_Fz=reaction[:, 2].sum())
        yield row


def summary(rows, z, branch):
    speed = -velocity(z['rows'])[537:587, 0].mean()
    score = branch['tracking']['windows'][-1]['active_pct']['vx']
    require(abs(speed/.008-score) < 1e-7, 'different tracking window')
    active = [r for r in rows if r['active']]
    def series(key):
        return np.array([r[key] for r in active])
    result = dict(updates=len(active), speed=speed, vx_pct=score,
                  clip_pct_median=np.median(series('clip_pct')),
                  limited_pct_median=np.median(series('limited_pct')),
                  saturated=int((abs(series('clip_N')) == 4.).sum()),
                  limited_N_mean=series('limited_N').mean())
    for key in ('plan_N', 'raw_N', 'clip_N', 'limited_N'):
        result[key+'_abs_mean'] = abs(series(key)).mean()
    for start in (508, 564):
        segment = [r for r in rows if start <= r['tick'] < start+8]
        for key in ('FL_N', 'FR_N', 'RL_N', 'RR_N', 'measured_N', 'acceleration'):
            result[f'{key}_{start}'] = np.mean([r[key] for r in segment])
    return result


def restore_decisions(z, packets):
    """1270 exported a copy of the solver packet before the residual step.

    Re-evaluate on recorded states and verify each selected action against
    the independent writer trace. Never edit a captured packet on disk.
    """
    from types import SimpleNamespace
    from ..experiments.go2_teacher96_live import TransitionController
    indexed = {packet['k']: packet for packet in packets}
    def lookup(msg):
        packet = indexed[msg[1]]
        if packet['status'] == 'finite':
            for name in ('loads', 'forces'):
                packet[name] = np.asarray(packet[name])
        return {key:value for key,value in packet.items() if key not in ('k', 'preview')}
    actor = TransitionController({}, 'high', SimpleNamespace(call=lookup))
    actor.use_handoff(True)
    actor.limited = True
    actor.trace = SimpleNamespace(ticks=[], samples=[])
    for k in range(END):
        actor.trace.ticks.append(k)
        actor.trace.samples.append(None)
        target = z['robust_targets'][k]
        prior = z['robust_targets'][k-1, 14:26] if k else np.zeros(12)
        row = a.target_row(k, bool(target[1]), target[2:14], target[26:38], prior)
        actor.decide(k, SimpleNamespace(pos=z['rows'][k:k+1, 1:4]),
                     z['robust_feedback'][k], str(z['robust_phase'][k]), row, prior)
        np.testing.assert_allclose(actor.log[-1][2], z['teacher_action'][k], atol=1e-6)
    for p in actor.issued:
        indexed[p['k']]['limited'] = p.get('limited', [])


def main():
    p = argparse.ArgumentParser()
    for name in ('base','out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--limited', type=Path, help='Verified collection for matched comparison to 1268')
    args = p.parse_args()
    runs = RUNS
    if args.limited:
        version = json.loads(contents(args.limited/'report.json'))['handoff']
        runs = {1268: 'check-5', (1271 if version.get('front_transfer') else 1270): None}
    if args.limited:
        require(json.loads(contents(args.limited/'report.json'))['handoff']['limited'], 'wrong study')
    rows, summaries, continuous = [], [], {}
    for run, sub in runs.items():
        root = args.base/f'v2-review{run}'/sub if sub else args.limited
        for r in json.loads(contents(root/'transition/report.json'))['records']:
            if r['rank'] not in (24, 36):
                continue
            require((r['begin'], r['end_exclusive']) == (START, END), 'wrong window')
            folder = root/'transition-raw'/f"{r['rank']:03d}"
            parent, _ = _data(folder/'P.npz', r['P']['sha256'])
            for mode in ('high','low'):
                b = r[mode]
                require(b['prefix_equal'] and b['replay_equal'], 'unverified replay')
                z, _ = _data(folder/(mode+'.npz'), b['sha256'])
                packets = json.loads(contents(folder/(mode+'.json'), b['solver']['sha256']))
                if run == 1270 and not any(p.get('limited') for p in packets):
                    restore_decisions(z, packets)
                if not sub:
                    indices = {p['k']+2*e['stage'] for p in packets for e in p.get('limited', [])}
                    require(indices and set(np.flatnonzero(z['teacher_active'])) <= indices,
                            'missing residual plan')
                tag = dict(run=run, rank=r['rank'], mode=mode)
                steps = list(analyze(z, packets, parent))
                rows.extend(dict(tag, **row) for row in steps)
                summaries.append(dict(tag, **summary(steps, z, b)))
                if mode == 'high' and run == 1268:
                    continuous[r['rank']] = z
                if mode == 'high' and run == 1269:
                    ref = continuous[r['rank']]
                    for name, tick in [('rows', 509), ('write', 508), ('teacher_action', 508)]:
                        np.testing.assert_array_equal(ref[name][:tick], z[name][:tick])
                        require(np.any(ref[name][tick] != z[name][tick]), 'wrong split')
                    require(not z['teacher_active'][508:].any(), 'correction resumed')
    require(len(rows)==len(runs)*4*98, 'incomplete')
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, data in [('steps.csv', rows), ('summary.csv', summaries)]:
        with (args.out/filename).open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(max(data, key=len)), lineterminator='\n')
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    main()
