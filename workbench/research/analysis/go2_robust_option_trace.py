"""Trace a saved binary decision to its observed return pairs and actual contacts.

Read-only with respect to weights, trajectories and training. The accounting
identity below only applies to a single update of a zero-initialized channel.
No additional policy evaluation or motion rollout is performed.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_audit import measured_stop
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_motor import first_change, validate_output
from .go2_robust_training_audit import delivered
from ..experiments.go2_robust_actor import CHANNELS


def unpack(path):
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def provenance(root, job, sample):
    """Attribute each option to the observed paired differences in its update."""
    meta = read(root/job/'checks/training.json')
    files = meta['files']

    def path(name):
        rel = f'{job}/{name}'
        return checked_path(root, rel, files[rel])

    policy = unpack(path('results/'+meta['role']+'-v2.npz'))
    initial = unpack(path('plans/initial.npz'))
    require(not initial['actor'].any() and int(policy['version']) == 2 and
            tuple(policy['channels']) == CHANNELS and
            meta['stats']['actor'] == str(sample['rl_checkpoint']) ==
            files[f"{job}/results/{meta['role']}-v2.npz"], 'unexpected fitted policy')
    log = read(path('results/'+meta['role']+'.json'))
    require(len(log) == 2 and sum(len(b['trajectories']) for b in log) == 20,
            'incomplete training frames')
    pairs = {}
    for block in log:
        for trial in block['trajectories']:
            stem = 'results/'+trial['name']
            z = unpack(path(stem+'.npz'))
            record = unpack(path(stem+'.credit.npz'))
            require(not record['empty'] and not record['timeout'].any()
                    and record['experiment'].shape == (1,), 'unpaired intervention')
            c = json.loads(str(z['case']))
            spec = c['robust']
            idx = int(record['experiment'][0])
            option = z['rl_options'][idx]
            np.testing.assert_array_equal(option, record['options'][idx])
            k, ch, enabled = map(int, option[:3])
            require(spec['explore'] == ch and enabled in (0, 1) and option[4] == .5
                    and len(record['reward']) == len(z['write']), 'choice provenance')
            value = record['reward'][k:].sum()
            np.testing.assert_allclose(value, record['returns'][idx], atol=1.e-10, rtol=0.)
            pair = pairs.setdefault((block['batch'], ch, spec['noise']), {})
            require(enabled not in pair, 'duplicate paired action')
            pair[enabled] = (c['condition'], k, option[7:], value)

    result = {}
    for ch, channel in enumerate(CHANNELS):
        observations = sample['rl_options'][sample['rl_options'][:, 1] == ch]
        require(len(observations) == 1, 'expected one decision per channel')
        option = observations[0]
        query, weight = option[7:], policy['actor'][ch]
        require(len({b for b, i, _ in pairs if i == ch}) <= 1, 'repeated update')
        terms = []
        normal = np.zeros_like(weight)
        for (_, i, _), pair in pairs.items():
            if i != ch:
                continue
            name, k, x, base = pair[0]
            other, t, y, active = pair[1]
            require((name,k) == (other,t) and np.array_equal(x,y), 'nonidentical option start')
            gap = active-base
            # The stored ridge solution satisfies .5 w = Xᵀ (advantage - X w).
            # Account for each row in the existing solution, without refitting.
            vector = x*((gap-x@weight)/.5)
            normal += vector
            terms.append(dict(condition=name, tick=k, off=float(base), on=float(active),
                              return_delta=float(gap)))
        np.testing.assert_allclose(normal, weight, rtol=0., atol=1.e-10)
        np.testing.assert_allclose(query@normal, option[3], rtol=0., atol=1.e-10)
        require(option[2] == float(option[3] > 0.), 'wrong greedy action')
        result[channel] = dict(tick=int(option[0]), score=float(option[3]),
                               enabled=bool(option[2]), pairs=terms)
    return result


def trajectory(root, name):
    job = name.split('-')[0]
    sums = (root/job/'logs'/f'{job}.outputs').read_text().splitlines()
    verified = {line.split()[1]: line.split()[0] for line in sums}
    rel = f'results/{name}.npz'
    path = checked_path(root/job, rel, verified[rel])
    raw = unpack(path)
    c = json.loads(str(raw['case']))
    plan = root/job/'plans'/f'{job}.json'
    registered = next(entry for entry in read(plan) if entry['name'] == name)
    require(c == dict(registered, boot=True) and str(raw['plan_hash']) == fingerprint(plan)
            and not str(raw['fault']), 'changed plan or incomplete exposure')
    if 'rl_options' in raw:
        delivered(raw, c)
    else:
        validate_output(raw, c)
    return raw, c, verified[rel]


def details(raw, n):
    r = raw['rows']
    ref = {k: raw['capture_'+k] for k in ('rpy', 'body', 'joints', 'feet')}
    ready = measured_stop(r, ref)
    require(n+221 == len(r) and np.array_equal(ready, r[:,9]), 'bad measured stand')
    first = int(np.flatnonzero(raw['stages'] == 'place_FL')[0])
    fail = np.flatnonzero(abs(r[:,4]) > 10.)
    sample = raw['domain_sensed']
    timeline = []
    for k in range(first-1,first+14):
        timeline.append(dict(tick=k, since_release=k-n, phase=str(raw['stages'][k]),
                             roll=float(r[k,4]), measured_n=r[k,10:14].tolist(),
                             delivered_n=sample[k,6:10].tolist()))
    deadline = []
    for k in range(n+121,n+124):
        s = r[k]
        feet = s[44:56].reshape(4,3)
        local = Rotation.from_euler('xyz', s[4:7], degrees=True).inv().apply(feet-s[1:4])
        foot_error = np.linalg.norm(local[:,:2]-ref['feet'][:,:2], axis=1)
        tilt = np.deg2rad(s[4:6])
        checks = dict(load=s[10:14].min() > 5., height=np.ptp(feet[:,2]) < .01,
                      tilt=abs(tilt).max() <= .06, linear=np.linalg.norm(s[14:17]) < .02,
                      angular=np.linalg.norm(s[17:20]) < .08,
                      joint=abs(s[20:32]-ref['joints']).max() <= np.deg2rad(3),
                      foot_xy=foot_error.max() <= .01, trunk=abs(s[3]-ref['body'][2]) <= .01,
                      level=abs(tilt-ref['rpy'][:2]).max() <= np.deg2rad(1))
        require(all(checks.values()) == ready[k], 'inconsistent stand components')
        deadline.append(dict(tick=k, linear_mm_s=1000*float(np.linalg.norm(s[14:17])),
                             angular_rad_s=float(np.linalg.norm(s[17:20])),
                             xy_mm=(foot_error*1000).tolist(),
                             joint_deg=float(np.rad2deg(abs(s[20:32]-ref['joints']).max())),
                             violations=[key for key,ok in checks.items() if not ok],
                             stand=bool(ready[k])))
    return dict(hold=int(len(r)-1-np.flatnonzero(~ready)[-1]), release=n,
                roll_deg=float(abs(r[:,4]).max()), release_load_n=r[n,10:14].tolist(),
                first_roll_violation=int(fail[0]) if fail.size else None,
                lift_tick=first, front_left=timeline, deadline=deadline)


def trace(root):
    rows, result = {}, {}
    for name in ('ba01-0-off','jg01-start-neg','ba01-0-qb01','ba02-0-qb03','ba01-0-qb12'):
        z, c, sha = trajectory(root, name)
        config = {k:v for k,v in c.items() if k not in ('name','robust','ablate')}
        if not rows:
            common, baseline = config, z
        require(common == config, 'different controls or initial conditions')
        for field in ('stand','history0','arm0','mu','domain_gyro_noise','servo_gain','arm_target'):
            np.testing.assert_array_equal(z[field],baseline[field])
        np.testing.assert_array_equal(z['rows'][0],baseline['rows'][0])
        np.testing.assert_array_equal(z['rows'][:,56:],baseline['rows'][:,56:])
        rows[name] = z
        out = result[name] = dict(sha256=sha, **details(z,c['n']))
        if 'rl_options' in z and 'ablate' not in c:
            out['options'] = provenance(root, Path(c['robust']['path']).stem, z)
    divergence = []
    for a,b in [('ba01-0-off','jg01-start-neg'), ('jg01-start-neg','ba01-0-qb01'),
                ('ba01-0-qb01','ba02-0-qb03'), ('ba02-0-qb03','ba01-0-qb12')]:
        x, y = rows[a], rows[b]
        f = first_change(x['write'], y['write'])
        s = first_change(x['rows'], y['rows'])
        h = first_change(x['rows'][:,10:14], y['rows'][:,10:14])
        require(f is not None and f < s and f < h, 'effect before cause')
        divergence.append(dict(left=a,right=b,write=f,state=s,loads=h))
    return dict(condition=common['condition'], runs=result, divergence=divergence)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(args.root), ensure_ascii=False, indent=2, allow_nan=False))
