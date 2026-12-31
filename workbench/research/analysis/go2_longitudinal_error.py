"""Read frozen forward-turn trials and probe the new controller on recorded observations.

The probe always restores the recorded previous action. It checks feasibility
and intervention onset, never estimates post-intervention physical scores.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_score import score, velocity, write_table


def inspected(rows, release):
    flags = rows[release+1:, 9].astype(bool)
    changes = np.diff(np.r_[False, flags].astype(int))
    on = np.flatnonzero(changes == 1)+1
    off = np.flatnonzero(changes == -1)+1
    return dict(first=int(on[0]) if len(on) else None,
                lost=int(off[0]) if len(off) else None,
                stable_from=int(on[-1]) if flags[-1] else None,
                final_hold=int(len(flags)-on[-1]+1) if flags[-1] else 0)


def measure(path, observed):
    result = score(path)
    with np.load(path, allow_pickle=False) as z:
        c = json.loads(str(z['case']))
        n = c['n']
        r, st = z['rows'], z['stages']
        p = z['trace']
        labels = np.flatnonzero(st[1:] != st[:-1])+1
        sequence = ' '.join(f'{i-n}:{st[i][6:]}' for i in labels if st[i].startswith('place_'))
        onset = np.flatnonzero(st == 'hold')
        step = np.linalg.norm(r[n:, 14:17], axis=1)
        omega = np.linalg.norm(r[n:, 17:20], axis=1)
        v = velocity(r)
        name = path.stem
        # Directly compare all 59 state columns and the motor and noise traces.
        for key, end in [('rows', n+1), ('write', n), ('domain_gyro_noise', n+1)]:
            data = z[key][:end]
            np.testing.assert_array_equal(observed.setdefault((c['condition'], key), data), data)
        at = int(z['entry'])
        ratio = np.log(p[n+2, 0]/p[n, 0])/np.log(22/24) if not z['release_offset'] else None
        row = {key: result[key] for key in ('name', 'rx', 'rw', 'roll', 'pitch', 'peak_cm',
                                           'stand', 'home', 'reason')}
        row.update(inspected(r, n), release=n, catch=at-n, order=sequence,
                   hold=int(onset[0])-n if len(onset) else None, power=ratio,
                   measured_yaw=v[150:350, 2].mean(), actor_yaw=p[150, 2],
                   sensed_yaw=z['domain_sensed'][150:350, 15].mean(),
                   speed_121=step[121], omega_121=omega[121],
                   saturation=int((abs(p[150:350, 3:15]-p[150:350, 15:27]) > 1.e-6).sum()),
                   friction=float(z['mu'][0]), gain=c['gain'], delay=c['delay'],
                   noise=c['gyro_sigma'], arm_pose=c['pose'], dynamic=c['dynamic'],
                   push=c['push'], digest=sha256(path.read_bytes()).hexdigest())
        timeline = []
        for t in range(n, min(n+141, len(r))):
            heading = np.deg2rad(r[t, 6])
            x = np.array([np.cos(heading), np.sin(heading)])
            feet = r[t, 44:56].reshape(4, 3)[:, :2]-r[t, 1:3]
            timeline.append(dict(name=name, tick=t, after=t-n, phase=st[t], ready=int(r[t, 9]),
                                 vx=r[t, 14:16]@x, vy=r[t, 14:16]@[-x[1], x[0]],
                                 speed=step[t-n], omega=omega[t-n], roll=r[t, 4], pitch=r[t, 5],
                                 **dict(zip(('FL_N','FR_N','RL_N','RR_N'), r[t, 10:14])),
                                 **dict(zip(('FL_m','FR_m','RL_m','RR_m'), feet@x))))
    return row, timeline


def sample(s):
    return SimpleNamespace(pos=s[None,:3].astype(np.float32), rpy=s[None,3:6],
                           loads=s[None,6:10].astype(np.float32),
                           world_velocity=s[None,10:13].astype(np.float32), omega=s[None,13:16],
                           q=s[None,16:28].astype(np.float32), dq=s[None,28:40].astype(np.float32),
                           feet=s[40:].reshape(1,4,3), rot=Rotation.from_euler('xyz',s[None,3:6]).inv())


def probe(path, actor, ref):
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from ..experiments.go2_longitudinal_response import LongitudinalFinish, LongitudinalResponse
    from ..experiments.go2_repair_finish import RepairFinish

    with np.load(path, allow_pickle=False) as z:
        c, observations, p = json.loads(str(z['case'])), z['domain_sensed'], z['trace']
        gait = SimpleNamespace(frames=np.zeros((1,5,45),np.float32),
                               action=np.zeros((1,12)), diagonal_actor=actor)
        n = c['n']
        u = z['rows'][0, 56:59]
        control = LongitudinalResponse(dict(c['joint_response'], trim_yaw=1.), False)
        changes = []
        actor_error = 0.
        for k in range(0, n, 2):
            s = sample(observations[k])
            if k:
                gait.action = p[None,k-2,27:39].copy()
            predict(gait, s, p[None,k,:3], False)
            actor_error = max(actor_error, float(np.max(abs(gait.action-p[k,27:39]))))
            changes.append(control.step(s, gait, u, np.zeros(12)))
        changes = np.array(changes)
        nonzero = np.flatnonzero(np.any(changes != 0., axis=1))
        brake = LongitudinalFinish(ref, z['stand'], dict(c['event_stop'], front_pair=True))
        original = RepairFinish(ref, z['stand'], c['event_stop'])
        for controller in (brake, original):
            controller.swing_speed = c['turn_swing_speed']
            controller.prepare_release(sample(observations[n]))
        writes = z['write']
        changed = None
        reference_error = 0.
        for k in range(n+24, len(p)):
            s = sample(observations[k])
            baseline = original.command(s, p[k,15:27])
            if baseline is not None:
                reference_error = max(reference_error, float(np.max(abs(baseline-writes[k,7:]))))
            if changed is None:
                actual = brake.command(s, p[k,15:27])
                if not np.array_equal(actual, baseline):
                    changed = k-n
        return dict(name=path.stem, action_error=actor_error, trim_count=len(nonzero),
                    first_trim=int(2*nonzero[0]) if len(nonzero) else None,
                    peak_rad=np.max(abs(changes)), slew_rad=np.max(abs(np.diff(changes,axis=0))),
                    preferred_front=brake.front, brake_difference=changed,
                    reference_error_rad=reference_error)


def run(root, replay=False):
    freeze = json.loads((root/'sealed/freeze.json').read_text())
    directory = root/'results'
    original = sorted(directory.glob('N-random-H3-*-WE.npz'))
    fixed = sorted(directory.glob('N-random-*-D2-W?.npz'))
    if len(original) != 6 or len(fixed) != 8:
        raise ValueError('Missing or duplicated forward-turn comparisons')
    rows, timeline, history = [], [], {}
    for path in sorted(set(original+fixed)):
        with np.load(path, allow_pickle=False) as z:
            if str(z['freeze']) != freeze['id']:
                raise ValueError(f'Wrong freeze for {path}')
        result, times = measure(path, history)
        rows.append(result)
        timeline.extend(times)
    out = root/'stride'
    out.mkdir(exist_ok=True)
    write_table(out/'H3-comparison.csv', rows)
    write_table(out/'H3-braking.csv', timeline)
    if replay:
        import torch
        torch.set_num_threads(1)
        library = Path(__file__).resolve().parents[3]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
        for name in ('diagonal_cts.pt','loaded_stand.npz'):
            if sha256((library/name).read_bytes()).hexdigest() != freeze['files']['src/home_gait/'+name]:
                raise ValueError('Base actor or Stand differs from the registered experiment')
        actor = torch.jit.load(str(library/'diagonal_cts.pt'), map_location='cpu').eval()
        with np.load(library/'loaded_stand.npz', allow_pickle=False) as z:
            ref = dict(z)
        probes = [probe(path, actor, ref) for path in fixed]
        write_table(out/'H3-probe.csv', probes)
        if any(p['action_error'] > 1.e-5 or p['peak_rad'] > .04 or p['slew_rad'] > .010000001
               or p['reference_error_rad'] > 1.e-8 for p in probes):
            raise ValueError('Actor or bounded trim verification failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--replay', action='store_true')
    run(**vars(parser.parse_args()))
