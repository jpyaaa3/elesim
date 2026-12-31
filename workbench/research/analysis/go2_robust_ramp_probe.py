"""Compare only the shape of the commanded deceleration on disclosed AQ data."""
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import require, read, fingerprint
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered, replay


def audit(folder):
    prior = folder.parent/'ca01'
    registrations = {
        'aq03':'cf91117295f749148ada9c80edbcbececda4bd7b076390dc2bbe3aaee363ab5c',
        'aq05':'cdad8f595678d06d5c23b32d3d9ffeeb627c61831906ff0b7601b6e2280403c1',
    }
    require(folder.name in registrations, 'unknown ramp diagnostic')
    plan = folder/'plans'/(folder.name+'.json')
    sha = fingerprint(plan)
    require(sha == registrations[folder.name], 'changed ramp diagnostic')
    limit = folder.name == 'aq05'
    parents = {p['name']: p for p in read(prior/'plans/ca01.json')
               if p['key']=='AQ' or (limit and p['key']=='DE')}
    originals = {r['sha256'] for r in read(prior/'checks/assessment.json')['rows']}
    with np.load(folder/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        stand = dict(z)
    expected = {(name, curve) for name,p in parents.items()
                for curve in ((-2,0) if p['n']==365 else (-2,))} if limit else {
                    (name, curve) for name in parents for curve in (-1, 0, 1)}
    result = []
    for case in read(plan):
        name = case['name']
        parent = name.rsplit('-',1)[0]
        curve = case['lateral_ramp_probe']
        expected.remove((parent, curve))
        p = parents[parent]
        require(case == dict(p, name=name, lateral_ramp_probe=curve), 'changed trial input')
        path = folder/'results'/(name+'.npz')
        control = prior/'results'/(parent+'.npz')
        require(fingerprint(control) in originals, 'unverified baseline')
        actor = folder/'plans'/Path(p['robust']['path']).name
        require(fingerprint(actor) == p['robust']['sha256'], 'changed weights')
        n = case['n']
        with np.load(path, allow_pickle=False) as z, np.load(control, allow_pickle=False) as old:
            require(json.loads(str(z['case'])) == dict(case,boot=True)
                    and str(z['plan_hash']) == sha, 'unregistered raw result')
            raw = dict(z)
            delivered(raw,case)
            error = replay(raw,case,actor,stand['feet'])
            if curve == 0:
                for key in ('write','rows','robust_targets','trace','stages','landing_log','fault'):
                    np.testing.assert_array_equal(raw[key],old[key])
            length = min(len(raw['write']),len(old['write']))
            writes = np.flatnonzero((raw['write'][:length,7:] != old['write'][:length,7:]).any(axis=1))
            rows = raw['rows']
            movement = np.flatnonzero((rows[:length+1,1:56] != old['rows'][:length+1,1:56]).any(axis=1))
            if curve:
                require(writes.size and movement.size and n < writes[0] < n+24
                        and movement[0] == writes[0]+1, 'missing causal motor contrast')
        # The reference axis is frozen at release, before the ramp differs.
        yaw = np.deg2rad(rows[n,6])
        left = np.array([-np.sin(yaw), np.cos(yaw)])
        rl = rows[:,50:52]
        score = rescore(path,p,stand,'off' if 'ablate' in case else 'dr' if parent.endswith('ct01') else 'nominal')
        result.append(dict(name=name,curve=curve,sha256=fingerprint(path),replay_error=error,
                           first_motor=int(writes[0]) if writes.size else None,
                           first_motion=int(movement[0]) if movement.size else None,
                           rl_mm=float(1000*(rl[n+25]-rl[n])@left),
                           body_mm=float(1000*(rows[n+25,1:3]-rows[n,1:3])@left),score=score))
    require(not expected, 'missing ramp case')
    return result


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder = parser.parse_args().folder
    result = audit(folder)
    (folder/'checks/ramp.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in result:
        s = r['score']
        print(r['name'],r['first_motor'],round(r['rl_mm'],2),round(r['body_mm'],2),
              round(s['roll'],2),s.get('final_hold','aborted'),s['status'],s['reason'])
