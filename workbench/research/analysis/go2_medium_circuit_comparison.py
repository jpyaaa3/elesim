"""Reconcile integrated intermediate-speed routes with standalone physics rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(circuit,reference):
    episodes=json.loads((circuit/'held-out.json').read_text())
    cases_per_pose=len(episodes)//2
    rows=[]
    with np.load(circuit/'replay.npz') as data:
        state,feet,loads=(data[k] for k in ('trace','foot_xy','loads'))
        lanes=state.shape[1]//2
        for i,episode in enumerate(episodes):
            if '-medium-' not in episode['case']:
                continue
            direction=episode['case'].split('-')[0]
            segment,=episode['segments']
            assert segment['route_ticks']=={direction+'-medium':300}
            lane=lanes-cases_per_pose+i%cases_per_pose+(i//cases_per_pose)*lanes
            speed=sum(segment['command'])
            with np.load(reference/f'{direction}-300.npz') as ref:
                indices=np.flatnonzero((ref['cases'][:,1]==speed)&(ref['headings']==.015))
                assert len(indices)==2
                j=indices[i//cases_per_pose]
                deltas={}
                for name,observed,target in [
                    ('state',state[100:551,lane,:13],ref['state'][:,j]),
                    ('feet',feet[200:1100,lane],ref['feet'][:,j]),
                    ('loads',loads[200:1100,lane],ref['loads'][:,j])]:
                    assert observed.shape==target.shape
                    deltas[name]=float(np.max(abs(observed-target)))
                rows.append(dict(pose=episode['pose'],speed=speed,primitive=direction,
                                 route_ticks=300,max_abs_difference=deltas))
    assert len(rows)==16
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('circuit',type=Path)
    parser.add_argument('reference',type=Path)
    args=parser.parse_args()
    rows=compare(args.circuit,args.reference)
    (args.circuit/'standalone-parity.json').write_text(json.dumps(rows,indent=2))
    if any(any(r['max_abs_difference'].values()) for r in rows):
        raise ValueError('Standalone and integrated physics diverged; see standalone-parity.json')
