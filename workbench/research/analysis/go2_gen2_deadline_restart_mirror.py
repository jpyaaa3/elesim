"""Locate first physical and motor divergence on matched AQ to WE restarts."""
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from .go2_gen2_deadline_rail_mass import contents, require, replay, departure_observation


def record(base, r):
    proof=r['receipt']
    p=base/'v2-raw1244'/('jobs-'+proof['job'])/'optimized/work/trials/results'/(r['name']+'.npz')
    return np.load(BytesIO(contents(p,proof['sha256'])),allow_pickle=False)


def compare(base,sid):
    prior=replay(base,sid,.5)
    changed=replay(base,sid,.5,mirrored=True)
    rows=[]
    for y in changed:
        x,=[r for r in prior if r['name']==y['name']]
        with record(base,x) as a,record(base,y) as b:
            n=min(len(a['write']),len(b['write']))
            require(n>560 and np.array_equal(a['trim_warm'],b['trim_warm'])
                    and np.array_equal(a['rows'][:401],b['rows'][:401])
                    and np.array_equal(a['write'][:400],b['write'][:400])
                    and np.array_equal(a['arm_target'][:n],b['arm_target'][:n])
                    and np.array_equal(a['rows'][:n+1,56:],b['rows'][:n+1,56:]),
                    'unmatched restart input')
            obs=departure_observation(a['trim_warm'])
            require(obs is not None and not obs['rear_ready'],'reference already reflected')
            ticks=np.flatnonzero(np.any(a['write'][:n,-12:]!=b['write'][:n,-12:],axis=1))
            require(len(ticks) and ticks[0]==400, 'unexpected first changed motor tick')
            peaks=[float(np.abs(z['rows'][560:,4:6]).max()) for z in (a,b)]
            rows.append(dict(first_motor_tick=int(ticks[0]),warm=obs,original=x,changed=y,peak_deg=peaks))
    return rows

if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
