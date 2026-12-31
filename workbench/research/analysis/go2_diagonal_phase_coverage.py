"""Compare frozen brake entries to a left-only bank without using outcomes to choose training samples."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scan',type=Path)
    p.add_argument('fixed',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    banks=[]
    for name in ('original','reflected'):
        with np.load(args.scan/name/'entries.npz') as z:banks.append({k:z[k] for k in z})
    with np.load(args.fixed) as z:
        xs=z['state'][:,0];goals=z['goal']
    rows=[]
    for i,(x,goal) in enumerate(zip(xs,goals)):
        candidates=[]
        for b,bank in enumerate(banks):
            ids=np.flatnonzero(bank['goal'][:,0]==goal[0])
            states=bank['state'][ids]
            for label,features,limit in [('joint28',slice(0,28),28),('contact48',slice(0,48),48)]:
                for phase in ('six_seconds','all_phases'):
                    ticks=np.flatnonzero(bank['ticks']==300) if phase=='six_seconds' else np.arange(states.shape[1])
                    stack=states[:,ticks,features].reshape(-1,limit)
                    gap,index=cKDTree(stack).query(x[features])
                    j,k=np.unravel_index(index,(len(ids),len(ticks)))
                    candidates.append(dict(case=i,vx=goal[0],vy=goal[1],metric=label,sampling=phase,
                        distance=float(gap),source_warmup=('original','reflected')[b],
                        source_wait=bank['wait'][ids[j]],source_heading=bank['heading'][ids[j]],
                        source_tick=bank['ticks'][ticks[k]]))
        for label in ('joint28','contact48'):
            for phase in ('six_seconds','all_phases'):
                rows.append(min((r for r in candidates if r['metric']==label and r['sampling']==phase),
                                key=lambda r:r['distance']))
    with args.output.open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    for sign in (1,-1):
        for label in ('joint28','contact48'):
            print('left' if sign>0 else 'right',label,*[round(np.median([r['distance'] for r in rows
                  if sign*r['vy']>0 and r['metric']==label and r['sampling']==phase]),5)
                  for phase in ('six_seconds','all_phases')])


if __name__=='__main__':
    main()
